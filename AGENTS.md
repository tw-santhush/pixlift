# AGENTS.md — PixLift permanent project rules

## Project

- Name: `pixlift`
- Code license: MIT (see `LICENSE`).
- Model weights: Real-ESRGAN, BSD-3-Clause attribution required (see `models/README.md`).
- Goal: fast, zero-bloat native Windows desktop app that upscales images and videos with small (<5 MB) Real-ESRGAN ONNX models on ONNX Runtime + DirectML.

## Environment and shell

- OS: Windows 10/11 x64 with Visual Studio 2022 C++ Build Tools (MSVC toolchain).
- Run `cargo` and `rustc` in **Windows PowerShell only**. Do NOT use Git Bash / MSYS2: Git Bash's `link.exe` shadows MSVC's `link.exe`.
- Toolchain: `stable-x86_64-pc-windows-msvc` only. `ort 2.0.0-rc.15` requires Rust 1.92.0 or newer.
- Do NOT add Python, Node.js, npm, WebView2, CUDA/cuDNN, or Electron.
- Never run `git commit` or `git push`. The user commits manually in GitHub Desktop after review.

## Build and checks

- Run `cargo check --all-targets` and `cargo test` in PowerShell after every task.
- Run `cargo build --release` only when asked.

## Target crate versions (do NOT drift across phases)

| Crate | Version | Phase | Notes |
| --- | --- | --- | --- |
| `eframe` / `egui` | `0.38` | Phase 2 (GUI) | `eframe`: `default-features = false`, features `glow`, `default_fonts`, `accesskit`, `clipboard`, `links`, `system_fonts`; `renderer: Renderer::Glow` |
| `rfd` | `0.16` | Phase 2 (file dialogs) | native Windows Open/Save dialogs |
| `ffmpeg-sidecar` | `2.7` | Phase 3 (video piping) | `default-features = false` (no `download_ffmpeg`); only path helpers + download URL |
| `ort` | `=2.0.0-rc.15` | Phase 1 | DirectML via DirectX 12 |
| `image` | `0.25` | Phase 1 | `default-features = false`, features: `png`, `jpeg`, `webp`, `bmp`, `tiff` |
| `windows` | `0.62` | Phase 1 | only the Win32 features that are needed |

Phase 1 uses only `ort`, `windows`, `image`, `anyhow`, `serde`, and `serde_json`. Do not add `eframe`, `rfd`, or `ffmpeg-sidecar` in Phase 1 (keeps compilation fast).

## Phase 2 GUI (eframe / egui 0.38.1)

- Renderer: `glow` (OpenGL). It does not create a DX12 device, so it does not compete with DirectML inference.
- `eframe` features (with `default-features = false`): `glow`, `default_fonts`, `accesskit`, `clipboard`, `links`, `system_fonts`.
- `egui = "0.38"` and `rfd = "0.16"` use their default features.
- `0.38` API notes verified against the registry source:
  - Implement `eframe::App::ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame)`. `App::update` is gone.
  - Panels: `egui::Panel::left(id).show(ui, ...)` and `egui::CentralPanel::default().show(ui, ...)`. In 0.38.1 `show_inside` is deprecated and renamed to `show`.
  - `egui::Id::unique(...)` (do not use deprecated `Id::new`); for widgets use `ComboBox::from_id_salt(...)`.
  - Drop events: `ctx.input(|i| i.raw.dropped_files.clone())`, each item is a `DroppedFileHandle` (`path()` gives the local `Path`). Hover state is `i.raw.hovered_files`.
  - `ui` has no `input` method; use `ui.ctx().input(...)`.
- The GUI runs model loading and inference on one worker thread (`src/ui.rs`) with `std::sync::mpsc` channels. The worker caches the loaded `Engine` by `(model path, device choice)`. Tiles check an `AtomicBool` cancel flag between tiles.
- `windows_subsystem = "windows"` is NOT set yet. The console stays visible for both GUI and CLI so `pixlift upscale` and `pixlift list-gpus` keep stdout/stderr in `--release` builds. Revisit with a conditional console attach in a later phase.
- Launching: `pixlift` with no arguments opens the GUI. All CLI subcommands stay the same.

## Phase 3 video (FFmpeg raw pipes + ffmpeg-sidecar 2.7.1)

- Dependency: `ffmpeg-sidecar = { version = "2.7", default-features = false }` (resolved to 2.7.1). The default `download_ffmpeg` feature pulls in `ureq`/`rustls`/`aws-lc-sys` (needs cmake) and is not compiled in. Verified crate APIs used: `ffmpeg_sidecar::paths::sidecar_path()` (exe-adjacent `ffmpeg.exe`), `ffmpeg_sidecar::ffprobe::ffprobe_sidecar_path()` (exe-adjacent `ffprobe.exe`), `ffmpeg_sidecar::download::ffmpeg_download_url()` (real gyan.dev URL shown in the missing-FFmpeg error). Nothing is downloaded automatically at startup or on file open.
- Process control: all FFmpeg work uses `std::process::Command` directly via `video::hidden_command(...)` so we own stdin/stdout/stderr, `kill()`, and the Windows `CREATE_NO_WINDOW` flag (`0x08000000`, `std::os::windows::process::CommandExt::creation_flags`). No console window flashes in GUI mode.
- Resolution order: system `PATH` first for `ffmpeg` and `ffprobe`. If `ffprobe` is not on `PATH`, the folder of the resolved `ffmpeg` is checked next, then the sidecar path next to the executable. Missing binaries produce an error naming the tool, an install hint, and the FFmpeg download URL.
- Probe: `ffprobe -v error -print_format json -show_format -show_streams <input>`. Keeps `r_frame_rate` as the exact fraction string (for example `"30000/1001"`), `fps` as f64, optional duration, `estimated_frames` (`nb_frames` when positive, else `(duration * fps).round()`), `has_audio`, and `audio_codec`. Attached-picture streams are skipped.
- Pipeline (`video::upscale_video`): the decoder writes raw `rgb24` frames to stdout; each frame goes through `Engine::upscale_rgb_cancellable` (same tile planner, NCHW pack, clamp, and stitch helpers; no alpha bleed or RGBA resize) reusing one loaded `Engine`; the RGB result is written straight to the encoder stdin. No temp PNG files.
- Encoder: `VideoEncoder::{Auto, Nvenc, HevcNvenc, X264}` (CLI aliases: `auto`, `nvenc`/`h264_nvenc`, `hevc`/`hevc_nvenc`, `x264`). `probe_nvenc` and `probe_hevc_nvenc` each run a tiny `lavfi` null encode (`h264_nvenc` / `hevc_nvenc`) and must exit `0`. Resolution (`resolve_encoder(choice, out_w, out_h, nvenc_ok, hevc_nvenc_ok)`):
  - Hardware limits: `H264_NVENC_MAX_DIM = 4096`, `HEVC_NVENC_MAX_DIM = 8192` px per side.
  - `Auto`: if `out_w <= 4096 && out_h <= 4096` use `h264_nvenc` when `nvenc_ok`, else `libx264`; if either side is over 4096 use `hevc_nvenc` when `hevc_nvenc_ok` and both sides are `<= 8192`, else `libx264`.
  - Manual `Nvenc` over 4096 or `HevcNvenc` over 8192 fails fast BEFORE model loading or FFmpeg spawn, with an error naming the limit and the requested size. The same check (`check_encoder_dimensions`) is a safety net at the top of `upscale_video`.
  - Args: H.264 NVENC `-c:v h264_nvenc -preset p5 -rc vbr -cq <crf> -b:v 0 -pix_fmt yuv420p`; HEVC NVENC `-c:v hevc_nvenc -preset p5 -rc vbr -cq <crf> -b:v 0 -pix_fmt yuv420p` PLUS `-tag:v hvc1` for `.mp4` and `.mov` outputs (not `.mkv`); x264 `-c:v libx264 -preset medium -crf <crf> -pix_fmt yuv420p`; `-movflags +faststart` is added for `.mp4` and `.mov`.
- Audio: `-map 0:v:0 -map 1:a?`; `-c:a copy` for `.mkv` (any codec) and for `.mp4`/`.mov` with `aac`, `mp3`, `ac3`, `eac3`, `alac`, `flac`; all other codecs (Opus, Vorbis, PCM, ...) are re-encoded with `-c:a aac -b:a 192k`. Inputs may be `mp4, mkv, mov, webm, avi`; outputs are limited to `.mp4`, `.mkv`, `.mov`.
- Output safety: `yuv420p` needs even dimensions (checked; always true for 2x/4x). The encoder writes to a sibling `<stem>.pixlift_tmp.<ext>` file; the final output path is written only by `std::fs::rename` after both FFmpeg processes exit with status `0`. On cancel or any error both children are killed and waited, pipes are dropped, and the temp file is removed.
- Deadlock prevention and error capture: a dedicated thread drains the `stderr` of each FFmpeg process into `StderrCapture`, which keeps the FIRST 12 lines (bounded), up to 8 keyword lines (`exceeds`, `error`, `invalid`, `could not`, `failed`, `nvenc`, case-insensitive), and the last 8 KB tail. Reader threads are joined BEFORE the error is built, including when a pipe write fails with `os error 232` (broken pipe). Encoder failures use the summary line `Encoder <codec_name> failed for <W>x<H>` followed by the captured decoder/encoder output.
- GUI video mode: `Open Media…` and drag/drop accept images and videos. Probing, preview frame extraction, and both NVENC self-tests run on a short-lived `pixlift-media` thread with `mpsc` + `ctx.request_repaint()` (stale results are dropped with a generation counter). The preview frame becomes the canvas "Original"; `Preview Frame` runs the normal image upscale for the before/after split; `Upscale Video…` asks for the output path first, then the worker thread streams the video and reports `Frame X / Y · fps · ETA · encoder badge`; Cancel sets the shared `AtomicBool`. The sidebar is wrapped in a vertical `ScrollArea` (controls never get pushed off-screen); the error banner is a compact scrollable box (`max_height(130.0)`) with a `Copy Error` button; the planned output line under `Scale` shows `Output: W × H px · Auto → <encoder>`.

## Module layout

- `src/gpu.rs` — DXGI adapter enumeration + DirectML device ID mapping.
- `src/tiling.rs` — pure-Rust overlapping tile planner + seamless stitcher.
- `src/upscaler.rs` — `ort` ONNX session, NCHW RGB preprocessing, 4x inference, clamping, 2x Lanczos downsample, alpha-channel edge-bleed and resize; plus the RGB-only frame path `upscale_rgb_cancellable` for video.
- `src/video.rs` — (Phase 3) FFmpeg discovery, ffprobe metadata, encoder selection + NVENC self-test, audio copy/AAC fallback, zero-temp-file raw rgb24 pipe, single preview frame extraction.
- `src/ui.rs` — (Phase 2/3) minimalist dark `egui` interface with GPU dropdown, before/after split slider, and video mode (preview frame + streaming video upscale).
- `src/main.rs` — CLI entrypoint (`list-gpus`, `check-ffmpeg`, `upscale`, `upscale-video`, `help`); with no arguments it launches the GUI via `eframe::run_native` (1180x760, min 900x600, title `PixLift`).

## Model contract (`realesr-general-x4v3` ONNX)

- Input: float32 `[1, 3, H, W]`, RGB, range `0.0..=1.0`, NCHW, dynamic H/W.
- Output: float32 `[1, 3, 4*H, 4*W]`, RGB. Clamp to `0.0..=1.0` before converting to `u8`.
- Default tile size `256` with `16px` overlap, to stay safe on 4–6 GB laptop GPUs.
- Transparency: the model is RGB-only. Bleed nearest opaque edge colors into transparent pixels before upscaling to avoid dark halos, and resize/upscale the alpha channel separately.

## UI style rule (Phase 2+)

Clean, flat, minimalist dark UI with open negative space, subtle 1px borders, no clutter, no neon gradients.

## API discipline

- No fake URLs or guessed APIs. Inspect downloaded crate source in Cargo's registry whenever a crate API is uncertain.
