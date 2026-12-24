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
- `windows_subsystem = "windows"` is NOT set (decision for v1.0.0). The console stays visible for both GUI and CLI so `pixlift-cli upscale` and `pixlift-cli list-gpus` keep stdout/stderr in `--release` builds. The conditional `AttachConsole(ATTACH_PARENT_PROCESS)` approach was evaluated but not enabled: double-clicking `pixlift.exe` cannot be verified to open no console window from the agent shell, and reattaching stdout for `list-gpus`/`--help` was not confirmed reliable across PowerShell hosts. Revisit in a later phase.
- Launching: `pixlift` with no arguments opens the GUI. All CLI subcommands stay the same.

## Phase 3 video (FFmpeg raw pipes + ffmpeg-sidecar 2.7.1)

- Dependency: `ffmpeg-sidecar = { version = "2.7", default-features = false }` (resolved to 2.7.1). The default `download_ffmpeg` feature pulls in `ureq`/`rustls`/`aws-lc-sys` (needs cmake) and is not compiled in. Verified crate APIs used: `ffmpeg_sidecar::paths::sidecar_path()` (exe-adjacent `ffmpeg.exe`), `ffmpeg_sidecar::ffprobe::ffprobe_sidecar_path()` (exe-adjacent `ffprobe.exe`), `ffmpeg_sidecar::download::ffmpeg_download_url()` (real gyan.dev URL shown in the missing-FFmpeg error). Nothing is downloaded automatically at startup or on file open.
- Process control: all FFmpeg work uses `std::process::Command` directly via `video::hidden_command(...)` so we own stdin/stdout/stderr, `kill()`, and the Windows `CREATE_NO_WINDOW` flag (`0x08000000`, `std::os::windows::process::CommandExt::creation_flags`). No console window flashes in GUI mode.
- Resolution order: system `PATH` first for `ffmpeg`. For `ffprobe`, the folder of the resolved `ffmpeg` is checked FIRST (sibling, matching version), then system `PATH`, then the sidecar path next to the executable. Missing binaries produce an error naming the tool, an install hint, and the FFmpeg download URL.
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

## Phase 3.2 performance overhaul

- Benchmark CLI: `pixlift-cli bench-video --input <path> --model <onnx> [--frames 10] [--scale 2|4] [--tile 0|256|512] [--overlap 16] [--gpu auto|id|cpu]`. `video::bench_video` decodes up to N frames, runs `Engine::upscale_rgb_model_scale_into` with `FrameTimings`, writes the 4x frame to a null sink, and prints average `decode_ms`, `pack_ms`, `infer_ms`, `unpack_ms`, `resize_ms`, `write_ms`, `total_ms` (wall per frame) and `effective_fps`. Video frames are never resized in Rust, so `resize_ms` is `0.00`.
- `ort` session options (verified in rc.15 registry source): `GraphOptimizationLevel::All` (`ORT_ENABLE_ALL`), `with_memory_pattern(false)` (input shapes can change), `with_parallel_execution(false)` (sequential execution mode; DirectML does not support concurrent `Run()` on one session). One session, one thread.
- Input tensors use `TensorRef::from_array_view(([1, 3, H, W], &nchw[..]))` over a reusable `Engine::nchw` buffer: borrowed, no copy, no per-tile heap allocation. A reusable `Engine::tile_rgb` buffer holds one unpacked tile.
- Whole Frame mode: `tile_size == 0` packs `[1, 3, H, W]` and runs ONE inference call per frame. If that call fails (for example a VRAM allocation failure), `run_model_into` prints a warning, retries with 256 px tiles, and sets `whole_frame_failed` so later video frames go straight to the tiled fallback.
- Tiled mode pads every tile to an exact static `[1, 3, tile_size, tile_size]` shape: `pack_nchw_tile_into` replicates the last valid row/column for pixels beyond `tile.width` / `tile.height`; `unpack_nchw_region_into` unpacks only the valid `tile.width*4` x `tile.height*4` region so `stitch_tile_rgb` still gets a tightly packed tile. This keeps every DirectML call at the same static shape.
- Pack/unpack: `u8 -> f32` uses a `OnceLock<[f32; 256]>` LUT (`i / 255.0`) instead of per-channel division; loops are row/plane slices; clamping is `(value.clamp(0.0, 1.0) * 255.0).round() as u8` (saturating cast maps NaN/negative to `0`). `FrameTimings` is public; `Engine::upscale_rgb_model_scale_into` returns the native 4x RGB frame into a caller-owned `Vec<u8>` (recyclable). The old `upscale_rgb_cancellable` was removed.
- Video 2x downscale: frames are ALWAYS piped to FFmpeg at the model's native 4x size (`pipe_w = 4*W`, `pipe_h = 4*H`) with `-s {pipe_w}x{pipe_h}`. When `pipe != out` (2x output), `encoder_args` adds `-vf scale={out_w}:{out_h}:flags=lanczos`; `scale_filter(pipe_w, pipe_h, out_w, out_h)` is pure and tested. Rust never runs Lanczos on video frames. Still images at 2x still use `image` Lanczos (no new dependency).
- Video pipeline (`upscale_video`): three stages on scoped threads with bounded `mpsc::sync_channel` queues (depth 2) and recycled frame buffers (`in_free` / `out_free` channels, `try_send`/`try_recv`, allocate only when the pool is empty): decoder thread reads FFmpeg stdout frames; the calling worker thread owns `Engine` (DirectML) and writes into a recycled output buffer; encoder thread writes to FFmpeg stdin and returns buffers to the pool. A shared `AtomicBool` `abort` plus an `mpsc::channel<String>` carry decoder-read / encoder-write errors. On cancel or error the worker drops its channel ends and kills both children before the scope joins the threads; on normal completion channels close so the encoder thread drains queued frames and drops stdin, letting FFmpeg finish. Child processes are waited and stderr drains joined after the scope, as before.
- FP16 model: `models/realesr-general-x4v3-fp16.onnx` (2,444,980 bytes, from `onnx/model_fp16.onnx` on the Hugging Face repo) is a drop-in replacement with FP16 weights and float32 I/O tensors; no code changes needed. Recommended for NVIDIA/AMD GPUs (see `models/README.md`). `models/*.onnx` stays gitignored.
- GUI tile controls: `TILE_OPTIONS = [0, 128, 256, 512, 768, 1024]`; `tile_option_label(0)` is `"Whole Frame"`. `default_tile_for_vram(vram_mb)` returns `0` when the recommended GPU has `>= 6144` MB dedicated VRAM, else `256`. CLI `--tile 0` is accepted for `upscale`, `upscale-video`, and `bench-video`; the `--overlap < tile/2` check is skipped for Whole Frame.
- GUI sidebar layout (Phase 3.3 bugfix): the sidebar is ONE strictly sequential top-down flow inside `ScrollArea::vertical().id_salt("sidebar_scroll").auto_shrink([false, false])`. Do NOT use `Layout::bottom_up`, manual rect/cursor positioning (`ui.put`, `allocate_ui_at_rect`), or nested panels inside `Panel::left` — a bottom-up block inside a `ScrollArea` paints the footer on top of the controls above it and clips the Cancel button. Order: (1) Media; (2) Model, Scale + `Output:` line, Tile Size, Device (closed text is a short one-line label like `Auto — RTX 5060 [#2]` from `device_choice_short_label`/`short_gpu_name`, full name in `.on_hover_text`), Encoder, Quality; `ui.separator()`; (3) mutually exclusive Actions/Progress block (`Preview Frame`/`Upscale`/`Upscale Video…`/`Save As…` when idle; `running_progress(...)` + full-width Cancel when running); (4) `status_block(...)` strictly below: capped scrollable error banner (`max_height(130.0)`) with `Copy Error`, output dimensions + scale, device label, `Saved to: <filename>` with full path on hover + `Show in Explorer` (`explorer.exe /select,<path>` via `explorer_select_arg`), and `Done in ...`. `SavedInfo { path, detail, output_size }` replaces the old `saved_note` string; `VideoDone` carries `out_w`/`out_h`/`scale`. Section gaps are `8.0` px and global spacing is `item_spacing (8, 6)`, `button_padding (10, 5)`, `interact_size.y = 26` so a 760–1000 px tall window shows all controls, Cancel, and the status summary without scrolling. No sidebar widget uses `allocate_exact_size`.

## Module layout

- `src/gpu.rs` — DXGI adapter enumeration + DirectML device ID mapping.
- `src/tiling.rs` — pure-Rust overlapping tile planner + seamless stitcher.
- `src/upscaler.rs` — `ort` ONNX session, NCHW RGB preprocessing, 4x inference (Whole Frame or padded static tiles), reusable buffers, clamping, 2x Lanczos downsample for still images, alpha-channel edge-bleed and resize; plus the RGB-only 4x frame path `upscale_rgb_model_scale_into`, `FrameTimings`, and the fast pack/unpack helpers for video/benchmarks.
- `src/video.rs` — (Phase 3/3.2) FFmpeg discovery, ffprobe metadata, encoder selection + NVENC self-test, audio copy/AAC fallback, zero-temp-file raw rgb24 pipe at 4x with FFmpeg `scale` filter for 2x output, threaded decode/infer/encode pipeline, single preview frame extraction, and `bench_video`.
- `src/downloader.rs` — (Phase 6) pure-Rust download engine: model catalog, SHA-256 streaming downloads, cancel, atomic rename, and one-click FFmpeg installer. Uses `ureq 3` with `native-tls` via an explicit `Agent` (top-level `ureq::get` does not pick up `native-tls`).
- `src/theme.rs` — (Phase 7) Black & Gold design system constants and `apply_theme(ctx)`; `draw_corner_brackets` helper.
- `src/wallpaper.rs` — (Phase 7) procedural live wallpaper (retained, disabled in Phase 8 in favor of CRT).
- `src/crt.rs` — (Phase 8) CRT overlay: scanlines, vignette, sync-tear, `draw_aberrated_text`, monitor exclude rect.
- `src/boot.rs` — (Phase 8) boot/coin-insert diagnostics wired to real state.
- `src/batch.rs` — (Phase 7) pure-Rust batch queue model, `collect_supported_media`, `build_batch_output_path`, queue operations.
- `src/ui.rs` — (Phase 2/3/3.2) minimalist dark `egui` interface with GPU dropdown, before/after split slider, video mode (preview frame + streaming video upscale), tile dropdown with Whole Frame, and inline running progress strip.
- `src/main.rs` — CLI entrypoint (`list-gpus`, `check-ffmpeg`, `upscale`, `upscale-video`, `bench-video`, `help`); with no arguments it launches the GUI via `eframe::run_native` (1180x760, min 900x600, title `PixLift`).

## Model contract (`realesr-general-x4v3` ONNX)

- Input: float32 `[1, 3, H, W]`, RGB, range `0.0..=1.0`, NCHW, dynamic H/W.
- Output: float32 `[1, 3, 4*H, 4*W]`, RGB. Clamp to `0.0..=1.0` before converting to `u8`.
- Default tile size: GUI defaults to Whole Frame (`0`) when the recommended GPU has at least 6 GB dedicated VRAM, otherwise `256` px; CLI defaults to `256` px with `16px` overlap to stay safe on 4–6 GB laptop GPUs. Whole Frame falls back to 256 px tiles automatically if its inference call fails.
- Transparency: the model is RGB-only. Bleed nearest opaque edge colors into transparent pixels before upscaling to avoid dark halos, and resize/upscale the alpha channel separately.

## UI style rule (Phase 2+)

Clean, flat, minimalist dark UI with open negative space, subtle 1px borders, no clutter, no neon gradients.

## Phase 8 UI rules

- Stitch mockup exports live in `stitch_duplicate_of_retro_pixel_upscaler_ui/` and are gitignored.
- Embedded fonts live in `assets/fonts/` (Silkscreen, Agdasima, Spline Sans Mono) loaded via `include_bytes!`.
- CRT overlay is disabled inside the Screen 2 preview canvas via `monitor_exclude_rect`.
- No `Layout::bottom_up` in sidebar or queue.
- Frameless window chrome (Phase 8.6): `src/main.rs` sets `with_decorations(false).with_resizable(true)` so PixLift's `PIXLIFT // GOLD` header bar is the single top bar. Custom Minimize / Maximize-Restore / Close buttons send `ViewportCommand::{Minimized, Maximized, Close}`; empty header space handles `StartDrag` and double-click maximize; invisible `6px` edge / `10px` corner strips (when unmaximized) send `ViewportCommand::BeginResize(dir)`. Note: Windows 11 Snap Layouts hover menu is not provided by frameless `winit`.
- Split-screen preview & playback (Phase 8.6): `SplitPlayer` (`src/player.rs`) runs two synchronized `ffmpeg` raw `rgb24` pipes capped to `960px` wide (even dimensions) over a bounded `sync_channel(2)`, looping cleanly and killing/waiting both children on Pause-stop/Drop. Supports both exported videos and on-demand silent 2-second preview clips rendered via `video::upscale_video_clip` into `%TEMP%`.

## Phase 7 UI rules

- Use `src/theme.rs` Black & Gold palette and `apply_theme`.
- Live wallpaper must freeze and not call `request_repaint_after` while disabled or while any upscale, preview, batch, or download job is running.
- Keep sidebar a single sequential top-down `ScrollArea`; no `Layout::bottom_up` or manual rect positioning.
- Batch queue reuses the cached ONNX `Engine` for all items.

## API discipline

- No fake URLs or guessed APIs. Inspect downloaded crate source in Cargo's registry whenever a crate API is uncertain.
