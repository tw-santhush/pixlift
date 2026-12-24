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
| `ffmpeg-sidecar` | `2.7` | Phase 3 (video piping) | zero temp PNGs |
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

## Module layout

- `src/gpu.rs` — DXGI adapter enumeration + DirectML device ID mapping.
- `src/tiling.rs` — pure-Rust overlapping tile planner + seamless stitcher.
- `src/upscaler.rs` — `ort` ONNX session, NCHW RGB preprocessing, 4x inference, clamping, 2x Lanczos downsample, alpha-channel edge-bleed and resize.
- `src/video.rs` — (Phase 3) FFmpeg raw rgb24 stdin/stdout piping + audio copy + NVENC detection.
- `src/ui.rs` — (Phase 2) minimalist dark `egui` interface with GPU dropdown and before/after split slider.
- `src/main.rs` — CLI entrypoint (`list-gpus`, `upscale`, `help`); with no arguments it launches the GUI via `eframe::run_native` (1180x760, min 900x600, title `PixLift`).

## Model contract (`realesr-general-x4v3` ONNX)

- Input: float32 `[1, 3, H, W]`, RGB, range `0.0..=1.0`, NCHW, dynamic H/W.
- Output: float32 `[1, 3, 4*H, 4*W]`, RGB. Clamp to `0.0..=1.0` before converting to `u8`.
- Default tile size `256` with `16px` overlap, to stay safe on 4–6 GB laptop GPUs.
- Transparency: the model is RGB-only. Bleed nearest opaque edge colors into transparent pixels before upscaling to avoid dark halos, and resize/upscale the alpha channel separately.

## UI style rule (Phase 2+)

Clean, flat, minimalist dark UI with open negative space, subtle 1px borders, no clutter, no neon gradients.

## API discipline

- No fake URLs or guessed APIs. Inspect downloaded crate source in Cargo's registry whenever a crate API is uncertain.
