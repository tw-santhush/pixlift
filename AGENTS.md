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
| `eframe` / `egui` | `0.38` | Phase 2 (GUI) | |
| `rfd` | `0.16` | Phase 2 (file dialogs) | |
| `ffmpeg-sidecar` | `2.7` | Phase 3 (video piping) | zero temp PNGs |
| `ort` | `=2.0.0-rc.15` | Phase 1 | DirectML via DirectX 12 |
| `image` | `0.25` | Phase 1 | `default-features = false`, features: `png`, `jpeg`, `webp`, `bmp`, `tiff` |
| `windows` | `0.62` | Phase 1 | only the Win32 features that are needed |

Phase 1 uses only `ort`, `windows`, `image`, `anyhow`, `serde`, and `serde_json`. Do not add `eframe`, `rfd`, or `ffmpeg-sidecar` in Phase 1 (keeps compilation fast).

## Module layout

- `src/gpu.rs` — DXGI adapter enumeration + DirectML device ID mapping.
- `src/tiling.rs` — pure-Rust overlapping tile planner + seamless stitcher.
- `src/upscaler.rs` — `ort` ONNX session, NCHW RGB preprocessing, 4x inference, clamping, 2x Lanczos downsample, alpha-channel edge-bleed and resize.
- `src/video.rs` — (Phase 3) FFmpeg raw rgb24 stdin/stdout piping + audio copy + NVENC detection.
- `src/ui.rs` — (Phase 2) minimalist dark `egui` interface with GPU dropdown and before/after split slider.
- `src/main.rs` — CLI smoke-test entrypoint in Phase 1; launches GUI in Phase 2.

## Model contract (`realesr-general-x4v3` ONNX)

- Input: float32 `[1, 3, H, W]`, RGB, range `0.0..=1.0`, NCHW, dynamic H/W.
- Output: float32 `[1, 3, 4*H, 4*W]`, RGB. Clamp to `0.0..=1.0` before converting to `u8`.
- Default tile size `256` with `16px` overlap, to stay safe on 4–6 GB laptop GPUs.
- Transparency: the model is RGB-only. Bleed nearest opaque edge colors into transparent pixels before upscaling to avoid dark halos, and resize/upscale the alpha channel separately.

## UI style rule (Phase 2+)

Clean, flat, minimalist dark UI with open negative space, subtle 1px borders, no clutter, no neon gradients.

## API discipline

- No fake URLs or guessed APIs. Inspect downloaded crate source in Cargo's registry whenever a crate API is uncertain.
