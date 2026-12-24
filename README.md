# PixLift

Native Windows Rust AI image and video upscaler. No Python, no CUDA toolkit, no
Electron or WebView2. Powered by `ort` + DirectML and sub-5 MB Real-ESRGAN ONNX
models.

## Features

- Unified image + video upscaling in one native binary.
- GPU adapter selector for hybrid-GPU laptops (DXGI enumeration).
- Whole Frame or static-padded tiling for low-VRAM GPUs.
- Zero-temp-file FFmpeg piping: decoded `rgb24` frames flow straight through
  inference into the encoder.
- H.264 / HEVC NVENC auto-probe with 4096 px / 8192 px routing and `hvc1`
  MP4/MOV tag.
- Audio copy or AAC fallback depending on container and codec.
- Live before/after split slider and video preview-time scrubber.
- Black & Gold retro-gaming UI theme with toggleable procedural live wallpaper.
- One-click Model Manager downloads and SHA-256-verifies compact ONNX models.
- One-click FFmpeg installer downloads and verifies gyan.dev essentials build.
- Batch Queue reuses one loaded DirectML session for many files and folders.
- Dual binaries `pixlift.exe` (GUI) and `pixlift-cli.exe` (CLI) with custom icon.
- Realism controls (`Full AI`, `Clean`, `Natural` blend + subtle grain) to
  avoid waxy, over-processed footage.

## Honest limits

PixLift uses compact single-frame Real-ESRGAN models. They excel at noise and
compression removal and clean edges. They do not invent multi-gigabyte diffusion
micro-texture. For live-action clips, try `2x`, the `dn50` model, and
`Clean` / `Natural` realism settings.

## Measured benchmarks (RTX 5060 Laptop GPU)

| Case | Result |
| --- | --- |
| Image `800x525` -> `3200x2100` (4x, FP32, tile 256) | `1.12 s` |
| Video (`720x1280`, 10 frames, 2x, DirectML, `--release`): FP32 tile 256 baseline | `949.89 ms/frame` (`1.05 fps`) |
| Video (`720x1280`, 10 frames, 2x, DirectML, `--release`): FP16 Whole Frame | unpack `17.82–18.19 ms`, total `245.75–251.57 ms`, `3.98–4.07 fps` (vs old FP32 tile 256 baseline `949.89 ms` / `1.05 fps`) |
| Video (`720x1280`, 10 frames, 2x, DirectML, `--release`): `realesr-animevideov3` Whole Frame | unpack `18.13 ms`, total `178.05 ms`, `5.62 fps` |
| Video (`720x1280`, 240 frames, 4x -> `2880x5120`, FP16, Whole Frame, HEVC NVENC) | `~3.2 fps` in GUI (`~75 s` for a 10 s clip) |

<!-- Replace with docs/preview.png after capturing new Black & Gold UI -->

## Quick start

1. Download the release zip and extract it.
2. Place `.onnx` models in the `models/` folder (see `models/README.md`).
3. For video mode, install FFmpeg: `winget install Gyan.FFmpeg`.
4. Run `pixlift.exe`. Unsigned builds trigger Windows SmartScreen; choose
   "More info" -> "Run anyway".
5. Supported output containers: `.mp4`, `.mkv`, `.mov`.
6. HEVC `.mp4` playback may need VLC, PotPlayer, or mpv if Windows Media
   Player lacks the HEVC Video Extensions.
7. Clean Windows PCs may need the Microsoft Visual C++ Redistributable (x64) if
   missing runtime DLLs.

## CLI reference

```
pixlift-cli list-gpus [--json]
pixlift-cli check-ffmpeg
pixlift-cli upscale --input <path> --output <path> --model <onnx_path>
                [--scale 2|4] [--tile 0|256] [--overlap 16] [--gpu <id|auto|cpu>]
                [--strength 0..100] [--grain 0..12]
pixlift-cli upscale-video --input <path> --output <path> --model <onnx_path>
                [--scale 2|4] [--tile 0|256] [--overlap 16] [--gpu <id|auto|cpu>]
                [--encoder auto|nvenc|hevc|x264] [--crf 18]
                [--strength 0..100] [--grain 0..12]
pixlift-cli bench-video --input <path> --model <onnx_path>
                [--frames 10] [--scale 2|4] [--tile 0|256|512] [--overlap 16]
                [--gpu <id|auto|cpu>]
pixlift-cli help
```

`pixlift.exe` opens the GUI when double-clicked.

`--tile 0` means Whole Frame (one DirectML call per frame).

## Build from source

Use PowerShell with the VS 2022 MSVC Build Tools. Do not use Git Bash: its
`link.exe` shadows MSVC's linker.

```powershell
Set-Location C:\projects\pixlift
cargo check --all-targets
cargo test
cargo build --release --bins
```

Requires Rust 1.92.0 or newer (stable-x86_64-pc-windows-msvc).

## Attribution and licenses

- PixLift code: MIT (see `LICENSE`).
- Model weights: Real-ESRGAN, BSD-3-Clause. Credit to Xintao Wang / Real-ESRGAN.
  See `models/README.md`.
- DirectML runtime: `DirectML.dll` bundled from Microsoft (Microsoft DirectX 12
  DirectML).
