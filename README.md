<p align="center">
  <img src="docs/banner.svg" alt="PixLift Gold — Retro 4K AI Upscaler" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/tw-santhush/pixlift/releases/latest"><img src="https://img.shields.io/github/v/release/tw-santhush/pixlift?style=flat-square&labelColor=121618&color=D4B46A" alt="Latest Release" /></a>
  <a href="https://github.com/tw-santhush/pixlift/releases"><img src="https://img.shields.io/github/downloads/tw-santhush/pixlift/total?style=flat-square&labelColor=121618&color=6BA8B8" alt="Downloads" /></a>
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11-74B87E?style=flat-square&labelColor=121618" alt="Platform: Windows 10/11" />
  <img src="https://img.shields.io/badge/Stack-Rust%20%2B%20DirectML-D4B46A?style=flat-square&labelColor=121618" alt="Stack: Rust + DirectML" />
  <img src="https://img.shields.io/badge/Tests-147%20passing-74B87E?style=flat-square&labelColor=121618" alt="Tests: 147 passing" />
  <a href="LICENSE"><img src="https://img.shields.io/github/license/tw-santhush/pixlift?style=flat-square&labelColor=121618&color=6BA8B8" alt="License: MIT" /></a>
</p>

<p align="center">
  <a href="https://github.com/tw-santhush/pixlift/releases/latest"><img src="https://img.shields.io/badge/Download%20Latest%20Release-Windows%20x64-D4B46A?style=for-the-badge&labelColor=121618" alt="Download Latest Release (Windows x64)" /></a>
</p>

Native Windows Rust AI image and video upscaler. No Python, no CUDA toolkit, no
Electron or WebView2. Powered by `ort` + DirectML and compact Real-ESRGAN ONNX
models.

---

## Visual Showcase

### Boot sequence
<p align="center">
  <img src="docs/demo-boot.gif" alt="PixLift coin-op boot sequence" width="80%" />
</p>

### Split-screen comparison
<p align="center">
  <img src="docs/demo-split.gif" alt="PixLift SplitPlayer before/after comparison" width="80%" />
</p>

### UI screenshots
<table>
  <tr>
    <td width="50%"><img src="docs/boot.png" alt="PixLift boot screen" /></td>
    <td width="50%"><img src="docs/studio.png" alt="PixLift studio workspace" /></td>
  </tr>
  <tr>
    <td colspan="2"><img src="docs/models.png" alt="PixLift ROM // Model Manager" /></td>
  </tr>
</table>

<!--
### Demo clip
<p align="center">
  <video src="REPLACE_WITH_UPLOADED_MP4_URL" controls muted playsinline width="80%"></video>
</p>
-->

<img src="docs/divider.svg" width="100%" alt="" />

## Features

| Area | What it does |
| --- | --- |
| Coin-op boot | Sprite coin door + CRT beam wipe, synthesized pure-Rust SFX with `SFX` / `CRT FX` toggles. |
| CRT backdrop | Subtle live CRT overlay with scanlines; freezes while a job runs. |
| Split-screen compare | `SplitPlayer` runs synchronized before/after video with true output pills (`AI 4K // 2160P`) and a split slider. |
| Resolution presets | `720p`, `1080p`, `2K`, `4K` target presets. |
| Model Manager | GPU/VRAM-aware `ROM // MODEL MANAGER`, SHA-256-verified downloads, auto `256 px` tiling on small-VRAM GPUs. |
| Batch Queue | Reuses one loaded DirectML session for many files and folders. |
| Video pipeline | Zero-temp-file FFmpeg raw pipes, H.264/HEVC NVENC auto-probe, audio copy or AAC fallback (`.mp4`, `.mkv`, `.mov`). |
| One-click FFmpeg | Built-in FFmpeg downloader with SHA-256 check, or `install-ffmpeg` from CLI. |
| Auto-updater | SHA-256-verified GitHub Releases updater; read-only folders open the releases page instead of asking for UAC. |
| Dual binaries | Native GUI `pixlift.exe` and standalone `pixlift-cli.exe` with a 4-size custom icon. |
| Realism controls | `Full AI`, `Clean`, `Natural` blend + subtle grain. |

<img src="docs/divider.svg" width="100%" alt="" />

## AI Model Lineup & RTX 5060 Benchmarks

All models share the same contract: float32 `[1, 3, H, W]` RGB input in
`0.0..=1.0` (NCHW), float32 4x RGB output clamped to `0.0..=1.0`. Model files
are not committed; download them in-app or via CLI.

| Model | File | Size | Precision | License | VRAM (min / rec) | 640×360 → 2560×1440 (Whole Frame / 256 px tile) |
| --- | --- | --- | --- | --- | --- | --- |
| General v3 FP16 | `realesr-general-x4v3-fp16.onnx` | 2,444,980 B (2.4 MB) | FP16 weights, FP32 I/O | BSD-3-Clause | 2 GB / 4 GB | Not listed |
| General v3 dn50 | `realesr-general-x4v3-dn50.onnx` | 4.86 MB | FP32 | BSD-3-Clause | 2 GB / 4 GB | Not listed |
| Anime v3 FP16 | `realesr-animevideov3.onnx` | 1,253,495 B (1.2 MB) | FP16 weights, FP32 I/O | BSD-3-Clause | 1 GB / 2 GB | Not listed |
| RealESRGAN x4plus | `realesrgan-x4plus.onnx` | 68,811,310 B (68.8 MB) | FP32 | BSD-3-Clause | 4 GB / 6 GB | 2.58 s / 2.60 s |
| 4x-UltraSharpV2 Lite | `ultrasharpv2-lite-fp32.onnx` | 29,911,078 B (29.9 MB) | FP32 | CC BY-NC-SA 4.0 | 4 GB / 6 GB | 1.88 s / 2.36 s |
| 4x-UltraSharpV2 DAT2 | `ultrasharpv2-dat2-fp32.onnx` | 51,800,517 B (51.8 MB) | FP32 | CC BY-NC-SA 4.0 | 6 GB / 12 GB | 53.8 s / 19.1 s |
| 4x-ClearRealityV1 | `4x-ClearRealityV1.onnx` | 1,904,717 B (1.9 MB) | FP32 | CC BY-NC-SA 4.0 | 2 GB / 4 GB | ~10.96 s / 90 frames (2x, 1080p) |

> [!IMPORTANT]
> **License check:** the Real-ESRGAN family (`realesr-*`, `RealESRGAN_x4plus`) is
> **BSD-3-Clause**, which is commercial-friendly with attribution. The
> **UltraSharpV2** models (`4x-UltraSharpV2_Lite`, `4x-UltraSharpV2` DAT2) are
> **CC BY-NC-SA 4.0**: personal / non-commercial use only. They are downloadable
> on demand and are never bundled with PixLift.

Figures above are measured on an RTX 5060 Laptop GPU as recorded in
`models/README.md`; `—` / "Not listed" means no figure is published there for
that model.

**Video & image throughput (RTX 5060 Laptop, `--release`, measured):**

| Case | Result |
| --- | --- |
| Image `800×525` → `3200×2100` (4x, FP32, tile 256) | `1.12 s` |
| Video `720×1280`, 10 frames, 2x, FP16 Whole Frame | `245.75–251.57 ms/frame`, `3.98–4.07 fps` |
| Video `720×1280`, 10 frames, 2x, `realesr-animevideov3` Whole Frame | `178.05 ms/frame`, `5.62 fps` |
| Video `720×1280`, 240 frames, 4x → `2880×5120`, FP16, HEVC NVENC | `~3.2 fps` in GUI (`~75 s` for a 10 s clip) |

### Fast vs. HQ engine guidance (v2.3.0)

- **Fast (ClearReality V1, DirectML)** — recommended for everyday and realistic
  video. ~10.96 s for 90 frames at 2x (1080p) and ~10.13 s at 4x (1440p) on an
  RTX 5060 Laptop 8 GB GPU (~3.4–3.7 min per 1 min clip). Auto-switches when a
  video is loaded; shows an amber warning with `Switch to Fast` if HQ is chosen.
- **HQ (SeedVR2-3B)** — best for still photos/portraits (~28 s/image). Video is
  very slow on 8 GB VRAM (~25–30 min per 3 s clip) due to tiled VAE decoding.

### Optional HQ Engine note

PixLift intentionally pins `numz/ComfyUI-SeedVR2_VideoUpscaler` at commit
`f736211` for standalone CLI execution (v2.5.24 in December 2025 is the final
release of that custom node now that ComfyUI includes native SeedVR2 support).

### Model credit & license (ClearReality V1)

Credit **Kim2091** for `4x-ClearRealityV1`
(`https://openmodeldb.info/models/4x-ClearRealityV1`, downloaded on demand —
never bundled). Displays the `CC-BY-NC-SA-4.0` non-commercial attribution
(`https://creativecommons.org/licenses/by-nc-sa/4.0/`). OpenModelDB lists
`CC-BY-NC-SA-4.0` while Kim2091's Hugging Face model card lists `Apache 2.0`.
Works best on clear faces, hair, and nature shots without heavy grain or strong
bokeh.

### v2.3.0 highlights

- On-demand `clearreality-v1` preset.
- Auto-switch videos to Fast with HQ warning + `Switch to Fast`.
- Fixed HQ `Open Log`.
- Phase-weighted progress bar + sticky label.
- Honest frame count and `1×`/`_hq.mp4` naming.
- Split Compare loads on HQ video completion.

PixLift uses compact single-frame Real-ESRGAN models. They remove noise and
compression and keep edges clean; they do not invent multi-gigabyte diffusion
micro-texture. For live-action clips, try 2x, `dn50`, and `Clean` / `Natural`.

> [!TIP]
> **Honest model tip:** current general super-resolution models (Real-ESRGAN /
> UltraSharpV2) excel at **3D renders, games, CGI, anime, and textures**. Heavily
> compressed or small **human faces** can look waxy or unnatural without a
> dedicated face-restoration pass.

<img src="docs/divider.svg" width="100%" alt="" />

## Quick Start (Portable & CLI)

### Portable zip

1. Download the latest `pixlift-<tag>-windows-x64.zip` from
   [Releases](https://github.com/tw-santhush/pixlift/releases/latest).
2. Extract it to a writable folder (not `Program Files`), for example
   `C:\Tools\PixLift`.
3. Run `pixlift.exe`. Unsigned builds trigger Windows SmartScreen; choose
   **More info → Run anyway**.
4. Optional, in-app: install FFmpeg and download a model (for example
   `General v3 FP16`) from the FFmpeg / Model Manager controls. Both are
   SHA-256 verified.
5. Use the built-in `UPDATE` button to fetch newer releases. If the folder is
   read-only (for example `Program Files`), PixLift does not request UAC; it
   opens the GitHub Releases page instead.
6. Output containers: `.mp4`, `.mkv`, `.mov`. HEVC `.mp4` playback may need VLC,
   PotPlayer, or mpv. Clean Windows PCs may need the Visual C++ Redistributable
   (x64) if runtime DLLs are missing.

### `pixlift-cli.exe`

```powershell
# Inspect GPUs, FFmpeg, and installed models
pixlift-cli.exe list-gpus
pixlift-cli.exe check-ffmpeg
pixlift-cli.exe models

# Optional one-click downloads
pixlift-cli.exe download-model general-fp16
pixlift-cli.exe install-ffmpeg

# Upscale one image (--tile 0 = Whole Frame)
pixlift-cli.exe upscale --input input.png --output out.png `
  --model models/realesr-general-x4v3-fp16.onnx `
  --scale 4 --tile 256 --overlap 16 --gpu auto --strength 100 --grain 0

# Upscale a video with zero temp PNG files
pixlift-cli.exe upscale-video --input clip.mp4 --output clip_2x.mp4 `
  --model models/realesr-general-x4v3-fp16.onnx `
  --scale 2 --tile 0 --overlap 16 --gpu auto --encoder auto --crf 18

# Time per-stage ms/frame (encodes nothing)
pixlift-cli.exe bench-video --input clip.mp4 `
  --model models/realesr-general-x4v3-fp16.onnx `
  --frames 10 --scale 2 --tile 0 --overlap 16 --gpu auto
```

`--encoder` accepts `auto`, `nvenc` (`h264_nvenc`), `hevc` (`hevc_nvenc`), or
`x264`. `--tile 0` means Whole Frame (one DirectML call per frame).

### Build from Source

Use **Windows PowerShell** with Visual Studio 2022 MSVC Build Tools. Do not use
Git Bash: its `link.exe` shadows MSVC's linker. Requires Rust 1.92.0 or newer
(`stable-x86_64-pc-windows-msvc`).

```powershell
Set-Location C:\projects\pixlift
cargo check --all-targets
cargo test
cargo build --release --bins
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\test-portable.ps1
```

## License & Credits

- **PixLift code:** MIT License, Copyright (c) 2026 T.K.D.T.W.Santhush (see
  [`LICENSE`](LICENSE)).
- **Real-ESRGAN models:** BSD-3-Clause, credit to Xintao Wang / Real-ESRGAN.
- **4x-UltraSharpV2 models:** CC BY-NC-SA 4.0, credit to Kim2091. Personal /
  non-commercial use only; never bundled.
- **4x-ClearRealityV1:** CC BY-NC-SA 4.0, credit to Kim2091. Downloaded on
  demand; never bundled.
- **FFmpeg:** LGPL/GPL (per build) — installed separately by the user.
- **DirectML:** `DirectML.dll` runtime from Microsoft.
- **ONNX Runtime:** MIT, via the `ort` crate.
- **egui / eframe:** MIT / Apache-2.0.
