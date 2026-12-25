# PixLift models

PixLift uses Real-ESRGAN models converted to ONNX. The `.onnx` binaries are **not** committed to this repository (see `.gitignore`); download them into this folder.

The Real-ESRGAN weights are licensed under **BSD-3-Clause**. Keep this attribution and the license text with any copy or redistribution of the weights.

## Model contract

All models used by PixLift follow the same contract:

- Input: float32 `[1, 3, H, W]`, RGB, range `0.0..=1.0`, NCHW, dynamic H/W.
- Output: float32 `[1, 3, 4*H, 4*W]`, RGB, range clamped to `0.0..=1.0` before converting to `u8`.
- Uppercase RGB channel order. Alpha is not handled by the model (see `src/upscaler.rs`).

## Model lineup (nicknames)

| ID | Nickname | File | License |
| --- | --- | --- | --- |
| `general-fp16` | Fast General | `realesr-general-x4v3-fp16.onnx` | BSD-3-Clause |
| `general-dn50` | Fast Clean & Denoise | `realesr-general-x4v3-dn50.onnx` | BSD-3-Clause |
| `anime-v3` | Anime & 2D | `realesr-animevideov3.onnx` | BSD-3-Clause |
| `x4plus` | Natural Photo & Video | `realesrgan-x4plus.onnx` | BSD-3-Clause |
| `ultrasharp-lite` | Fast 3D & Games | `ultrasharpv2-lite-fp32.onnx` | CC BY-NC-SA 4.0 |
| `ultrasharp-dat2` | Sharp 3D & Games | `ultrasharpv2-dat2-fp32.onnx` | CC BY-NC-SA 4.0 |

## Verified sources

### Quality — `RealESRGAN_x4plus` (BSD-3-Clause)

- Source: https://huggingface.co/liangmu261004/real-esrgan-onnx
- License: BSD-3-Clause (upstream Real-ESRGAN, Copyright (c) 2021 Xintao Wang)
- Saved as `models/realesrgan-x4plus.onnx` (gitignored)
- Size: 68,811,310 bytes
- SHA-256: `3767c17388381cfca3d7196a4a517737fefc22b57c9fd98d3bae78e98e2bebc9`
- Direct download:
  https://huggingface.co/liangmu261004/real-esrgan-onnx/resolve/main/RealESRGAN_x4plus.onnx
- ONNX details: FP32, opset 17, dynamic H/W, 4x scale. Same contract as the other models.
- VRAM: 4 GB minimum, 6 GB recommended.
- Tested on RTX 5060 Laptop (7899 MB), 640x360 -> 2560x1440: 2.58 s Whole Frame,
  2.60 s with 256 px tiles. Whole Frame vs 256 px tile PSNR 47.5 dB (no visible seams).

### Quality (non-commercial) — `4x-UltraSharpV2_Lite` (CC BY-NC-SA 4.0)

- Source: https://huggingface.co/Kim2091/UltraSharpV2
- License: CC BY-NC-SA 4.0 — non-commercial use only. Never bundle it with PixLift.
- Saved as `models/ultrasharpv2-lite-fp32.onnx` (gitignored)
- Size: 29,911,078 bytes
- SHA-256: `ba692ad6c7b59bdebbaa9951c9ef5295a6d69e7444f1c46824c3cafdaab067a8`
- Direct download:
  https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2_Lite_fp32_op17.onnx
- Architecture: RealPLKSR. FP32, opset 17, dynamic H/W, 4x scale.
- VRAM: 4 GB minimum, 6 GB recommended.
- Tested on RTX 5060 Laptop, 640x360 -> 2560x1440: 1.88 s Whole Frame, 2.36 s with
  256 px tiles. Whole Frame vs tile PSNR 58.3 dB (no visible seams).
- The FP16 build (`4x-UltraSharpV2_Lite_fp16_op17.onnx`) is **not** used: it declares an
  FP16 input tensor, while PixLift feeds float32. DirectML fails with
  `Unexpected input data type. Actual: (tensor(float)), expected: (tensor(float16))`.

### Heavy (non-commercial) — `4x-UltraSharpV2` DAT2 (CC BY-NC-SA 4.0)

- Source: https://huggingface.co/Kim2091/UltraSharpV2
- License: CC BY-NC-SA 4.0 — non-commercial use only. Never bundle it with PixLift.
- Saved as `models/ultrasharpv2-dat2-fp32.onnx` (gitignored)
- Size: 51,800,517 bytes
- SHA-256: `6c0201e3403745f39a9aa5273c50ed084cf6c4af5a71a4654c30252cf19bf0a5`
- Direct download:
  https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2_fp32_op17.onnx
- Architecture: DAT2. FP32, opset 17, dynamic H/W, 4x scale. No FP16 build is used.
- VRAM: 6 GB minimum, 12 GB recommended. Suggested tile: 256 px.
- Tested on RTX 5060 Laptop, 640x360 -> 2560x1440: 53.8 s Whole Frame, 19.1 s with
  256 px tiles. Output is clean (no black or NaN pixels).
- Stills and short clips only: one 640x360 frame takes 19 s or more.

### Compact models

### General photos and video — `realesr-general-x4v3`

- Source: https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx
- License: BSD-3-Clause (Real-ESRGAN weights)
- ONNX details: dynamic axes, opset 17, 4x scale.
- Variants: FP32 (4.9 MB) and FP16-weight (2.4 MB).

#### Recommended for NVIDIA / AMD GPUs: FP16 weights

- File: `onnx/model_fp16.onnx` from the source repo, saved as
  `models/realesr-general-x4v3-fp16.onnx` (about 2.3 MiB, 2,444,980 bytes).
- SHA-256: `19e86172c2f4345a40ac5b3467bcaa6702623d24f3defdf9feceb7a070f28288`
- The weights are stored in FP16 for faster DirectML inference, while the
  input and output tensors stay float32. It is a drop-in replacement: no code
  changes are needed, and it follows the same model contract below.
- Direct download:
  https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model_fp16.onnx
- Use `models/realesr-general-x4v3.onnx` (FP32) when you want the reference
  weights or run on CPU.

### Gentler realistic model — `realesr-general-x4v3-dn50`

- Source: https://huggingface.co/Danielmm78/realesrgan-general-x4v3 (duplicated from https://huggingface.co/techycoder/realesrgan-general-x4v3)
- License: BSD-3-Clause (Real-ESRGAN weights)
- ONNX details: dynamic axes, opset 17, 4x scale, 4.86 MB.
- A 50/50 blend of the official `realesr-general-x4v3.pth` and
  `realesr-general-wdn-x4v3.pth`, so it produces a softer, less waxy result
  on realistic footage. Same `input`/`output` float32 `[1, 3, h, w]` ->
  `[1, 3, 4h, 4w]` contract.
- SHA256: `152a44621a7906878d0a580c0347e8bcce78bafeb949af99383fba13e81f253a`
- Save as `models/realesr-general-x4v3-dn50.onnx` (gitignored).

### 2D, anime, and fast video — `realesr-animevideov3`

- Source: https://huggingface.co/skillsafe-ai/realesr-animevideov3
- License: BSD-3-Clause (Real-ESRGAN weights)
- ONNX details: opset 17, dynamic H/W, 4x scale.
- Model contract: `input` float32 `[batch, 3, height, width]` -> `output`
  float32 `[batch, 3, height_x4, width_x4]`.
- Recommended for NVIDIA / AMD GPUs: FP16 weights
  - File: `model_fp16.onnx` from the source repo, saved as
    `models/realesr-animevideov3.onnx` (1,253,495 bytes).
  - SHA256: `3e8ba0496441c428408c9b8f1192d956100095f4a978322aa93fcd630ce144c9`
  - Direct download:
    https://huggingface.co/skillsafe-ai/realesr-animevideov3/resolve/main/model_fp16.onnx

## Usage

## Face restoration

Phase 11 YuNet + GFPGAN face pass has been removed. Real-world portraits and faces will be handled by the upcoming optional SeedVR2 HQ Realistic Engine (Phase 12).

## Usage

Place an `.onnx` file in this folder (for example `models/realesr-general-x4v3.onnx`) and run:

```powershell
cargo run -- upscale --input input.png --output out.png --model models/realesr-general-x4v3.onnx --scale 2 --gpu auto
```

## Optional HQ Realistic Engine (SeedVR2-3B, Phase 12)

PixLift can optionally call an external SeedVR2-3B engine installed on demand in
`%LOCALAPPDATA%\PixLift\hq_engine\`. It is NOT bundled with `pixlift.exe`.

- Upstream: https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler (version 2.5.24, pinned commit f7362118d67db1045f4374428a0f5c814c7d0b7a; upstream has no v2.5.24 tag), Apache-2.0.
- inference_cli.py has no audio handling; PixLift muxes original audio back via FFmpeg.

Verified files:

| File | URL | Size (bytes) | SHA-256 |
| --- | --- | --- | --- |
| ema_vae_fp16.safetensors | https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors | 501324814 | 20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1 |
| seedvr2_ema_3b-Q8_0.gguf | https://huggingface.co/AInVFX/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b-Q8_0.gguf | 3660613984 | be0d60083a2051a265eb4b77f28edf494e6db67ffc250216f32b72292e5cbd96 |
| seedvr2_ema_3b-Q4_K_M.gguf | https://huggingface.co/AInVFX/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b-Q4_K_M.gguf | 1995344224 | e665e3909de1a8c88a69c609bca9d43ff5a134647face2ce4497640cc3597f0e |

Install with `scripts/install-hq-engine.ps1 -Model q8` (requires Python 3.12+, git).
PyTorch cu128 is used for RTX 50-series (sm_120) support.
