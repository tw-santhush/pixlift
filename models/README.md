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

Face pack (optional, `models/faces/`):

| ID | Nickname | File | License |
| --- | --- | --- | --- |
| `face-yunet` | Face Finder (YuNet) | `face_detection_yunet_2026may.onnx` | MIT |
| `face-gfpgan` | Face Enhancer (GFPGAN) | `gfpgan-v1.4.onnx` | Apache-2.0 |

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

## Optional face restoration pack (`models/faces/`)

PixLift can optionally run a two-stage face pass (YuNet detector + GFPGAN v1.4
restorer) **after** the 4x SR upscale. The pack is **not** part of `MODEL_CATALOG`
and never appears in the `MODEL` dropdown. Download it from `ROM // MODEL MANAGER`
-> `FACE RESTORATION (OPTIONAL ADD-ONS)`, or with the CLI. Stored under
`models/faces/`.

### Detector - `face_detection_yunet_2026may` (MIT)

- Source: https://huggingface.co/pollen-robotics/face_detection_yunet_2026may
- License: MIT
- Saved as `models/faces/face_detection_yunet_2026may.onnx` (gitignored)
- Size: 229,738 bytes
- SHA-256: `ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0`
- Direct download:
  https://huggingface.co/pollen-robotics/face_detection_yunet_2026may/resolve/main/face_detection_yunet_2026may.onnx
- ONNX details: FP32, dynamic H/W (`[1, 3, -1, -1]`), BGR 0..255 input, 12
  outputs (`cls`/`obj`/`bbox`/`kps` at strides 8/16/32). Detection runs on the
  pre-upscale source capped to ~960 px, then landmarks scale to the output.
- RTX 5060 Laptop: ~72 ms per source frame (1024x1024 input).

### Restorer - `gfpgan-v1.4` (Apache-2.0 weights; FFHQ CC BY-NC-SA 4.0 data)

- Source: https://huggingface.co/momoapps/optimix-models
- License: Apache-2.0 weights; trained on the FFHQ dataset (CC BY-NC-SA 4.0
  compilation). Whether those terms carry over to the weights is unsettled -
  review before commercial use.
- Saved as `models/faces/gfpgan-v1.4.onnx` (gitignored)
- Size: 170,362,246 bytes
- SHA-256: `6b12e9428c2a0983b2726604f09c4eec9e2e250370c79946a31b139f9befc1ea`
- Direct download:
  https://huggingface.co/momoapps/optimix-models/resolve/main/gfpgan-v1.4.onnx
- ONNX details: FP32 I/O, fixed `[1, 3, 512, 512]` RGB in `-1..1`, output
  `[1, 3, 512, 512]`. Runs on aligned 512x512 crops with a feathered blend.
- RTX 5060 Laptop: ~37 ms per face crop.

## Usage

Place an `.onnx` file in this folder (for example `models/realesr-general-x4v3.onnx`) and run:

```powershell
cargo run -- upscale --input input.png --output out.png --model models/realesr-general-x4v3.onnx --scale 2 --gpu auto
```
