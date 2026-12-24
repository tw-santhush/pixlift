# PixLift models

PixLift uses Real-ESRGAN models converted to ONNX. The `.onnx` binaries are **not** committed to this repository (see `.gitignore`); download them into this folder.

The Real-ESRGAN weights are licensed under **BSD-3-Clause**. Keep this attribution and the license text with any copy or redistribution of the weights.

## Model contract

All models used by PixLift follow the same contract:

- Input: float32 `[1, 3, H, W]`, RGB, range `0.0..=1.0`, NCHW, dynamic H/W.
- Output: float32 `[1, 3, 4*H, 4*W]`, RGB, range clamped to `0.0..=1.0` before converting to `u8`.
- Uppercase RGB channel order. Alpha is not handled by the model (see `src/upscaler.rs`).

## Verified sources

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

Place an `.onnx` file in this folder (for example `models/realesr-general-x4v3.onnx`) and run:

```powershell
cargo run -- upscale --input input.png --output out.png --model models/realesr-general-x4v3.onnx --scale 2 --gpu auto
```
