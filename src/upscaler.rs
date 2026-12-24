//! ONNX Runtime + DirectML upscaler for Real-ESRGAN models.
//!
//! Model contract (for example `realesr-general-x4v3`):
//! * Input:  float32 `[1, 3, H, W]`, RGB, range `0.0..=1.0`, NCHW, dynamic H/W.
//! * Output: float32 `[1, 3, 4*H, 4*W]`, RGB, clamped to `0.0..=1.0` before
//!   converting to `u8`.
//!
//! The model is RGB-only. For images with transparency, the nearest opaque
//! colors are bled into fully transparent pixels before upscaling (to avoid
//! dark halos), and the alpha channel is resized separately with Lanczos3.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use anyhow::{anyhow, Context, Result};
use image::codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder};
use image::imageops::FilterType;
use image::{DynamicImage, ExtendedColorType, GrayImage, ImageEncoder, RgbImage, RgbaImage};
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::value::Tensor;

use crate::gpu;
use crate::tiling::{plan_tiles, stitch_tile_rgb};

/// Native upscale factor of the Real-ESRGAN models used by PixLift.
pub const MODEL_SCALE: usize = 4;

/// Result of a cancellable upscale.
pub enum UpscaleOutcome {
    /// The upscaled image, kept as RGBA pixels in memory for the GUI preview
    /// and for saving to disk without re-reading a PNG.
    Completed(RgbaImage),
    /// The cancel flag was set before all tiles finished. No output was built.
    Cancelled,
}

/// Result of a cancellable RGB-only upscale (video frames).
///
/// The buffer is interleaved RGB with `ceil(width * scale)` x
/// `ceil(height * scale)` pixels (always exact for scale 2 and 4).
pub enum UpscaleRgbOutcome {
    /// The upscaled RGB frame, kept in memory for piping to FFmpeg.
    Completed(Vec<u8>),
    /// The cancel flag was set before all tiles finished. No output was built.
    Cancelled,
}

/// Device selection for inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// Pick the recommended dedicated GPU, then fall back to CPU.
    Auto,
    /// ONNX Runtime CPU execution provider.
    Cpu,
    /// DirectML with an explicit DXGI adapter index.
    DirectMl(i32),
}

/// PixLift returns the same ONNX Runtime environment for the whole process;
/// ONNX Runtime allows only one environment per process.
fn shared_environment() -> Result<Environment> {
    static ENV: OnceLock<Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env.clone());
    }
    let env = ort::init()
        .with_name("pixlift")
        .build()
        .map_err(|e| anyhow!("Failed to initialize ONNX Runtime: {e}"))?;
    if ENV.set(env.clone()).is_err() {
        if let Some(existing) = ENV.get() {
            return Ok(existing.clone());
        }
    }
    Ok(env)
}

/// A loaded model session, ready to upscale images.
pub struct Engine {
    session: Session,
    input_name: String,
    output_name: String,
    device_label: String,
}

impl Engine {
    /// Load an `.onnx` model on the chosen device.
    ///
    /// `Device::Auto` uses the recommended dedicated DXGI GPU through
    /// DirectML, and falls back to CPU (with a warning) if no GPU is found or
    /// DirectML session creation fails.
    pub fn load(model_path: &Path, device: Device) -> Result<Self> {
        if !model_path.is_file() {
            return Err(anyhow!("Model file not found: {}", model_path.display()));
        }
        match device {
            Device::Cpu => Self::load_cpu(model_path),
            Device::DirectMl(device_id) => Self::load_directml(model_path, device_id, None),
            Device::Auto => {
                let gpus = match gpu::enumerate_gpus() {
                    Ok(gpus) => gpus,
                    Err(e) => {
                        eprintln!("warning: could not list GPUs ({e:#}); using CPU");
                        return Self::load_cpu(model_path);
                    }
                };
                let Some(recommended) = gpu::recommended_gpu(&gpus) else {
                    eprintln!("warning: no DXGI adapter found; using CPU");
                    return Self::load_cpu(model_path);
                };
                match Self::load_directml(model_path, recommended.device_id, Some(&recommended.name)) {
                    Ok(engine) => Ok(engine),
                    Err(e) => {
                        eprintln!(
                            "warning: DirectML on GPU {} ({}) failed: {e:#}; falling back to CPU",
                            recommended.device_id, recommended.name
                        );
                        Self::load_cpu(model_path)
                    }
                }
            }
        }
    }

    /// Human-readable description of the active device.
    pub fn device_label(&self) -> &str {
        &self.device_label
    }

    fn load_cpu(model_path: &Path) -> Result<Self> {
        let session = build_session(model_path, None)?;
        Self::from_session(session, "CPU".to_string())
    }

    fn load_directml(model_path: &Path, device_id: i32, gpu_name: Option<&str>) -> Result<Self> {
        let session = build_session(model_path, Some(device_id))?;
        let label = match gpu_name {
            Some(name) if !name.is_empty() => format!("DirectML (device {device_id}: {name})"),
            _ => format!("DirectML (device {device_id})"),
        };
        Self::from_session(session, label)
    }

    fn from_session(session: Session, device_label: String) -> Result<Self> {
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| anyhow!("Model has no inputs"))?;
        let output_name = session
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .ok_or_else(|| anyhow!("Model has no outputs"))?;
        Ok(Self {
            session,
            input_name,
            output_name,
            device_label,
        })
    }

    /// Upscale `image` by `scale` (2 or 4) using overlapping tiles.
    ///
    /// `progress` is called with `(tiles_done, tiles_total)` after each tile.
    pub fn upscale(
        &mut self,
        image: &DynamicImage,
        scale: u32,
        tile_size: usize,
        overlap: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<DynamicImage> {
        // A flag that is never set keeps the original, non-cancellable behavior.
        let never_cancel = AtomicBool::new(false);
        self.upscale_dynamic(image, scale, tile_size, overlap, &never_cancel, progress)?
            .ok_or_else(|| anyhow!("Upscaling was cancelled"))
    }

    /// Upscale `image` and return RGBA pixels in memory for the GUI.
    ///
    /// The cancel flag is checked before each tile. When it is set, the call
    /// returns [`UpscaleOutcome::Cancelled`] without building an output image.
    /// `progress` is called with `(tiles_done, tiles_total)` after each tile.
    pub fn upscale_cancellable(
        &mut self,
        image: &DynamicImage,
        scale: u32,
        tile_size: usize,
        overlap: usize,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<UpscaleOutcome> {
        match self.upscale_dynamic(image, scale, tile_size, overlap, cancel, progress)? {
            Some(image) => Ok(UpscaleOutcome::Completed(image.to_rgba8())),
            None => Ok(UpscaleOutcome::Cancelled),
        }
    }

    /// Upscale a raw interleaved `rgb24` frame (no alpha channel) by `scale`
    /// (2 or 4) using overlapping tiles.
    ///
    /// This is the fast path for video frames: it skips the alpha bleed and
    /// the RGBA split/compose work, and reuses the same tile planner, model
    /// call, and stitching helpers as [`Engine::upscale`]. The returned
    /// buffer is interleaved `rgb24` at `width * scale` x `height * scale`.
    ///
    /// `on_tile` is called with `(tiles_done, tiles_total)` after each tile.
    /// The cancel flag is checked before each tile. When it is set, the call
    /// returns [`UpscaleRgbOutcome::Cancelled`] without building an output.
    pub fn upscale_rgb_cancellable(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        scale: u32,
        tile_size: usize,
        overlap: usize,
        cancel: &AtomicBool,
        mut on_tile: impl FnMut(usize, usize),
    ) -> Result<UpscaleRgbOutcome> {
        if scale != 2 && scale != 4 {
            return Err(anyhow!("Scale must be 2 or 4 (got {scale})"));
        }
        let width = width as usize;
        let height = height as usize;
        if width == 0 || height == 0 {
            return Err(anyhow!("Input frame has zero width or height"));
        }
        let frame_bytes = width * height * 3;
        if rgb.len() < frame_bytes {
            return Err(anyhow!(
                "RGB frame buffer is too small: got {} bytes, expected {frame_bytes} for {width}x{height}",
                rgb.len()
            ));
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(UpscaleRgbOutcome::Cancelled);
        }

        // Same tiling, NCHW packing, clamping and stitching as images.
        let Some(rgb4) = self.run_tiled(
            &rgb[..frame_bytes],
            width,
            height,
            tile_size,
            overlap,
            Some(cancel),
            &mut on_tile,
        )? else {
            return Ok(UpscaleRgbOutcome::Cancelled);
        };
        if cancel.load(Ordering::Relaxed) {
            return Ok(UpscaleRgbOutcome::Cancelled);
        }

        let scale = scale as usize;
        let out_w = width * scale;
        let out_h = height * scale;
        let final_rgb = if scale == 2 {
            resize_rgb(
                &rgb4,
                width * MODEL_SCALE,
                height * MODEL_SCALE,
                out_w,
                out_h,
                FilterType::Lanczos3,
            )
        } else {
            rgb4
        };
        Ok(UpscaleRgbOutcome::Completed(final_rgb))
    }

    /// Shared implementation. Returns `Ok(None)` when cancelled.
    fn upscale_dynamic(
        &mut self,
        image: &DynamicImage,
        scale: u32,
        tile_size: usize,
        overlap: usize,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Option<DynamicImage>> {
        if scale != 2 && scale != 4 {
            return Err(anyhow!("Scale must be 2 or 4 (got {scale})"));
        }
        let scale = scale as usize;

        let rgba = image.to_rgba8();
        let width = rgba.width() as usize;
        let height = rgba.height() as usize;
        if width == 0 || height == 0 {
            return Err(anyhow!("Input image has zero width or height"));
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }

        let prepared = prepare_rgb_and_alpha(rgba.as_raw(), width, height);
        let Some(rgb4) = self.run_tiled(
            &prepared.rgb,
            width,
            height,
            tile_size,
            overlap,
            Some(cancel),
            progress,
        )? else {
            return Ok(None);
        };
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }

        let out_w = width * scale;
        let out_h = height * scale;
        let final_rgb = if scale == 2 {
            resize_rgb(
                &rgb4,
                width * MODEL_SCALE,
                height * MODEL_SCALE,
                out_w,
                out_h,
                FilterType::Lanczos3,
            )
        } else {
            rgb4
        };

        if let Some(alpha) = prepared.alpha {
            let alpha_out = resize_alpha(&alpha, width, height, out_w, out_h);
            let out = compose_rgba(&final_rgb, &alpha_out);
            let img = RgbaImage::from_raw(out_w as u32, out_h as u32, out).ok_or_else(|| {
                anyhow!("Failed to build output RGBA image ({out_w}x{out_h})")
            })?;
            Ok(Some(DynamicImage::ImageRgba8(img)))
        } else {
            let img = RgbImage::from_raw(out_w as u32, out_h as u32, final_rgb)
                .ok_or_else(|| anyhow!("Failed to build output RGB image ({out_w}x{out_h})"))?;
            Ok(Some(DynamicImage::ImageRgb8(img)))
        }
    }

    /// Run the model over the whole image tile by tile, returning a 4x RGB
    /// buffer with overlap margins cropped away. Returns `Ok(None)` when
    /// cancelled between tiles.
    fn run_tiled(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        tile_size: usize,
        overlap: usize,
        cancel: Option<&AtomicBool>,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Option<Vec<u8>>> {
        let tiles = plan_tiles(width, height, tile_size, overlap);
        if tiles.is_empty() {
            return Err(anyhow!(
                "No tiles planned for {width}x{height} image (tile size {tile_size})"
            ));
        }
        let out_w = width * MODEL_SCALE;
        let out_h = height * MODEL_SCALE;
        let mut out = vec![0u8; out_w * out_h * 3];

        let total = tiles.len();
        progress(0, total);
        for (index, tile) in tiles.iter().enumerate() {
            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return Ok(None);
            }
            // Crop this tile from the source RGB buffer.
            let row_bytes = tile.width * 3;
            let mut tile_rgb = vec![0u8; row_bytes * tile.height];
            for row in 0..tile.height {
                let src_start = ((tile.y + row) * width + tile.x) * 3;
                let dst_start = row * row_bytes;
                tile_rgb[dst_start..dst_start + row_bytes]
                    .copy_from_slice(&rgb[src_start..src_start + row_bytes]);
            }

            let nchw = pack_nchw_rgb(&tile_rgb, tile.width, tile.height);
            let tile_out = self.run_tile(nchw, tile.width, tile.height)?;

            let tile_out_w = tile.width * MODEL_SCALE;
            let tile_out_h = tile.height * MODEL_SCALE;
            stitch_tile_rgb(
                &mut out,
                out_w,
                out_h,
                tile,
                &tile_out,
                tile_out_w,
                tile_out_h,
                MODEL_SCALE,
            )
            .map_err(|e| anyhow!("Tile stitching failed: {e}"))?;

            progress(index + 1, total);
        }
        Ok(Some(out))
    }

    /// Run one tile through the model. `nchw` is a `[1, 3, height, width]`
    /// float tensor in `0.0..=1.0`. Returns the clamped RGB `u8` output at
    /// 4x size.
    fn run_tile(&mut self, nchw: Vec<f32>, width: usize, height: usize) -> Result<Vec<u8>> {
        let tensor = Tensor::from_array(([1usize, 3, height, width], nchw))
            .map_err(|e| anyhow!("Failed to create input tensor: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| anyhow!("ONNX Runtime inference failed: {e}"))?;

        let output = outputs
            .get(self.output_name.as_str())
            .ok_or_else(|| anyhow!("Model output '{}' not found", self.output_name))?;

        let (shape, data) = output
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Failed to read model output tensor as float32: {e}"))?;

        let dims: &[i64] = &**shape;
        let expected = [
            1,
            3,
            (height * MODEL_SCALE) as i64,
            (width * MODEL_SCALE) as i64,
        ];
        if dims != expected {
            return Err(anyhow!(
                "Unexpected model output shape {dims:?}; expected {expected:?} (is this a 4x RGB model?)"
            ));
        }

        let out_w = width * MODEL_SCALE;
        let out_h = height * MODEL_SCALE;
        if data.len() != out_w * out_h * 3 {
            return Err(anyhow!(
                "Model returned {} floats, expected {} for {out_w}x{out_h} RGB",
                data.len(),
                out_w * out_h * 3
            ));
        }

        Ok(unpack_nchw_rgb_clamped(data, out_w, out_h))
    }
}

fn build_session(model_path: &Path, directml_device_id: Option<i32>) -> Result<Session> {
    let env = shared_environment()?;
    let builder = Session::builder(&env)
        .map_err(|e| anyhow!("Failed to create ONNX Runtime session builder: {e}"))?;

    let mut builder = match directml_device_id {
        Some(device_id) => builder
            .with_execution_providers([ep::DirectML::default().with_device_id(device_id).build()])
            .map_err(|e| {
                anyhow!("Failed to register DirectML execution provider for device {device_id}: {e}")
            })?,
        None => builder,
    };

    builder.commit_from_file(model_path).map_err(|e| {
        anyhow!(
            "Failed to load ONNX model '{}': {e}",
            model_path.display()
        )
    })
}

/// RGB pixels prepared for the RGB-only model, plus the optional alpha plane.
pub struct PreparedRgb {
    /// Interleaved RGB. Transparent pixels carry bled edge colors.
    pub rgb: Vec<u8>,
    /// Original alpha plane when the image has any non-opaque pixel.
    pub alpha: Option<Vec<u8>>,
}

/// Split RGBA into RGB + optional alpha.
///
/// If any pixel is not fully opaque, the alpha plane is extracted and the RGB
/// colors of fully transparent pixels are replaced with the nearest opaque
/// pixel colors so the model does not see black fringes. If every pixel is
/// fully opaque, `alpha` is `None` and RGB is copied unchanged.
pub fn prepare_rgb_and_alpha(rgba: &[u8], width: usize, height: usize) -> PreparedRgb {
    let pixels = width * height;
    if pixels == 0 || rgba.len() < pixels * 4 {
        return PreparedRgb {
            rgb: Vec::new(),
            alpha: None,
        };
    }
    let rgba = &rgba[..pixels * 4];
    let has_alpha = rgba.chunks_exact(4).any(|p| p[3] != 255);

    if !has_alpha {
        let mut rgb = Vec::with_capacity(pixels * 3);
        for px in rgba.chunks_exact(4) {
            rgb.extend_from_slice(&px[..3]);
        }
        return PreparedRgb { rgb, alpha: None };
    }

    let mut bled = rgba.to_vec();
    bleed_rgb_into_transparent(&mut bled, width, height);

    let mut rgb = Vec::with_capacity(pixels * 3);
    let mut alpha = Vec::with_capacity(pixels);
    for px in bled.chunks_exact(4) {
        rgb.extend_from_slice(&px[..3]);
        alpha.push(px[3]);
    }
    PreparedRgb {
        rgb,
        alpha: Some(alpha),
    }
}

/// Bleed the nearest non-transparent pixel colors into fully transparent
/// pixels (`alpha == 0`). Alpha values are not changed. Works in place on
/// interleaved RGBA.
pub fn bleed_rgb_into_transparent(rgba: &mut [u8], width: usize, height: usize) {
    let pixels = width * height;
    if pixels == 0 || rgba.len() < pixels * 4 || width == 0 || height == 0 {
        return;
    }

    let mut filled = vec![false; pixels];
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(pixels);

    // Any pixel with visible alpha is a color source.
    for i in 0..pixels {
        if rgba[i * 4 + 3] > 0 {
            filled[i] = true;
            queue.push_back(i);
        }
    }
    if queue.is_empty() {
        return;
    }

    while let Some(i) = queue.pop_front() {
        let x = i % width;
        let y = i / width;
        let r = rgba[i * 4];
        let g = rgba[i * 4 + 1];
        let b = rgba[i * 4 + 2];

        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                    continue;
                }
                let j = ny as usize * width + nx as usize;
                if !filled[j] && rgba[j * 4 + 3] == 0 {
                    filled[j] = true;
                    rgba[j * 4] = r;
                    rgba[j * 4 + 1] = g;
                    rgba[j * 4 + 2] = b;
                    queue.push_back(j);
                }
            }
        }
    }
}

/// Resize an alpha plane to the final output size with Lanczos3.
pub fn resize_alpha(
    alpha: &[u8],
    width: usize,
    height: usize,
    out_width: usize,
    out_height: usize,
) -> Vec<u8> {
    let gray = match GrayImage::from_raw(width as u32, height as u32, alpha.to_vec()) {
        Some(img) => img,
        None => return Vec::new(),
    };
    image::imageops::resize(
        &gray,
        out_width as u32,
        out_height as u32,
        FilterType::Lanczos3,
    )
    .into_raw()
}

/// Interleave upscaled RGB and resized alpha into RGBA.
pub fn compose_rgba(rgb: &[u8], alpha: &[u8]) -> Vec<u8> {
    let pixels = alpha.len().min(rgb.len() / 3);
    let mut out = vec![0u8; pixels * 4];
    for i in 0..pixels {
        out[i * 4] = rgb[i * 3];
        out[i * 4 + 1] = rgb[i * 3 + 1];
        out[i * 4 + 2] = rgb[i * 3 + 2];
        out[i * 4 + 3] = alpha[i];
    }
    out
}

/// Resize an interleaved RGB buffer with the given filter.
fn resize_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    out_width: usize,
    out_height: usize,
    filter: FilterType,
) -> Vec<u8> {
    let img = match RgbImage::from_raw(width as u32, height as u32, rgb.to_vec()) {
        Some(img) => img,
        None => return Vec::new(),
    };
    image::imageops::resize(&img, out_width as u32, out_height as u32, filter).into_raw()
}

/// Pack interleaved RGB `u8` into NCHW float32 in `0.0..=1.0`.
pub fn pack_nchw_rgb(rgb: &[u8], width: usize, height: usize) -> Vec<f32> {
    let pixels = width * height;
    let mut out = vec![0.0f32; pixels * 3];
    for i in 0..pixels {
        out[i] = rgb[i * 3] as f32 / 255.0;
        out[pixels + i] = rgb[i * 3 + 1] as f32 / 255.0;
        out[2 * pixels + i] = rgb[i * 3 + 2] as f32 / 255.0;
    }
    out
}

/// Unpack NCHW float32 to interleaved RGB `u8`, clamping to `0.0..=1.0`.
/// Non-finite values (NaN, infinities) become `0` / clamped bounds safely.
pub fn unpack_nchw_rgb_clamped(data: &[f32], width: usize, height: usize) -> Vec<u8> {
    let pixels = width * height;
    let mut out = vec![0u8; pixels * 3];
    for i in 0..pixels {
        out[i * 3] = unit_to_u8(data[i]);
        out[i * 3 + 1] = unit_to_u8(data[pixels + i]);
        out[i * 3 + 2] = unit_to_u8(data[2 * pixels + i]);
    }
    out
}

fn unit_to_u8(value: f32) -> u8 {
    if value.is_nan() {
        return 0;
    }
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Save an image. PNG files use fast compression and no row filter; other
/// formats use the `image` crate's default encoder for the file extension.
pub fn save_image(image: &DynamicImage, path: &Path) -> Result<()> {
    if is_png_path(path) {
        write_png_fast(
            image.as_bytes(),
            image.width(),
            image.height(),
            ExtendedColorType::from(image.color()),
            path,
        )
    } else {
        image
            .save(path)
            .with_context(|| format!("Failed to save output image '{}'", path.display()))
    }
}

/// Save full-resolution RGBA pixels kept in memory (the GUI's Save As).
/// PNG files use fast compression and no row filter; other formats use the
/// `image` crate's default encoder for the file extension.
pub fn save_rgba_image(image: &RgbaImage, path: &Path) -> Result<()> {
    if is_png_path(path) {
        write_png_fast(
            image.as_raw(),
            image.width(),
            image.height(),
            ExtendedColorType::Rgba8,
            path,
        )
    } else {
        DynamicImage::ImageRgba8(image.clone())
            .save(path)
            .with_context(|| format!("Failed to save output image '{}'", path.display()))
    }
}

fn is_png_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("png"))
        .unwrap_or(false)
}

fn write_png_fast(
    bytes: &[u8],
    width: u32,
    height: u32,
    color_type: ExtendedColorType,
    path: &Path,
) -> Result<()> {
    let file = File::create(path)
        .with_context(|| format!("Failed to create output file '{}'", path.display()))?;
    let mut writer = BufWriter::new(file);
    let encoder = PngEncoder::new_with_quality(
        &mut writer,
        CompressionType::Fast,
        PngFilterType::NoFilter,
    );
    encoder
        .write_image(bytes, width, height, color_type)
        .map_err(|e| anyhow!("Failed to encode PNG '{}': {e}", path.display()))?;
    writer
        .flush()
        .with_context(|| format!("Failed to flush output file '{}'", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nchw_pack_layout_is_planar_rgb() {
        // 2x1 pixels: (10, 20, 30) and (40, 50, 60)
        let rgb = [10u8, 20, 30, 40, 50, 60];
        let packed = pack_nchw_rgb(&rgb, 2, 1);
        assert_eq!(packed.len(), 6);
        assert!((packed[0] - 10.0 / 255.0).abs() < 1e-6);
        assert!((packed[1] - 40.0 / 255.0).abs() < 1e-6);
        assert!((packed[2] - 20.0 / 255.0).abs() < 1e-6);
        assert!((packed[3] - 50.0 / 255.0).abs() < 1e-6);
        assert!((packed[4] - 30.0 / 255.0).abs() < 1e-6);
        assert!((packed[5] - 60.0 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn nchw_pack_unpack_roundtrip() {
        let (w, h) = (3, 2);
        let rgb: Vec<u8> = vec![
            0, 1, 2, 3, 4, 5, 127, 128, 129, 200, 250, 254, 255, 64, 32, 17, 99, 201,
        ];
        let packed = pack_nchw_rgb(&rgb, w, h);
        assert!(packed.iter().all(|v| (0.0..=1.0).contains(v)));
        let unpacked = unpack_nchw_rgb_clamped(&packed, w, h);
        assert_eq!(unpacked, rgb);
    }

    #[test]
    fn unpack_clamps_out_of_range_and_non_finite_values() {
        // 4 pixels; planes: R, G, B.
        let data = [
            -1.0f32, 2.0, f32::INFINITY, f32::NEG_INFINITY, // R
            0.5, f32::NAN, 0.25, 1.5, // G
            0.0, 1.0, 0.75, 0.001, // B
        ];
        let out = unpack_nchw_rgb_clamped(&data, 4, 1);
        let expected: [u8; 12] = [
            0, 128, 0, // px 0
            255, 0, 255, // px 1
            255, 64, 191, // px 2
            0, 255, 0, // px 3
        ];
        assert_eq!(out, expected);
    }

    #[test]
    fn alpha_bleed_fills_transparent_pixels_with_nearest_color() {
        // 3x1: opaque red, transparent, transparent.
        let mut rgba = [
            255, 0, 0, 255, // opaque red
            0, 0, 0, 0, // transparent
            0, 0, 0, 0, // transparent
        ];
        bleed_rgb_into_transparent(&mut rgba, 3, 1);
        assert_eq!(&rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(&rgba[4..8], &[255, 0, 0, 0]);
        assert_eq!(&rgba[8..12], &[255, 0, 0, 0]);
    }

    #[test]
    fn alpha_bleed_handles_2d_distances_and_leaves_alpha_unchanged() {
        // 3x3 with one opaque blue center pixel.
        let mut rgba = vec![0u8; 3 * 3 * 4];
        rgba[(1 * 3 + 1) * 4..(1 * 3 + 1) * 4 + 4].copy_from_slice(&[0, 0, 255, 255]);
        bleed_rgb_into_transparent(&mut rgba, 3, 3);
        for i in 0..9 {
            assert_eq!(rgba[i * 4], 0);
            assert_eq!(rgba[i * 4 + 1], 0);
            assert_eq!(rgba[i * 4 + 2], 255, "pixel {i} was not bled");
        }
        assert_eq!(rgba[(1 * 3 + 1) * 4 + 3], 255);
        // All other alphas stay 0.
        for i in 0..9 {
            if i != 4 {
                assert_eq!(rgba[i * 4 + 3], 0);
            }
        }
    }

    #[test]
    fn alpha_bleed_with_no_opaque_pixels_is_a_no_op() {
        let original = vec![7u8, 8, 9, 0, 10, 11, 12, 0];
        let mut rgba = original.clone();
        bleed_rgb_into_transparent(&mut rgba, 2, 1);
        assert_eq!(rgba, original);
    }

    #[test]
    fn prepare_rgb_and_alpha_splits_and_bleeds_rgba() {
        // 2x1: opaque red, fully transparent black.
        let rgba = [255u8, 0, 0, 255, 0, 0, 0, 0];
        let prepared = prepare_rgb_and_alpha(&rgba, 2, 1);
        assert_eq!(prepared.rgb, vec![255, 0, 0, 255, 0, 0]);
        assert_eq!(prepared.alpha, Some(vec![255, 0]));
    }

    #[test]
    fn prepare_rgb_and_alpha_drops_alpha_when_all_opaque() {
        let rgba = [10u8, 20, 30, 255, 40, 50, 60, 255];
        let prepared = prepare_rgb_and_alpha(&rgba, 2, 1);
        assert_eq!(prepared.rgb, vec![10, 20, 30, 40, 50, 60]);
        assert!(prepared.alpha.is_none());
    }

    #[test]
    fn prepare_rgb_and_alpha_keeps_semi_transparent_alpha_plane() {
        let rgba = [10u8, 20, 30, 128, 40, 50, 60, 255];
        let prepared = prepare_rgb_and_alpha(&rgba, 2, 1);
        assert_eq!(prepared.rgb, vec![10, 20, 30, 40, 50, 60]);
        assert_eq!(prepared.alpha, Some(vec![128, 255]));
    }

    #[test]
    fn alpha_resize_scales_plane_and_compose_interleaves() {
        let alpha = [0u8, 64, 128, 255]; // 2x2
        let resized = resize_alpha(&alpha, 2, 2, 4, 4);
        assert_eq!(resized.len(), 16);
        // Corners should keep the extreme values closely.
        assert_eq!(resized[0], 0);
        assert_eq!(resized[15], 255);

        let rgb = vec![1u8, 2, 3].repeat(16);
        let rgba = compose_rgba(&rgb, &resized);
        assert_eq!(rgba.len(), 64);
        for i in 0..16 {
            assert_eq!(&rgba[i * 4..i * 4 + 3], &[1, 2, 3]);
            assert_eq!(rgba[i * 4 + 3], resized[i]);
        }
    }
}
