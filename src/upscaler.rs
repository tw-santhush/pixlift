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
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use image::codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder};
use image::imageops::FilterType;
use image::{DynamicImage, ExtendedColorType, GrayImage, ImageEncoder, RgbImage, RgbaImage};
use ort::environment::Environment;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;

use crate::gpu;
use crate::tiling::{plan_tiles, stitch_tile_rgb, Tile};

/// Native upscale factor of the Real-ESRGAN models used by PixLift.
pub const MODEL_SCALE: usize = 4;

/// Tile size used when Whole Frame inference fails and the engine falls back
/// to tiled inference.
const WHOLE_FRAME_FALLBACK_TILE: usize = 256;

/// Result of a cancellable upscale.
pub enum UpscaleOutcome {
    /// The upscaled image, kept as RGBA pixels in memory for the GUI preview
    /// and for saving to disk without re-reading a PNG.
    Completed(RgbaImage),
    /// The cancel flag was set before all tiles finished. No output was built.
    Cancelled,
}

/// Per-stage timings for one RGB frame, in milliseconds. Tiled frames
/// accumulate every tile's time into these fields.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameTimings {
    /// Packing RGB `u8` into the NCHW float32 input tensor.
    pub pack_ms: f64,
    /// Model inference (session run + reading the output tensor).
    pub infer_ms: f64,
    /// Clamping and converting the output tensor to interleaved RGB `u8`.
    pub unpack_ms: f64,
    /// CPU downscale of the 4x model output (still-image 2x path).
    pub resize_ms: f64,
}

impl FrameTimings {
    /// Add `other` into `self`.
    pub fn add(&mut self, other: &FrameTimings) {
        self.pack_ms += other.pack_ms;
        self.infer_ms += other.infer_ms;
        self.unpack_ms += other.unpack_ms;
        self.resize_ms += other.resize_ms;
    }
}

/// Realism controls for the RGB output. `blend_strength` mixes the AI
/// result back with the (resized) original image; `grain` adds subtle
/// deterministic monochrome film grain. Defaults keep the pure AI look.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(dead_code)]
pub struct RealismSettings {
    pub blend_strength: f32,
    pub grain: u32,
}

impl Default for RealismSettings {
    fn default() -> Self {
        Self {
            blend_strength: 1.0,
            grain: 0,
        }
    }
}

/// Blend `ai_rgb` toward the original image in place.
///
/// `strength` is clamped to `0.0..=1.0`. When `strength >= 0.999` the call
/// returns immediately (zero overhead). Otherwise each byte becomes
/// `(ai * strength + orig * (1.0 - strength)).round()` clamped to 0..=255.
pub fn blend_rgb(ai_rgb: &mut [u8], orig_rgb: &[u8], strength: f32) {
    let strength = strength.clamp(0.0, 1.0);
    if strength >= 0.999 {
        return;
    }
    let inv = 1.0 - strength;
    let n = ai_rgb.len().min(orig_rgb.len());
    for i in 0..n {
        let ai = ai_rgb[i] as f32;
        let orig = orig_rgb[i] as f32;
        ai_rgb[i] = (ai * strength + orig * inv).round().clamp(0.0, 255.0) as u8;
    }
}

/// Apply subtle deterministic monochrome film grain in place. `grain` is
/// clamped to `0..=12`; `0` is a no-op.
pub fn apply_grain_rgb(rgb: &mut [u8], width: usize, height: usize, grain: u32) {
    let grain = grain.min(12) as i32;
    if grain <= 0 || width == 0 || height == 0 {
        return;
    }
    let span = (grain * 2 + 1) as u32;
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 3;
            if idx + 2 >= rgb.len() {
                break;
            }
            let h = (x as u32)
                .wrapping_mul(374761393)
                .wrapping_add((y as u32).wrapping_mul(668265263));
            let noise = (h % span) as i32 - grain;
            for c in 0..3usize {
                let value = rgb[idx + c] as i32 + noise;
                rgb[idx + c] = value.clamp(0, 255) as u8;
            }
        }
    }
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
    /// Reusable NCHW float32 input buffer. Keeps tile/frame packing free of
    /// per-call heap allocations.
    nchw: Vec<f32>,
    /// Reusable unpacked RGB buffer for one tile.
    tile_rgb: Vec<u8>,
    /// Set when a Whole Frame inference failed, so later frames go straight
    /// to the tiled fallback instead of retrying a failing allocation.
    whole_frame_failed: bool,
    /// Optional face restoration (YuNet + GFPGAN v1.4). `None` means the
    /// general SR path is completely untouched.
    face: Option<crate::faces::FaceEnhancer>,
    /// Blend strength for the face pass (`0.0..=1.0`, default `0.60`).
    face_strength: f32,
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
        let (session, device_label) = load_session_on_device(model_path, device)?;
        Self::from_session(session, device_label)
    }

    /// Human-readable description of the active device.
    pub fn device_label(&self) -> &str {
        &self.device_label
    }

    /// Attach (or detach) the optional face restoration pass. The general SR
    /// path is unchanged when this is `None`.
    pub fn set_face_enhancer(&mut self, enhancer: Option<crate::faces::FaceEnhancer>) {
        self.face = enhancer;
    }

    /// Remove and return the attached face enhancer (used by workers to cache
    /// the loaded face pack across requests).
    pub fn take_face_enhancer(&mut self) -> Option<crate::faces::FaceEnhancer> {
        self.face.take()
    }

    /// True when a face restoration pass is attached to this engine.
    pub fn has_face_enhancer(&self) -> bool {
        self.face.is_some()
    }

    /// Set the face blend strength (`0.0..=1.0`).
    pub fn set_face_strength(&mut self, strength: f32) {
        self.face_strength = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            crate::faces::DEFAULT_FACE_STRENGTH
        };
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
            nchw: Vec::new(),
            tile_rgb: Vec::new(),
            whole_frame_failed: false,
            face: None,
            face_strength: crate::faces::DEFAULT_FACE_STRENGTH,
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
        blend_strength: f32,
        grain: u32,
    ) -> Result<DynamicImage> {
        let never_cancel = AtomicBool::new(false);
        self.upscale_dynamic(
            image,
            scale,
            tile_size,
            overlap,
            &never_cancel,
            progress,
            blend_strength,
            grain,
            None,
        )?
        .ok_or_else(|| anyhow!("Upscaling was cancelled"))
    }

    /// Upscale `image` to an explicit output size (target resolution preset).
    /// The model always runs at its native 4x scale; the result is resized to
    /// `(out_w, out_h)` with Lanczos3 when needed.
    pub fn upscale_to_size(
        &mut self,
        image: &DynamicImage,
        out_w: u32,
        out_h: u32,
        tile_size: usize,
        overlap: usize,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(usize, usize),
        blend_strength: f32,
        grain: u32,
    ) -> Result<UpscaleOutcome> {
        match self.upscale_dynamic(
            image,
            4,
            tile_size,
            overlap,
            cancel,
            progress,
            blend_strength,
            grain,
            Some((out_w as usize, out_h as usize)),
        )? {
            Some(image) => Ok(UpscaleOutcome::Completed(image.to_rgba8())),
            None => Ok(UpscaleOutcome::Cancelled),
        }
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
        blend_strength: f32,
        grain: u32,
    ) -> Result<UpscaleOutcome> {
        match self.upscale_dynamic(
            image,
            scale,
            tile_size,
            overlap,
            cancel,
            progress,
            blend_strength,
            grain,
            None,
        )? {
            Some(image) => Ok(UpscaleOutcome::Completed(image.to_rgba8())),
            None => Ok(UpscaleOutcome::Cancelled),
        }
    }

    /// Upscale a raw interleaved `rgb24` frame (the video fast path, no
    /// alpha channel) into `out` at the model's native 4x scale. `out` is
    /// resized to `width * 4` x `height * 4` RGB. For 2x video output the
    /// caller pipes the 4x frame to FFmpeg and lets FFmpeg's `scale` filter
    /// downsize it; Rust never runs Lanczos on video frames.
    ///
    /// `tile_size == 0` uses Whole Frame mode (one inference call per
    /// frame). `timings` collects per-stage milliseconds when given. Returns
    /// `Ok(false)` when the cancel flag is set before all tiles finish.
    #[allow(clippy::too_many_arguments)]
    pub fn upscale_rgb_model_scale_into(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        tile_size: usize,
        overlap: usize,
        cancel: &AtomicBool,
        out: &mut Vec<u8>,
        timings: Option<&mut FrameTimings>,
    ) -> Result<bool> {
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
            return Ok(false);
        }
        let mut local = FrameTimings::default();
        let completed = self.run_model_into(
            &rgb[..frame_bytes],
            width,
            height,
            tile_size,
            overlap,
            Some(cancel),
            &mut |_, _| {},
            out,
            &mut local,
        )?;
        if completed && !cancel.load(Ordering::Relaxed) {
            if self.face.is_some() {
                let strength = self.face_strength;
                let out_w = width * MODEL_SCALE;
                let out_h = height * MODEL_SCALE;
                if let Some(face) = self.face.as_mut() {
                    face.enhance_frame(
                        &rgb[..frame_bytes],
                        width,
                        height,
                        out.as_mut_slice(),
                        out_w,
                        out_h,
                        strength,
                    )
                    .with_context(|| "Face restoration failed")?;
                }
            }
        }
        if let Some(timings) = timings {
            timings.add(&local);
        }
        Ok(completed)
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
        blend_strength: f32,
        grain: u32,
        out_size: Option<(usize, usize)>,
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
        let mut timings = FrameTimings::default();
        let mut rgb4: Vec<u8> = Vec::new();
        let completed = self.run_model_into(
            &prepared.rgb,
            width,
            height,
            tile_size,
            overlap,
            Some(cancel),
            progress,
            &mut rgb4,
            &mut timings,
        )?;
        if !completed {
            return Ok(None);
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }

        let (out_w, out_h) = match out_size {
            Some((w, h)) => (w, h),
            None => (width * scale, height * scale),
        };
        let mut final_rgb = if width * MODEL_SCALE != out_w || height * MODEL_SCALE != out_h {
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

        // Optional face restoration runs after the SR upscale, before realism
        // blend and grain. Detection uses the pre-SR frame; landmarks scale to
        // the output dimensions. No face enhancer = SR path stays untouched.
        if self.face.is_some() {
            let strength = self.face_strength;
            if let Some(face) = self.face.as_mut() {
                face.enhance_frame(
                    &prepared.rgb,
                    width,
                    height,
                    &mut final_rgb,
                    out_w,
                    out_h,
                    strength,
                )
                .with_context(|| "Face restoration failed")?;
            }
        }

        // Realism: blend the AI result back toward the original image and add
        // subtle film grain. The original is resized to output size only when
        // blending is actually used (strength < 0.999).
        if blend_strength < 0.999 {
            let original = image.resize_exact(out_w as u32, out_h as u32, FilterType::Lanczos3);
            let original_rgb = original.to_rgb8();
            blend_rgb(&mut final_rgb, original_rgb.as_raw(), blend_strength);
        }
        if grain > 0 {
            apply_grain_rgb(&mut final_rgb, out_w, out_h, grain);
        }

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

    /// Run the model over the frame and write the 4x RGB result into `out`.
    ///
    /// `tile_size == 0` selects Whole Frame mode: one DirectML call for the
    /// full `[1, 3, H, W]` frame. If that call fails (for example a VRAM
    /// allocation failure), the engine falls back to 256 px tiles and
    /// remembers the fallback for later frames. Any other `tile_size` runs
    /// the padded tiled path where every DirectML call sees the same static
    /// `[1, 3, tile_size, tile_size]` tensor shape.
    ///
    /// Returns `Ok(false)` when cancelled.
    #[allow(clippy::too_many_arguments)]
    fn run_model_into(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        tile_size: usize,
        overlap: usize,
        cancel: Option<&AtomicBool>,
        progress: &mut dyn FnMut(usize, usize),
        out: &mut Vec<u8>,
        timings: &mut FrameTimings,
    ) -> Result<bool> {
        if tile_size == 0 {
            if !self.whole_frame_failed {
                match self.run_whole_frame(rgb, width, height, cancel, progress, out, timings) {
                    Ok(completed) => return Ok(completed),
                    Err(error) => {
                        // Remember the failure so video frames do not retry a
                        // failing large allocation on every frame.
                        self.whole_frame_failed = true;
                        eprintln!(
                            "warning: Whole Frame inference failed ({error:#}); falling back to {WHOLE_FRAME_FALLBACK_TILE} px tiles"
                        );
                    }
                }
            }
            return self.run_tiled_model(
                rgb,
                width,
                height,
                WHOLE_FRAME_FALLBACK_TILE,
                overlap,
                cancel,
                progress,
                out,
                timings,
            );
        }
        self.run_tiled_model(
            rgb,
            width,
            height,
            tile_size,
            overlap,
            cancel,
            progress,
            out,
            timings,
        )
    }

    /// Whole Frame mode: pack the full frame, run one inference on
    /// `[1, 3, height, width]`, and unpack straight into `out`.
    fn run_whole_frame(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        cancel: Option<&AtomicBool>,
        progress: &mut dyn FnMut(usize, usize),
        out: &mut Vec<u8>,
        timings: &mut FrameTimings,
    ) -> Result<bool> {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Ok(false);
        }
        let in_floats = width * height * 3;
        if self.nchw.len() < in_floats {
            self.nchw.resize(in_floats, 0.0);
        }
        let pack_started = Instant::now();
        pack_nchw_rgb_into(rgb, width, height, &mut self.nchw[..in_floats]);
        timings.pack_ms += millis_since(pack_started);

        let out_w = width * MODEL_SCALE;
        let out_h = height * MODEL_SCALE;
        out.resize(out_w * out_h * 3, 0);
        progress(0, 1);

        let mut unpack_ms = 0.0;
        let infer_ms = run_session_tensor(
            &mut self.session,
            &self.input_name,
            &self.output_name,
            &self.nchw[..in_floats],
            width,
            height,
            |data, src_w, src_h| {
                let unpack_started = Instant::now();
                unpack_nchw_region_into(data, src_w, src_h, out, out_w, out_h);
                unpack_ms = millis_since(unpack_started);
            },
        )?;
        timings.infer_ms += infer_ms;
        timings.unpack_ms += unpack_ms;
        progress(1, 1);
        Ok(true)
    }

    /// Tiled mode: every tile is packed with edge-replicated padding to an
    /// exact `tile_size x tile_size` input tensor so DirectML always sees the
    /// same static shape. Only the valid (unpadded) 4x region of each tile is
    /// unpacked and stitched.
    #[allow(clippy::too_many_arguments)]
    fn run_tiled_model(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        tile_size: usize,
        overlap: usize,
        cancel: Option<&AtomicBool>,
        progress: &mut dyn FnMut(usize, usize),
        out: &mut Vec<u8>,
        timings: &mut FrameTimings,
    ) -> Result<bool> {
        let tiles: Vec<Tile> = plan_tiles(width, height, tile_size, overlap);
        if tiles.is_empty() {
            return Err(anyhow!(
                "No tiles planned for {width}x{height} image (tile size {tile_size})"
            ));
        }
        let out_w = width * MODEL_SCALE;
        let out_h = height * MODEL_SCALE;
        out.resize(out_w * out_h * 3, 0);
        let in_floats = tile_size * tile_size * 3;
        if self.nchw.len() < in_floats {
            self.nchw.resize(in_floats, 0.0);
        }

        let total = tiles.len();
        progress(0, total);
        for (index, tile) in tiles.iter().enumerate() {
            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return Ok(false);
            }
            let pack_started = Instant::now();
            pack_nchw_tile_into(rgb, width, tile, tile_size, &mut self.nchw[..in_floats]);
            timings.pack_ms += millis_since(pack_started);

            let valid_w = tile.width.min(tile_size) * MODEL_SCALE;
            let valid_h = tile.height.min(tile_size) * MODEL_SCALE;
            let valid_bytes = valid_w * valid_h * 3;
            if self.tile_rgb.len() < valid_bytes {
                self.tile_rgb.resize(valid_bytes, 0);
            }
            let mut unpack_ms = 0.0;
            let infer_ms = run_session_tensor(
                &mut self.session,
                &self.input_name,
                &self.output_name,
                &self.nchw[..in_floats],
                tile_size,
                tile_size,
                |data, src_w, src_h| {
                    let unpack_started = Instant::now();
                    unpack_nchw_region_into(
                        data,
                        src_w,
                        src_h,
                        &mut self.tile_rgb[..valid_bytes],
                        valid_w,
                        valid_h,
                    );
                    unpack_ms = millis_since(unpack_started);
                },
            )?;
            timings.infer_ms += infer_ms;
            timings.unpack_ms += unpack_ms;

            stitch_tile_rgb(
                out,
                out_w,
                out_h,
                tile,
                &self.tile_rgb[..valid_bytes],
                valid_w,
                valid_h,
                MODEL_SCALE,
            )
            .map_err(|e| anyhow!("Tile stitching failed: {e}"))?;

            progress(index + 1, total);
        }
        Ok(true)
    }
}

fn millis_since(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

/// Run one `[1, 3, height, width]` tensor through the session using borrowed
/// input data (no copy), then hand the checked output tensor to `on_output`.
/// Returns the milliseconds spent in inference plus output extraction (which
/// includes the DirectML device-to-CPU copy).
fn run_session_tensor(
    session: &mut Session,
    input_name: &str,
    output_name: &str,
    nchw: &[f32],
    width: usize,
    height: usize,
    mut on_output: impl FnMut(&[f32], usize, usize),
) -> Result<f64> {
    let infer_started = Instant::now();
    let tensor = TensorRef::from_array_view(([1usize, 3, height, width], nchw))
        .map_err(|e| anyhow!("Failed to create input tensor: {e}"))?;

    let outputs = session
        .run(ort::inputs![input_name => tensor])
        .map_err(|e| anyhow!("ONNX Runtime inference failed: {e}"))?;

    let output = outputs
        .get(output_name)
        .ok_or_else(|| anyhow!("Model output '{output_name}' not found"))?;

    let (shape, data) = output
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("Failed to read model output tensor as float32: {e}"))?;
    let infer_ms = millis_since(infer_started);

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

    on_output(data, out_w, out_h);
    Ok(infer_ms)
}

/// Load an ONNX session on the requested device, reusing the same
/// session-option and DirectML device-selection logic as [`Engine::load`].
/// Returns the session and its human-readable device label.
pub(crate) fn load_session_on_device(
    model_path: &Path,
    device: Device,
) -> Result<(Session, String)> {
    match device {
        Device::Cpu => Ok((build_session(model_path, None)?, "CPU".to_string())),
        Device::DirectMl(device_id) => Ok((
            build_session(model_path, Some(device_id))?,
            format!("DirectML (device {device_id})"),
        )),
        Device::Auto => {
            let gpus = match gpu::enumerate_gpus() {
                Ok(gpus) => gpus,
                Err(e) => {
                    eprintln!("warning: could not list GPUs ({e:#}); using CPU");
                    return Ok((build_session(model_path, None)?, "CPU".to_string()));
                }
            };
            let Some(recommended) = gpu::recommended_gpu(&gpus) else {
                eprintln!("warning: no DXGI adapter found; using CPU");
                return Ok((build_session(model_path, None)?, "CPU".to_string()));
            };
            match build_session(model_path, Some(recommended.device_id)) {
                Ok(session) => Ok((
                    session,
                    format!(
                        "DirectML (device {}: {})",
                        recommended.device_id, recommended.name
                    ),
                )),
                Err(e) => {
                    eprintln!(
                        "warning: DirectML on GPU {} ({}) failed: {e:#}; falling back to CPU",
                        recommended.device_id, recommended.name
                    );
                    Ok((build_session(model_path, None)?, "CPU".to_string()))
                }
            }
        }
    }
}

pub(crate) fn build_session(model_path: &Path, directml_device_id: Option<i32>) -> Result<Session> {
    let env = shared_environment()?;
    // Maximum graph optimization for DirectML, sequential execution mode
    // (DirectML does not support concurrent Run() on one session), and no
    // memory pattern cache (input shapes can change between images).
    let builder = Session::builder(&env)
        .map_err(|e| anyhow!("Failed to create ONNX Runtime session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| anyhow!("Failed to set graph optimization level: {e}"))?
        .with_memory_pattern(false)
        .map_err(|e| anyhow!("Failed to disable memory pattern optimization: {e}"))?
        .with_parallel_execution(false)
        .map_err(|e| anyhow!("Failed to set sequential execution mode: {e}"))?;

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
pub(crate) fn resize_rgb(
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

/// Precomputed `u8 -> f32` table in `0.0..=1.0` (`i as f32 / 255.0`), so the
/// pack loops never divide per channel.
fn unit_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0f32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = i as f32 / 255.0;
        }
        table
    })
}

/// Pack interleaved RGB `u8` into NCHW float32 in `0.0..=1.0`.
#[cfg(test)]
pub fn pack_nchw_rgb(rgb: &[u8], width: usize, height: usize) -> Vec<f32> {
    let pixels = width * height;
    let mut out = vec![0.0f32; pixels * 3];
    pack_nchw_rgb_into(rgb, width, height, &mut out);
    out
}

/// Pack interleaved RGB `u8` into a preallocated NCHW float32 buffer
/// (`width * height * 3` floats). Row- and plane-oriented so the compiler can
/// vectorize the loop, with a LUT instead of a per-channel division.
pub fn pack_nchw_rgb_into(rgb: &[u8], width: usize, height: usize, out: &mut [f32]) {
    let lut = unit_lut();
    let pixels = width * height;
    let (r_plane, rest) = out.split_at_mut(pixels);
    let (g_plane, b_plane) = rest.split_at_mut(pixels);
    for y in 0..height {
        let src_row = &rgb[y * width * 3..(y + 1) * width * 3];
        let row_off = y * width;
        let r_row = &mut r_plane[row_off..row_off + width];
        let g_row = &mut g_plane[row_off..row_off + width];
        let b_row = &mut b_plane[row_off..row_off + width];
        for (x, px) in src_row.chunks_exact(3).enumerate() {
            r_row[x] = lut[px[0] as usize];
            g_row[x] = lut[px[1] as usize];
            b_row[x] = lut[px[2] as usize];
        }
    }
}

/// Pack one source tile into a padded `tile_size x tile_size` NCHW buffer.
/// Pixels beyond `tile.width` / `tile.height` replicate the last valid row
/// and column, so every tile has the exact same static tensor shape.
fn pack_nchw_tile_into(
    rgb: &[u8],
    img_w: usize,
    tile: &Tile,
    tile_size: usize,
    out: &mut [f32],
) {
    let lut = unit_lut();
    let pixels = tile_size * tile_size;
    let (r_plane, rest) = out.split_at_mut(pixels);
    let (g_plane, b_plane) = rest.split_at_mut(pixels);
    let tw = tile.width.min(tile_size).max(1);
    let th = tile.height.min(tile_size).max(1);
    for ty in 0..tile_size {
        let sy = ty.min(th - 1);
        let src_start = ((tile.y + sy) * img_w + tile.x) * 3;
        let src_row = &rgb[src_start..src_start + tw * 3];
        let dst_off = ty * tile_size;
        for (tx, px) in src_row.chunks_exact(3).enumerate() {
            let idx = dst_off + tx;
            r_plane[idx] = lut[px[0] as usize];
            g_plane[idx] = lut[px[1] as usize];
            b_plane[idx] = lut[px[2] as usize];
        }
        if tw < tile_size {
            let last = dst_off + tw - 1;
            let (rv, gv, bv) = (r_plane[last], g_plane[last], b_plane[last]);
            for tx in tw..tile_size {
                let idx = dst_off + tx;
                r_plane[idx] = rv;
                g_plane[idx] = gv;
                b_plane[idx] = bv;
            }
        }
    }
}

/// Unpack NCHW float32 to interleaved RGB `u8`, clamping to `0.0..=1.0`.
/// Non-finite values (NaN, infinities) become `0` / clamped bounds safely.
#[cfg(test)]
pub fn unpack_nchw_rgb_clamped(data: &[f32], width: usize, height: usize) -> Vec<u8> {
    let pixels = width * height;
    let mut out = vec![0u8; pixels * 3];
    unpack_nchw_region_into(data, width, height, &mut out, width, height);
    out
}

/// Unpack the top-left `dst_w x dst_h` region of an NCHW float32 image whose
/// planes are `src_w x src_h` floats into packed interleaved RGB `u8`.
/// Clamping is branchless: `clamp` + `round`, and Rust's saturating float to
/// `u8` cast maps negative values and NaN to `0` and values over 255 to 255.
fn unpack_nchw_region_into(
    data: &[f32],
    src_w: usize,
    src_h: usize,
    out: &mut [u8],
    dst_w: usize,
    dst_h: usize,
) {
    let src_plane = src_w * src_h;
    let (r_plane, rest) = data.split_at(src_plane);
    let (g_plane, b_plane) = rest.split_at(src_plane);

    let total_pixels = dst_w.saturating_mul(dst_h);
    let threads = if total_pixels < 128 * 128 {
        1usize
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(dst_h.max(1))
    };

    if threads <= 1 {
        for y in 0..dst_h {
            let src_off = y * src_w;
            let r_row = &r_plane[src_off..src_off + dst_w];
            let g_row = &g_plane[src_off..src_off + dst_w];
            let b_row = &b_plane[src_off..src_off + dst_w];
            let dst_off = y * dst_w * 3;
            let out_row = &mut out[dst_off..dst_off + dst_w * 3];
            for x in 0..dst_w {
                let px = &mut out_row[x * 3..x * 3 + 3];
                px[0] = unit_to_u8(r_row[x]);
                px[1] = unit_to_u8(g_row[x]);
                px[2] = unit_to_u8(b_row[x]);
            }
        }
        return;
    }

    let rows_per_thread = (dst_h + threads - 1) / threads;
    std::thread::scope(|scope| {
        for t in 0..threads {
            let start_row = t * rows_per_thread;
            if start_row >= dst_h {
                break;
            }
            let end_row = ((t + 1) * rows_per_thread).min(dst_h);
            let r_plane = r_plane;
            let g_plane = g_plane;
            let b_plane = b_plane;
            let out_ptr = out.as_mut_ptr() as usize;
            scope.spawn(move || {
                for y in start_row..end_row {
                    let src_off = y * src_w;
                    let r_row = &r_plane[src_off..src_off + dst_w];
                    let g_row = &g_plane[src_off..src_off + dst_w];
                    let b_row = &b_plane[src_off..src_off + dst_w];
                    let dst_off = y * dst_w * 3;
                    // Safety: each thread owns a disjoint row range.
                    let out_slice = unsafe {
                        std::slice::from_raw_parts_mut((out_ptr as *mut u8).add(dst_off), dst_w * 3)
                    };
                    for x in 0..dst_w {
                        let px = &mut out_slice[x * 3..x * 3 + 3];
                        px[0] = unit_to_u8(r_row[x]);
                        px[1] = unit_to_u8(g_row[x]);
                        px[2] = unit_to_u8(b_row[x]);
                    }
                }
            });
        }
    });
}

#[inline(always)]
fn unit_to_u8(value: f32) -> u8 {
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
    fn blend_rgb_strength_zero_returns_exact_original() {
        let mut ai = vec![10u8, 20, 30, 40, 50, 60];
        let orig = vec![100u8, 110, 120, 130, 140, 150];
        blend_rgb(&mut ai, &orig, 0.0);
        assert_eq!(ai, orig);
    }

    #[test]
    fn blend_rgb_strength_one_returns_exact_ai() {
        let original_ai = vec![10u8, 20, 30, 40, 50, 60];
        let mut ai = original_ai.clone();
        let orig = vec![100u8, 110, 120, 130, 140, 150];
        blend_rgb(&mut ai, &orig, 1.0);
        assert_eq!(ai, original_ai);
    }

    #[test]
    fn blend_rgb_strength_half_is_midpoint() {
        let mut ai = vec![0u8, 255, 100];
        let orig = vec![255u8, 0, 200];
        blend_rgb(&mut ai, &orig, 0.5);
        assert_eq!(ai, vec![128u8, 128, 150]);
    }

    #[test]
    fn blend_rgb_clamps_out_of_range_strength() {
        let mut ai = vec![10u8, 20, 30];
        let orig = vec![200u8, 210, 220];
        blend_rgb(&mut ai, &orig, -0.5);
        // clamped to 0.0 -> exact original
        assert_eq!(ai, orig);

        let mut ai = vec![10u8, 20, 30];
        blend_rgb(&mut ai, &orig, 2.0);
        // clamped to 1.0 -> exact ai
        assert_eq!(ai, vec![10u8, 20, 30]);
    }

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

    #[test]
    fn padded_tile_pack_replicates_last_row_and_column() {
        // 2x1 source: pixels (10,20,30) and (40,50,60), packed into 4x4.
        let rgb = [10u8, 20, 30, 40, 50, 60];
        let tiles = plan_tiles(2, 1, 4, 0);
        assert_eq!(tiles.len(), 1);
        let lut = unit_lut();
        let mut nchw = vec![0f32; 4 * 4 * 3];
        pack_nchw_tile_into(&rgb, 2, &tiles[0], 4, &mut nchw);
        for y in 0..4 {
            assert_eq!(nchw[y * 4], lut[10]);
            assert_eq!(nchw[y * 4 + 1], lut[40]);
            assert_eq!(nchw[y * 4 + 2], lut[40]);
            assert_eq!(nchw[y * 4 + 3], lut[40]);
            assert_eq!(nchw[16 + y * 4], lut[20]);
            assert_eq!(nchw[16 + y * 4 + 3], lut[50]);
            assert_eq!(nchw[32 + y * 4], lut[30]);
            assert_eq!(nchw[32 + y * 4 + 3], lut[60]);
        }
    }

    #[test]
    fn unpack_region_crops_the_valid_area_of_a_padded_tensor() {
        // 8x8 padded tensor: R plane is x/8, G is 1, B is 0.
        let mut data = vec![0f32; 3 * 8 * 8];
        for y in 0..8 {
            for x in 0..8 {
                data[y * 8 + x] = x as f32 / 8.0;
                data[64 + y * 8 + x] = 1.0;
            }
        }
        let mut out = vec![0u8; 2 * 1 * 3];
        unpack_nchw_region_into(&data, 8, 8, &mut out, 2, 1);
        assert_eq!(out, vec![0, 255, 0, (1.0f32 / 8.0 * 255.0).round() as u8, 255, 0]);
    }

    #[test]
    fn unpack_parallel_matches_naive_reference() {
        // Odd dimensions large enough to trigger the threaded path.
        let (w, h) = (131usize, 129usize);
        let pixels = w * h;
        let mut data = vec![0f32; pixels * 3];
        for i in 0..pixels {
            // Mix in-range, out-of-range, NaN and Inf values.
            let v = match i % 5 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => -1.0,
                3 => 2.0,
                _ => (i as f32 * 0.0000137).sin().abs(),
            };
            data[i] = v;
            data[pixels + i] = (i as f32 * 0.0000173).cos().abs();
            data[2 * pixels + i] = (i as f32 * 0.0000191).sin().abs();
        }

        let got = unpack_nchw_rgb_clamped(&data, w, h);

        // Naive single-threaded reference.
        let mut expected = vec![0u8; pixels * 3];
        let src_plane = pixels;
        let r_plane = &data[0..src_plane];
        let g_plane = &data[src_plane..2 * src_plane];
        let b_plane = &data[2 * src_plane..3 * src_plane];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                expected[idx * 3] = (r_plane[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                expected[idx * 3 + 1] = (g_plane[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                expected[idx * 3 + 2] = (b_plane[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        assert_eq!(got, expected);
    }
}

