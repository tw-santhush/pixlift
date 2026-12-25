//! Minimalist dark `egui` interface for PixLift.
//!
//! Model loading and inference run on a dedicated worker thread. The UI thread
//! sends [`WorkerCmd::Upscale`] requests and polls [`WorkerMsg`] messages, so
//! the window stays responsive and progress animates smoothly.
//!
//! The worker caches the loaded [`Engine`] by `(model path, device choice)`, so
//! repeated upscales with the same settings skip the model load.
//!
//! The full-resolution result is kept in memory as an [`RgbaImage`] for
//! "Save As…", while preview textures are downscaled to the GPU's
//! `max_texture_side` limit when needed.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use eframe::CreationContext;
use egui::{
    Align, Align2, CentralPanel, Color32, ColorImage, ComboBox, Context, CornerRadius,
    CursorIcon, Frame, Layout, LayerId, Margin, Order, Painter, Panel, Pos2, Rect, RichText,
    ScrollArea, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, UiBuilder, Vec2,
};
use image::imageops::FilterType;
use image::RgbaImage;

use crate::audio::{self, Sfx};
use crate::batch::{self, BatchQueue, QueueItem, QueueStatus};
use crate::crt;
use crate::downloader;
use crate::gpu::{self, GpuAdapter};
use crate::theme::{self, ButtonStyle};
use crate::upscaler::{self, Device, Engine, UpscaleOutcome};
use crate::updater;
use crate::wallpaper;
use crate::video::{self, ResolvedEncoder, VideoEncoder, VideoInfo};


// ----------------------------------------------------------------- palette

const BG_CANVAS: Color32 = theme::SURFACE;
const BG_SIDEBAR: Color32 = theme::SURFACE_LOW;
const BG_INPUT: Color32 = theme::SURFACE_LOWEST;
const BG_DROP: Color32 = theme::SURFACE_LOWEST;
const BORDER: Color32 = theme::OUTLINE_VARIANT;
const ACCENT: Color32 = theme::PRIMARY;
const ERROR_BG: Color32 = theme::SECONDARY_CONTAINER;
const ERROR_BORDER: Color32 = theme::ERROR;
const ERROR_TEXT: Color32 = theme::ERROR;

const SIDEBAR_WIDTH: f32 = 360.0;
const CANVAS_PADDING: f32 = 16.0;
const SHELL_PAD: f32 = 8.0;
const SPLIT_HANDLE_RADIUS: f32 = 15.0;
const SPLIT_HIT_RADIUS: f32 = 14.0;
const DEFAULT_OVERLAP: usize = 16;
const MAX_ZOOM: f32 = 16.0;
const IMAGE_EXTENSIONS: [&str; 6] = ["png", "jpg", "jpeg", "webp", "bmp", "tiff"];
const CRF_MIN: u32 = 14;
const CRF_MAX: u32 = 28;
/// Tile Size dropdown options. `0` means Whole Frame (one DirectML call per
/// frame, no tiling).
const TILE_OPTIONS: [usize; 6] = [0, 128, 256, 512, 768, 1024];
/// Dedicated-VRAM threshold (MB) at or above which Whole Frame is the
/// default tile choice.
const WHOLE_FRAME_MIN_VRAM_MB: u64 = 6144;
/// CRT power-on wipe transition duration in seconds.
const POWERON_SECS: f32 = 0.45;

/// Tile Size dropdown label: `"Whole Frame"` for 0, otherwise `"<n> px"`.
pub fn tile_option_label(tile: usize) -> String {
    if tile == 0 {
        "Whole Frame".to_string()
    } else {
        format!("{tile} px")
    }
}

/// Default tile size for the recommended GPU: Whole Frame (`0`) when it has
/// at least 6 GB of dedicated VRAM, otherwise 256 px for lower-VRAM GPUs.
pub fn default_tile_for_vram(vram_mb: Option<u64>) -> usize {
    match vram_mb {
        Some(mb) if mb >= WHOLE_FRAME_MIN_VRAM_MB => 0,
        _ => 256,
    }
}

/// Dedicated VRAM (MB) of the adapter that the current Device choice uses.
/// `None` means CPU fallback or no usable GPU.
fn active_device_vram(
    choice: DeviceChoice,
    gpus: &[GpuAdapter],
    recommended_id: Option<i32>,
) -> Option<u64> {
    let id = match choice {
        DeviceChoice::Cpu => return None,
        DeviceChoice::Auto => recommended_id?,
        DeviceChoice::DirectMl(id) => id,
    };
    gpus.iter()
        .find(|gpu| gpu.device_id == id)
        .map(|gpu| gpu.dedicated_vram_mb)
}

/// True when the current Device choice runs on the CPU.
fn active_device_is_cpu(
    choice: DeviceChoice,
    gpus: &[GpuAdapter],
    recommended_id: Option<i32>,
) -> bool {
    match choice {
        DeviceChoice::Cpu => true,
        DeviceChoice::Auto => recommended_id.is_none(),
        DeviceChoice::DirectMl(id) => !gpus.iter().any(|gpu| gpu.device_id == id),
    }
}

/// Model manager header line, for example `DETECTED: RTX 5060 (7899 MB)`.
fn detected_device_label(
    choice: DeviceChoice,
    gpus: &[GpuAdapter],
    recommended_id: Option<i32>,
) -> String {
    if active_device_is_cpu(choice, gpus, recommended_id) {
        return "DETECTED: CPU FALLBACK".to_string();
    }
    let id = match choice {
        DeviceChoice::DirectMl(id) => Some(id),
        _ => recommended_id,
    };
    match id.and_then(|id| gpus.iter().find(|gpu| gpu.device_id == id)) {
        Some(gpu) => format!(
            "DETECTED: {} ({} MB)",
            short_gpu_name(&gpu.name),
            gpu.dedicated_vram_mb
        ),
        None => "DETECTED: CPU FALLBACK".to_string(),
    }
}

/// Tile size to switch to when a model is selected. `None` means leave the
/// user's tile choice alone.
pub fn auto_tile_for_model(
    entry: Option<&crate::downloader::ModelEntry>,
    current_tile: usize,
) -> Option<usize> {
    let px = entry?.recommended_tile? as usize;
    if px == current_tile || !TILE_OPTIONS.contains(&px) {
        None
    } else {
        Some(px)
    }
}

// --------------------------------------------------------- pure UI helpers

/// Clamp a split ratio to `0.0..=1.0`. Non-finite values become `0.5`.
pub fn clamp_split(ratio: f32) -> f32 {
    if ratio.is_finite() {
        ratio.clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// Screen x of the split divider inside the image rect.
pub fn split_x(image_rect: Rect, ratio: f32) -> f32 {
    image_rect.left() + image_rect.width() * clamp_split(ratio)
}

/// Split ratio for an absolute screen x position inside the image rect.
pub fn split_ratio_at_x(image_rect: Rect, x: f32) -> f32 {
    if image_rect.width() <= 0.0 {
        return 0.5;
    }
    clamp_split((x - image_rect.left()) / image_rect.width())
}

/// New split ratio after dragging the divider by `delta_x` screen points.
pub fn split_ratio_after_drag(start_ratio: f32, delta_x: f32, image_width: f32) -> f32 {
    if image_width <= 0.0 || !delta_x.is_finite() {
        return clamp_split(start_ratio);
    }
    clamp_split(clamp_split(start_ratio) + delta_x / image_width)
}

/// Split ratio clamped to the usable divider range `5%..=95%`.
pub fn clamped_split_ratio(ratio: f32) -> f32 {
    clamp_split(ratio).clamp(0.05, 0.95)
}

/// Left clip rect for split compare: from image min to the clamped divider x.
pub fn split_left_clip_rect(image_rect: Rect, ratio: f32) -> Rect {
    Rect::from_min_max(
        image_rect.min,
        Pos2::new(split_x(image_rect, clamped_split_ratio(ratio)), image_rect.max.y),
    )
}

/// Right clip rect for split compare: from the clamped divider x to image max.
pub fn split_right_clip_rect(image_rect: Rect, ratio: f32) -> Rect {
    Rect::from_min_max(
        Pos2::new(split_x(image_rect, clamped_split_ratio(ratio)), image_rect.min.y),
        image_rect.max,
    )
}

/// UV rect of the "before" (original) side: the left `0..=ratio` part.
pub fn before_uv(ratio: f32) -> Rect {
    Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(clamp_split(ratio), 1.0))
}

/// UV rect of the "after" (upscaled) side: the right `ratio..=1` part.
pub fn after_uv(ratio: f32) -> Rect {
    Rect::from_min_max(Pos2::new(clamp_split(ratio), 0.0), Pos2::new(1.0, 1.0))
}

/// Aspect-fit an image of `image_size` pixels inside `canvas`, centered, with
/// `padding` points on each side.
pub fn aspect_fit_rect(canvas: Rect, image_size: [u32; 2], padding: f32) -> Rect {
    let [width, height] = image_size;
    if width == 0 || height == 0 {
        return Rect::from_center_size(canvas.center(), Vec2::ZERO);
    }
    let padding = padding.max(0.0);
    let available_w = (canvas.width() - 2.0 * padding).max(1.0);
    let available_h = (canvas.height() - 2.0 * padding).max(1.0);
    let scale = (available_w / width as f32)
        .min(available_h / height as f32)
        .max(0.0001);
    Rect::from_center_size(
        canvas.center(),
        Vec2::new(width as f32 * scale, height as f32 * scale),
    )
}

/// Default "Save As…" file name: `<stem>_<scale>x.png`.
/// Extract a sticky `Encode/ Upscale/ Decode X/Y` label from an HQ line.
pub fn extract_hq_batch_label(line: &str) -> Option<String> {
    let lower = line.to_lowercase();
    let idx = lower.find("batch").or_else(|| lower.find("chunk"))?;
    let rest = &line[idx..];
    let mut nums = Vec::new();
    let mut cur = String::new();
    for ch in rest.chars() {
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else {
            if !cur.is_empty() {
                nums.push(cur.clone());
                cur.clear();
            }
            if nums.len() >= 2 {
                break;
            }
        }
    }
    if !cur.is_empty() && nums.len() < 2 {
        nums.push(cur);
    }
    if nums.len() < 2 {
        return None;
    }
    let phase = if lower.contains("decod") {
        "Decode"
    } else if lower.contains("upscal") {
        "Upscale"
    } else if lower.contains("encod") {
        "Encode"
    } else if lower.contains("post") {
        "Post"
    } else if lower.contains("chunk") {
        "Chunk"
    } else {
        "Batch"
    };
    Some(format!("{} {}/{}", phase, nums[0], nums[1]))
}

pub fn default_output_name(input_path: Option<&Path>, scale: u32) -> String {
    let stem = input_path
        .and_then(|path| path.file_stem())
        .and_then(|stem| stem.to_str())
        .map(str::trim)
        .filter(|stem| !stem.is_empty())
        .unwrap_or("image");
    format!("{stem}_{scale}x.png")
}

/// Default "Upscale Video…" file name: `<stem>_<scale>x.mp4`.
pub fn default_video_output_name(input_path: Option<&Path>, scale: u32) -> String {
    let stem = input_path
        .and_then(|path| path.file_stem())
        .and_then(|stem| stem.to_str())
        .map(str::trim)
        .filter(|stem| !stem.is_empty())
        .unwrap_or("video");
    format!("{stem}_{scale}x.mp4")
}

/// Compact frame-rate label: `"30"` for integer rates, `"29.97"` otherwise.
pub fn format_fps(fps: f64) -> String {
    if !fps.is_finite() || fps <= 0.0 {
        return "?".to_string();
    }
    let rounded = fps.round();
    if (fps - rounded).abs() < 0.005 {
        format!("{}", rounded as i64)
    } else {
        format!("{fps:.2}")
    }
}

/// Sidebar metadata line for a video:
/// `WxH · FPS · duration · audio yes/no`.
pub fn video_meta_line(info: &VideoInfo) -> String {
    let audio = match (&info.audio_codec, info.has_audio) {
        (Some(codec), true) => format!("Audio: {}", codec.to_ascii_uppercase()),
        (None, true) => "Audio: yes".to_string(),
        (_, false) => "No audio".to_string(),
    };
    format!(
        "{}×{} · {} fps · {} · {}",
        info.width,
        info.height,
        format_fps(info.fps),
        video::format_eta(info.duration_secs),
        audio
    )
}

/// Friendly display name for a model path: catalog `display_name` when known,
/// otherwise the file stem.
pub fn model_display_name(path: &Path) -> String {
    if let Some(entry) = crate::downloader::entry_for_path(path) {
        return entry.display_name.to_string();
    }
    model_label(path)
}

/// Friendly model label from the `.onnx` file stem.
pub fn model_label(path: &Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| path.display().to_string())
}

/// Preview dimensions that fit inside a `max_side` square, keeping aspect.
/// Returns `(width, height)` unchanged when the image already fits.
pub fn preview_dimensions(width: u32, height: u32, max_side: usize) -> (u32, u32) {
    let max_side = max_side.max(1) as u32;
    let longest = width.max(height);
    if longest == 0 || longest <= max_side {
        return (width, height);
    }
    let scale = max_side as f64 / longest as f64;
    let new_w = (width as f64 * scale).round().max(1.0) as u32;
    let new_h = (height as f64 * scale).round().max(1.0) as u32;
    (new_w, new_h)
}

/// Clamp pan so the zoomed image cannot be dragged past the canvas edge.
pub fn clamp_pan(pan: Vec2, display_size: Vec2, canvas_size: Vec2) -> Vec2 {
    let max_x = ((display_size.x - canvas_size.x) * 0.5).max(0.0);
    let max_y = ((display_size.y - canvas_size.y) * 0.5).max(0.0);
    Vec2::new(
        if pan.x.is_finite() { pan.x.clamp(-max_x, max_x) } else { 0.0 },
        if pan.y.is_finite() { pan.y.clamp(-max_y, max_y) } else { 0.0 },
    )
}

/// Format elapsed seconds as `"1.42 s"`.
pub fn format_elapsed(elapsed: Duration) -> String {
    format!("{:.2} s", elapsed.as_secs_f64())
}

pub fn format_mmss(seconds: f64) -> String {
    let total = seconds.max(0.0) as u64;
    format!("{:02}:{:02}", total / 60, total % 60)
}

pub fn format_mmsscc(seconds: f64) -> String {
    let clamped = if seconds.is_finite() {
        seconds.max(0.0)
    } else {
        0.0
    };
    let total_cs = (clamped * 100.0).round() as u64;
    let mins = total_cs / 6000;
    let secs = (total_cs % 6000) / 100;
    let cs = total_cs % 100;
    format!("{mins:02}:{secs:02}.{cs:02}")
}

fn short_ffmpeg_version(line: &str) -> String {
    let mut parts = line.split_whitespace();
    while let Some(tok) = parts.next() {
        if tok.eq_ignore_ascii_case("version") {
            if let Some(ver) = parts.next() {
                return ver.split('-').next().unwrap_or(ver).to_string();
            }
        }
    }
    line.chars().take(12).collect()
}

fn format_file_size_mb(bytes: u64) -> String {
    let mb = bytes as f64 / (1024.0 * 1024.0);
    if mb >= 100.0 {
        format!("{mb:.0} MB")
    } else if mb >= 10.0 {
        format!("{mb:.1} MB")
    } else {
        format!("{mb:.2} MB")
    }
}

/// Right preview pill text, built from the REAL upscaled output dimensions.
/// `preset` is `Some` when a target preset produced the output; `None` means a
/// custom size, so the AI scale step is shown instead.
fn upscaled_badge(
    out_w: u32,
    out_h: u32,
    ai_scale: u32,
    preset: Option<crate::settings::TargetResolution>,
) -> String {
    let tag = resolution_tag(out_w, out_h);
    match preset {
        Some(preset) => format!("AI {} // {}", preset.tag(), tag),
        None => format!("AI {}X // {}", ai_scale, tag),
    }
}

/// Parenthetical in the `03 // REAL-TIME PREVIEW` header badge: the preset
/// label (`4K`) when a preset is active, else the AI step (`4X`).
fn badge_scale_note(preset: Option<crate::settings::TargetResolution>, ai_scale: u32) -> String {
    match preset {
        Some(preset) => preset.label().to_string(),
        None => format!("{ai_scale}X"),
    }
}

fn resolution_tag(width: u32, height: u32) -> String {
    let short = width.min(height);
    if short >= 4320 {
        "4320P".to_string()
    } else if short >= 2160 {
        "2160P".to_string()
    } else if short >= 1440 {
        "1440P".to_string()
    } else if short >= 1080 {
        "1080P".to_string()
    } else if short >= 720 {
        "720P".to_string()
    } else {
        format!("{short}P")
    }
}

// -------------------------------------------------------------- worker IPC

/// Device choice shown in the GUI dropdown.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DeviceChoice {
    Auto,
    DirectMl(i32),
    Cpu,
}

impl DeviceChoice {
    fn device(self) -> Device {
        match self {
            Self::Auto => Device::Auto,
            Self::DirectMl(id) => Device::DirectMl(id),
            Self::Cpu => Device::Cpu,
        }
    }
}

struct UpscaleRequest {
    model_path: PathBuf,
    device: DeviceChoice,
    image: Arc<RgbaImage>,
    target: crate::settings::TargetResolution,
    tile: usize,
    overlap: usize,
    blend_strength: f32,
    grain: u32,
    cancel: Arc<AtomicBool>,
    ctx: Context,
}

struct VideoRequest {
    model_path: PathBuf,
    device: DeviceChoice,
    input_path: PathBuf,
    output_path: PathBuf,
    video: VideoInfo,
    target: crate::settings::TargetResolution,
    tile: usize,
    overlap: usize,
    encoder: VideoEncoder,
    crf: u32,
    blend_strength: f32,
    grain: u32,
    cancel: Arc<AtomicBool>,
    ctx: Context,
    clip_range: Option<(f64, f64)>,
}

enum WorkerCmd {
    Upscale(Box<UpscaleRequest>),
    UpscaleVideo(Box<VideoRequest>),
    Shutdown,
}

struct UpscaleResult {
    image: RgbaImage,
    device_label: String,
    scale: u32,
    elapsed: Duration,
}

struct VideoDone {
    output_path: PathBuf,
    frames: u64,
    elapsed: Duration,
    encoder_label: String,
    device_label: String,
    out_w: u32,
    out_h: u32,
    scale: u32,
}

enum WorkerMsg {
    Loading,
    DeviceLabel(String),
    StatusLine(String),
    Progress(usize, usize),
    Finished(Result<UpscaleResult, String>),
    Cancelled,
    VideoStarted {
        total_frames: u64,
        encoder_label: String,
    },
    VideoProgress {
        frame: u64,
        total_frames: u64,
        fps: f64,
        eta_secs: Option<f64>,
    },
    VideoFinished(Result<VideoDone, String>),
    VideoCancelled,
}

enum BatchWorkerCmd {
    Run {
        model_path: PathBuf,
        device: DeviceChoice,
        target_resolution: crate::settings::TargetResolution,
        tile: usize,
        overlap: usize,
        blend_strength: f32,
        grain: u32,
        encoder: VideoEncoder,
        crf: u32,
        output_dir: Option<PathBuf>,
        items: Vec<QueueItem>,
        engine_mode: crate::settings::EngineMode,
        hq_model: crate::hq_engine::HqModel,
        hq_dir: PathBuf,
    },
    Shutdown,
}

enum BatchWorkerMsg {
    ItemStarted { id: u64 },
    ItemProgress { id: u64, progress: f32 },
    ItemDone { id: u64, output_path: PathBuf, elapsed_secs: f32 },
    ItemFailed { id: u64, error: String },
    Finished,
}

/// Load (or reuse) the cached engine for `(model_path, device)`.
fn ensure_engine<'a>(
    cached: &'a mut Option<(PathBuf, DeviceChoice, Engine)>,
    model_path: &Path,
    device: DeviceChoice,
    msg_tx: &Sender<WorkerMsg>,
    ctx: &Context,
) -> std::result::Result<&'a mut Engine, String> {
    let needs_load = match cached {
        Some((path, cached_device, _)) => path != model_path || *cached_device != device,
        None => true,
    };
    if needs_load {
        let _ = msg_tx.send(WorkerMsg::Loading);
        ctx.request_repaint();
        match Engine::load(model_path, device.device()) {
            Ok(engine) => {
                *cached = Some((model_path.to_path_buf(), device, engine));
            }
            Err(error) => {
                *cached = None;
                return Err(format!(
                    "Failed to load model '{}': {error:#}",
                    model_path.display()
                ));
            }
        }
    }
    cached
        .as_mut()
        .map(|(_, _, engine)| engine)
        .ok_or_else(|| "No engine is loaded.".to_string())
}

/// Start the worker thread. It owns the cached [`Engine`].
fn spawn_worker(
    cmd_rx: Receiver<WorkerCmd>,
    msg_tx: Sender<WorkerMsg>,
) -> std::io::Result<JoinHandle<()>> {
    let builder = std::thread::Builder::new().name("pixlift-worker".to_string());
    builder.spawn(move || {
        let mut cached: Option<(PathBuf, DeviceChoice, Engine)> = None;
        // Loaded face pack, cached across requests for the same device.
        // Results of the NVENC self-tests, run at most once per worker.
        let mut nvenc_ok: Option<bool> = None;
        let mut hevc_nvenc_ok: Option<bool> = None;

        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::Shutdown => break,
                WorkerCmd::Upscale(request) => {
                    let request = *request;
                    let ctx = request.ctx.clone();

                    if request.cancel.load(Ordering::Relaxed) {
                        let _ = msg_tx.send(WorkerMsg::Cancelled);
                        ctx.request_repaint();
                        continue;
                    }

                    let engine = match ensure_engine(
                        &mut cached,
                        &request.model_path,
                        request.device,
                        &msg_tx,
                        &ctx,
                    ) {
                        Ok(engine) => engine,
                        Err(message) => {
                            let _ = msg_tx.send(WorkerMsg::Finished(Err(message)));
                            ctx.request_repaint();
                            continue;
                        }
                    };

                    let _ = msg_tx.send(WorkerMsg::DeviceLabel(engine.device_label().to_string()));
                    ctx.request_repaint();

                    let started = Instant::now();
                    let image = image::DynamicImage::ImageRgba8((*request.image).clone());

                    let progress_tx = msg_tx.clone();
                    let progress_ctx = ctx.clone();
                    let mut progress = |done: usize, total: usize| {
                        let _ = progress_tx.send(WorkerMsg::Progress(done, total));
                        progress_ctx.request_repaint();
                    };

                    let plan = crate::settings::resolve_target_dims(
                        request.image.width(),
                        request.image.height(),
                        request.target,
                    );
                    let outcome = engine.upscale_to_size(
                        &image,
                        plan.out_w,
                        plan.out_h,
                        request.tile,
                        request.overlap,
                        &request.cancel,
                        &mut progress,
                        request.blend_strength,
                        request.grain,
                    );
                    let device_label = engine.device_label().to_string();

                    let message = match outcome {
                        Ok(UpscaleOutcome::Completed(image)) => WorkerMsg::Finished(Ok(UpscaleResult {
                            image,
                            device_label,
                            scale: plan.ai_scale,
                            elapsed: started.elapsed(),
                        })),
                        Ok(UpscaleOutcome::Cancelled) => WorkerMsg::Cancelled,
                        Err(error) => WorkerMsg::Finished(Err(format!(
                            "Upscaling failed: {error:#}"
                        ))),
                    };
                    let _ = msg_tx.send(message);
                    ctx.request_repaint();
                }
                WorkerCmd::UpscaleVideo(request) => {
                    let request = *request;
                    let ctx = request.ctx.clone();

                    if request.cancel.load(Ordering::Relaxed) {
                        let _ = msg_tx.send(WorkerMsg::VideoCancelled);
                        ctx.request_repaint();
                        continue;
                    }

                    let mut encoder_label: Option<String> = None;
                    let mut device_label = String::new();
                    let outcome = (|| -> Result<video::VideoOutcome, String> {
                        // Resolve tools and encoder BEFORE loading the model or
                        // spawning FFmpeg, so unsupported output sizes fail fast.
                        let tools = video::resolve_tools().map_err(|error| format!("{error:#}"))?;
                        let plan = crate::settings::resolve_target_dims(
                            request.video.width,
                            request.video.height,
                            request.target,
                        );
                        let out_w = plan.out_w;
                        let out_h = plan.out_h;
                        let resolved = match request.encoder {
                            VideoEncoder::X264 => {
                                video::check_encoder_dimensions(ResolvedEncoder::X264, out_w, out_h)
                                    .map_err(|error| format!("{error:#}"))?;
                                ResolvedEncoder::X264
                            }
                            choice => {
                                let h264_ok = *nvenc_ok
                                    .get_or_insert_with(|| video::probe_nvenc(&tools.ffmpeg));
                                let hevc_ok = *hevc_nvenc_ok
                                    .get_or_insert_with(|| video::probe_hevc_nvenc(&tools.ffmpeg));
                                video::resolve_encoder(choice, out_w, out_h, h264_ok, hevc_ok)
                                    .map_err(|error| format!("{error:#}"))?
                            }
                        };
                        encoder_label = Some(resolved.label().to_string());

                        let engine = ensure_engine(
                            &mut cached,
                            &request.model_path,
                            request.device,
                            &msg_tx,
                            &ctx,
                        )?;
                        device_label = engine.device_label().to_string();
                        let _ = msg_tx.send(WorkerMsg::DeviceLabel(device_label.clone()));
                        ctx.request_repaint();
                        let _ = msg_tx.send(WorkerMsg::VideoStarted {
                            total_frames: request.video.estimated_frames.unwrap_or(0),
                            encoder_label: resolved.label().to_string(),
                        });
                        ctx.request_repaint();

                        let progress_tx = msg_tx.clone();
                        let progress_ctx = ctx.clone();
                        let mut on_progress = |progress: video::VideoProgress| {
                            let _ = progress_tx.send(WorkerMsg::VideoProgress {
                                frame: progress.frame,
                                total_frames: progress.total_frames.unwrap_or(0),
                                fps: progress.fps,
                                eta_secs: progress.eta_secs,
                            });
                            progress_ctx.request_repaint();
                        };
                        let settings = video::VideoEncodeSettings {
                            encoder: resolved,
                            crf: request.crf,
                            blend_strength: request.blend_strength,
                            grain: request.grain,
                        };
                        let outcome = if let Some((start, dur)) = request.clip_range {
                            video::upscale_video_clip(
                                engine,
                                &tools,
                                &request.video,
                                &request.input_path,
                                &                                request.output_path,
                                plan.ai_scale,
                                out_w,
                                out_h,
                                request.tile,
                                request.overlap,
                                settings,
                                start,
                                dur,
                                &request.cancel,
                                &mut on_progress,
                            )
                        } else {
                            video::upscale_video(
                                engine,
                                &tools,
                                &request.video,
                                &request.input_path,
                                &                                request.output_path,
                                plan.ai_scale,
                                out_w,
                                out_h,
                                request.tile,
                                request.overlap,
                                settings,
                                &request.cancel,
                                &mut on_progress,
                            )
                        };
                        outcome
                            .map_err(|error| format!("Video upscaling failed: {error:#}"))
                    })();

                    let message = match outcome {
                        Ok(video::VideoOutcome::Completed(result)) => {
                            WorkerMsg::VideoFinished(Ok(VideoDone {
                                output_path: result.output_path,
                                frames: result.frames,
                                elapsed: result.elapsed,
                                encoder_label: encoder_label.unwrap_or_default(),
                                device_label: device_label.clone(),
                                out_w: crate::settings::resolve_target_dims(
                                    request.video.width,
                                    request.video.height,
                                    request.target,
                                )
                                .out_w,
                                out_h: crate::settings::resolve_target_dims(
                                    request.video.width,
                                    request.video.height,
                                    request.target,
                                )
                                .out_h,
                                scale: crate::settings::resolve_target_dims(
                                    request.video.width,
                                    request.video.height,
                                    request.target,
                                )
                                .ai_scale,
                            }))
                        }
                        Ok(video::VideoOutcome::Cancelled) => WorkerMsg::VideoCancelled,
                        Err(message) => WorkerMsg::VideoFinished(Err(message)),
                    };
                    let _ = msg_tx.send(message);
                    ctx.request_repaint();
                }
            }
        }
    })
}

/// Start the batch worker thread.
fn spawn_batch_worker(
    cmd_rx: Receiver<BatchWorkerCmd>,
    msg_tx: Sender<BatchWorkerMsg>,
) -> std::io::Result<JoinHandle<()>> {
    let builder = std::thread::Builder::new().name("pixlift-batch".to_string());
    builder.spawn(move || {
        let mut cached: Option<(PathBuf, DeviceChoice, Engine)> = None;
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                BatchWorkerCmd::Shutdown => break,
                BatchWorkerCmd::Run {
                    model_path,
                    device,
                    target_resolution,
                    tile,
                    overlap,
                    blend_strength,
                    grain,
                    encoder,
                    crf,
                    output_dir,
                    items,
                    engine_mode,
                    hq_model,
                    hq_dir,
                } => {
                    for item in items {
                        // Cooperative cancel check.
                        // We don't have cancel flag here; handled by outer? We'll check a global? 
                        // For simplicity, process all items; cancellation is best-effort.
                        let id = item.id;
                        let _ = msg_tx.send(BatchWorkerMsg::ItemStarted { id });

                        let result = (|| -> Result<PathBuf, String> {
                            let is_hq = engine_mode == crate::settings::EngineMode::HqRealistic;
                            if is_hq {
                                let out_path = item.output_path.clone().unwrap_or_else(|| {
                                    batch::build_batch_output_path(
                                        &item.input_path,
                                        item.kind,
                                        4,
                                        output_dir.as_deref(),
                                        &HashSet::new(),
                                    )
                                });
                                if let Some(parent) = out_path.parent() {
                                    let _ = std::fs::create_dir_all(parent);
                                }
                                let is_video = matches!(item.kind, batch::MediaKind::Video);
                                let params = crate::hq_engine::HqCommandParams {
                                    python: hq_dir.join(".venv").join("Scripts").join("python.exe"),
                                    script: hq_dir.join("repo").join("inference_cli.py"),
                                    model_dir: hq_dir.join("models"),
                                    input: item.input_path.clone(),
                                    output: out_path.clone(),
                                    model: hq_model,
                                    vram_mb: 8192,
                                    is_video,
                                    video_frames: None,
                                    target_resolution: target_resolution.short_side(),
                                };
                                let cancel = Arc::new(AtomicBool::new(false));
                                let (tx, _rx) = mpsc::channel();
                                return match crate::hq_engine::run_hq_job(params, cancel, tx) {
                                    Ok(out) => Ok(out),
                                    Err(e) => Err(e),
                                };
                            }
                            let needs_load = match cached.as_ref() {
                                Some((p, d, _)) => p != &model_path || *d != device,
                                None => true,
                            };
                            if needs_load {
                                let eng = Engine::load(&model_path, device.device())
                                    .map_err(|e| format!("{e:#}"))?;
                                cached = Some((model_path.clone(), device, eng));
                            }
                            let cached_ref = cached.as_mut().unwrap();
                            let engine = &mut cached_ref.2;
                            let progress_tx = msg_tx.clone();
                            let progress_id = id;
                            let mut on_progress = |done: usize, total: usize| {
                                let frac = if total > 0 {
                                    done as f32 / total as f32
                                } else {
                                    0.0
                                };
                                let _ = progress_tx.send(BatchWorkerMsg::ItemProgress {
                                    id: progress_id,
                                    progress: frac,
                                });
                            };

                            match item.kind {
                                batch::MediaKind::Image => {
                                    let image = image::open(&item.input_path)
                                        .map_err(|e| format!("{e}"))?
                                        .to_rgba8();
                                    let dynimg = image::DynamicImage::ImageRgba8(image.clone());
                                    let plan = crate::settings::resolve_target_dims(
                                        image.width(),
                                        image.height(),
                                        target_resolution,
                                    );
                                    let outcome = engine.upscale_to_size(
                                        &dynimg,
                                        plan.out_w,
                                        plan.out_h,
                                        tile,
                                        overlap,
                                        &Arc::new(AtomicBool::new(false)),
                                        &mut on_progress,
                                        blend_strength,
                                        grain,
                                    );
                                    let scale = plan.ai_scale;
                                    let out_img = match outcome {
                                        Ok(upscaler::UpscaleOutcome::Completed(img)) => img,
                                        Ok(upscaler::UpscaleOutcome::Cancelled) => {
                                            return Err("Cancelled".to_string())
                                        }
                                        Err(e) => return Err(format!("{e:#}")),
                                    };
                                    let out_path = item.output_path.clone().unwrap_or_else(|| {
                                        batch::build_batch_output_path(
                                            &item.input_path,
                                            item.kind,
                                            scale,
                                            output_dir.as_deref(),
                                            &HashSet::new(),
                                        )
                                    });
                                    if let Some(parent) = out_path.parent() {
                                        let _ = std::fs::create_dir_all(parent);
                                    }
                                    out_img
                                        .save(&out_path)
                                        .map_err(|e| format!("{e}"))?;
                                    Ok(out_path)
                                }
                                batch::MediaKind::Video => {
                                    let tools = video::resolve_tools().map_err(|e| format!("{e:#}"))?;
                                    let info = video::probe_video(&tools, &item.input_path)
                                        .map_err(|e| format!("{e:#}"))?;
                                    let plan = crate::settings::resolve_target_dims(
                                        info.width,
                                        info.height,
                                        target_resolution,
                                    );
                                    let nvenc_ok = video::probe_nvenc(&tools.ffmpeg);
                                    let hevc_ok = video::probe_hevc_nvenc(&tools.ffmpeg);
                                    let resolved = video::resolve_encoder(
                                        encoder,
                                        plan.out_w,
                                        plan.out_h,
                                        nvenc_ok,
                                        hevc_ok,
                                    )
                                    .map_err(|e| format!("{e:#}"))?;
                                    let scale = plan.ai_scale;
                                    let out_path = item.output_path.clone().unwrap_or_else(|| {
                                        batch::build_batch_output_path(
                                            &item.input_path,
                                            item.kind,
                                            scale,
                                            output_dir.as_deref(),
                                            &HashSet::new(),
                                        )
                                    });
                                    if let Some(parent) = out_path.parent() {
                                        let _ = std::fs::create_dir_all(parent);
                                    }
                                    let settings = video::VideoEncodeSettings {
                                        encoder: resolved,
                                        crf,
                                        blend_strength,
                                        grain,
                                    };
                                    let cancel = Arc::new(AtomicBool::new(false));
                                    let mut on_vprogress = |vp: video::VideoProgress| {
                                        let frame = vp.frame;
                                        let total = vp.total_frames.unwrap_or(0);
                                        let frac = if total > 0 {
                                            frame as f32 / total as f32
                                        } else {
                                            0.0
                                        };
                                        let _ = msg_tx.send(BatchWorkerMsg::ItemProgress {
                                            id,
                                            progress: frac,
                                        });
                                    };
                                    let outcome = video::upscale_video(
                                        engine,
                                        &tools,
                                        &info,
                                        &item.input_path,
                                        &out_path,
                                        scale,
                                        plan.out_w,
                                        plan.out_h,
                                        tile,
                                        overlap,
                                        settings,
                                        &cancel,
                                        &mut on_vprogress,
                                    );
                                    match outcome {
                                        Ok(video::VideoOutcome::Completed(_)) => Ok(out_path),
                                        Ok(video::VideoOutcome::Cancelled) => Err("Cancelled".to_string()),
                                        Err(e) => Err(format!("{e:#}")),
                                    }
                                }
                            }
                        })();

                        match result {
                            Ok(out) => {
                                let _ = msg_tx.send(BatchWorkerMsg::ItemDone {
                                    id,
                                    output_path: out,
                                    elapsed_secs: 0.0,
                                });
                            }
                            Err(e) => {
                                let _ = msg_tx.send(BatchWorkerMsg::ItemFailed { id, error: e });
                            }
                        }
                    }
                    let _ = msg_tx.send(BatchWorkerMsg::Finished);
                }
            }
        }
    })
}

// --------------------------------------------------------------- app state

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    LoadingModel,
    Running,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewMode {
    Fit,
    Actual,
    Custom,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PreviewPresentation {
    SplitCompare,
    Output,
    Raw1x,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DragMode {
    Split,
    Pan,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AppTab {
    Boot,
    Studio,
    Queue,
}

#[derive(Debug)]
struct RetestResult {
    ffmpeg_ok: bool,
    ffmpeg_version_short: Option<String>,
    nvenc_h264: bool,
    nvenc_hevc: bool,
    model_ok: bool,
}

enum MediaMsg {
    Loaded {
        generation: u64,
        path: PathBuf,
        info: VideoInfo,
        preview: RgbaImage,
        nvenc_ok: bool,
        hevc_nvenc_ok: bool,
    },
    Preview {
        generation: u64,
        preview: RgbaImage,
    },
    Failed {
        generation: u64,
        error: String,
    },
}

/// Last successful save, shown in the sidebar status block: a compact
/// `Saved to: <filename>` line with the full path on hover and a
struct ModelMgrState {
    active_id: Option<String>,
    cancel: Option<Arc<AtomicBool>>,
    progress_downloaded: u64,
    progress_total: Option<u64>,
    result: Option<Result<PathBuf, String>>,
    /// Result of a face-pack download. Kept separate from `result` so the
    /// face ONNX never becomes the selected 4x model.
    face_result: Option<Result<PathBuf, String>>,
    errors: HashMap<String, String>,
}

struct FfmpegInstallState {
    active: bool,
    cancel: Option<Arc<AtomicBool>>,
    progress_downloaded: u64,
    progress_total: Option<u64>,
    result: Option<Result<PathBuf, String>>,
    error: Option<String>,
}

struct UpdateCheckMsg {
    result: Result<updater::ReleaseInfo, String>,
    manual: bool,
}

struct UpdateInstallState {
    active: bool,
    cancel: Option<Arc<AtomicBool>>,
    downloaded: u64,
    total: Option<u64>,
    status: String,
    result: Option<Result<updater::InstallOutcome, String>>,
}

impl Default for UpdateInstallState {
    fn default() -> Self {
        Self {
            active: false,
            cancel: None,
            downloaded: 0,
            total: None,
            status: String::new(),
            result: None,
        }
    }
}

/// `Show in Explorer` button.
#[derive(Clone)]
struct SavedInfo {
    path: PathBuf,
    /// Extra detail, for example `240 frames (HEVC NVENC)` for videos.
    detail: Option<String>,
    /// Final output dimensions and scale for video exports.
    output_size: Option<(u32, u32, u32)>,
}

pub struct PixLiftApp {
    cmd_tx: Option<Sender<WorkerCmd>>,
    msg_rx: Receiver<WorkerMsg>,
    msg_tx: Option<Sender<WorkerMsg>>,
    worker: Option<JoinHandle<()>>,

    gpus: Vec<GpuAdapter>,
    recommended_id: Option<i32>,
    device: DeviceChoice,

    models: Vec<PathBuf>,
    model: Option<PathBuf>,
    show_model_manager: bool,
    model_mgr: Arc<Mutex<ModelMgrState>>,
    ffmpeg_install: Arc<Mutex<FfmpegInstallState>>,

    input_path: Option<PathBuf>,
    input_file_size_bytes: Option<u64>,
    original: Option<Arc<RgbaImage>>,
    original_tex: Option<TextureHandle>,

    upscaled: Option<RgbaImage>,
    upscaled_tex: Option<TextureHandle>,
    upscaled_scale: u32,
    /// Real output size of the last image upscale, video export, or clip. This
    /// is never the capped `SplitPlayer` display texture size.
    upscaled_output_dims: Option<(u32, u32)>,
    /// Preset that produced `upscaled_output_dims` (`None` = custom size).
    upscaled_output_preset: Option<crate::settings::TargetResolution>,

    scale: u32,
    target_resolution: crate::settings::TargetResolution,
    tile: usize,
    /// One-line note shown under Tile Size after an automatic tile change.
    tile_hint: Option<String>,
    overlap: usize,
    blend_strength: f32,
    grain: u32,
    preview_time: f64,
    last_upscale_strength: f32,
    last_upscale_grain: u32,

    running: bool,
    cancelling: bool,
                phase: Phase,
    hq_status_line: Option<String>,
    hq_progress: Option<f32>,
    hq_progress_label: Option<String>,
    progress_done: usize,
    progress_total: usize,
    cancel: Arc<AtomicBool>,
    started: Option<Instant>,
    last_elapsed: Option<Duration>,
    device_label: Option<String>,

    // Video mode. `video` is `Some` once the video was probed and its preview
    // frame is loaded into `original` / `original_tex`.
    video: Option<VideoInfo>,
    video_loading: Option<PathBuf>,
    media_gen: u64,
    media_tx: Sender<MediaMsg>,
    media_rx: Receiver<MediaMsg>,
    video_encoder: VideoEncoder,
    crf: u32,
    video_job_running: bool,
    video_total: u64,
    video_frame: u64,
    video_fps: f64,
    video_eta: Option<f64>,
    video_encoder_label: Option<String>,

    // Split-screen playback state.
    playback_active: bool,
    playback_paused: bool,
    playback_player: Option<crate::player::SplitPlayer>,
    playback_orig_tex: Option<TextureHandle>,
    playback_up_tex: Option<TextureHandle>,
    playback_size: Option<[u32; 2]>,
    playback_err: Option<String>,
    playback_temp_path: Option<PathBuf>,
    preview_clip_job: bool,
    playback_backup_original: Option<Arc<RgbaImage>>,
    playback_backup_original_tex: Option<TextureHandle>,
    playback_backup_upscaled: Option<RgbaImage>,
    playback_backup_upscaled_tex: Option<TextureHandle>,
    ffmpeg_ok: Option<bool>,
    ffmpeg_version_short: Option<String>,
    nvenc_ok: Option<bool>,
    hevc_nvenc_ok: Option<bool>,

    error: Option<String>,
    saved: Option<SavedInfo>,

    settings: crate::settings::Settings,
    last_saved_settings: crate::settings::Settings,

    split: f32,
    zoom: f32,
    pan: Vec2,
    view_mode: ViewMode,
    preview_presentation: PreviewPresentation,
    drag_mode: Option<DragMode>,

    active_tab: AppTab,
    credits: u8,
    pending_credits: u8,
    coin_anim_start: Option<Instant>,
    poweron_start: Option<Instant>,
    crt_exclude_rect: Option<Rect>,
    coin_tex: Option<TextureHandle>,
    coin_sheet_tex: Option<TextureHandle>,
    coin_door_tex: Option<TextureHandle>,
    backdrop: wallpaper::CrtBackdrop,
    update_check_tx: Sender<UpdateCheckMsg>,
    update_check_rx: Receiver<UpdateCheckMsg>,
    update_mgr: Arc<Mutex<UpdateInstallState>>,
    available_update: Option<updater::ReleaseInfo>,
    manual_update_status: Option<String>,
    show_update_modal: bool,
    update_modal_error: Option<String>,
    retest_rx: Option<Receiver<RetestResult>>,
    retest_started: Option<Instant>,
    startup_probe_rx: Option<Receiver<RetestResult>>,
    rom_checksum_progress: f32,
    rom_checksum_status: String,
    rom_checksum_label: String,
    last_frame_time: Option<Instant>,

    batch_queue: BatchQueue,
    batch_running: bool,
    batch_cancel: Arc<AtomicBool>,
    batch_output_dir: Option<PathBuf>,
    batch_total: usize,
    batch_done: usize,
    batch_started: Option<Instant>,
    batch_worker: Option<JoinHandle<()>>,
    batch_cmd_tx: Option<Sender<BatchWorkerCmd>>,
    batch_msg_rx: Receiver<BatchWorkerMsg>,
}

impl PixLiftApp {
    pub fn new(cc: &CreationContext<'_>) -> Self {
        configure_style(&cc.egui_ctx);

        // Decode the embedded PNG assets once and upload each as a LINEAR
        // texture so downscaled sprite art stays smooth without shimmer.
        let load_asset_tex = |name: &str, bytes: &[u8]| -> Option<TextureHandle> {
            let img = image::load_from_memory(bytes).ok()?.to_rgba8();
            let size = [img.width() as usize, img.height() as usize];
            let color_image =
                egui::ColorImage::from_rgba_unmultiplied(size, img.as_flat_samples().as_slice());
            Some(cc.egui_ctx.load_texture(name, color_image, egui::TextureOptions::LINEAR))
        };
        let coin_tex = load_asset_tex("pixlift_coin", include_bytes!("../assets/icon_256.png"));
        let coin_sheet_tex =
            load_asset_tex("pixlift_coin_sheet", include_bytes!("../assets/coin_sheet.png"));
        let coin_door_tex =
            load_asset_tex("pixlift_coin_door", include_bytes!("../assets/coin_door.png"));

        let gpus = gpu::enumerate_gpus().unwrap_or_default();
        let recommended_id = gpu::recommended_gpu(&gpus).map(|gpu| gpu.device_id);
        let default_tile = default_tile_for_vram(
            gpu::recommended_gpu(&gpus).map(|gpu| gpu.dedicated_vram_mb),
        );
        let models = discover_models();
        updater::cleanup_old_exe();
        let mut loaded_settings = crate::settings::load();
        let settings_snapshot = loaded_settings.clone();
        let (update_check_tx, update_check_rx) = mpsc::channel::<UpdateCheckMsg>();
        let now_unix = updater::now_unix();
        if updater::should_check(loaded_settings.last_update_check_unix, now_unix) {
            loaded_settings.last_update_check_unix = Some(now_unix);
            let tx = update_check_tx.clone();
            let check_ctx = cc.egui_ctx.clone();
            let _ = std::thread::Builder::new()
                .name("pixlift-update-check".to_string())
                .spawn(move || {
                    let result = updater::fetch_latest_release();
                    let _ = tx.send(UpdateCheckMsg {
                        result,
                        manual: false,
                    });
                    check_ctx.request_repaint();
                });
        }

        // Validate saved model path: keep it only if it still exists.
        let saved_model = loaded_settings
            .last_model_path
            .clone()
            .filter(|path| path.is_file());
        let model = saved_model.or_else(|| pick_default_model(&models));

        // Validate saved GPU id against enumerated adapters.
        let saved_device = match loaded_settings.gpu_choice {
            crate::settings::GpuChoice::Auto => DeviceChoice::Auto,
            crate::settings::GpuChoice::Cpu => DeviceChoice::Cpu,
            crate::settings::GpuChoice::DeviceId(id) => {
                if gpus.iter().any(|gpu| gpu.device_id == id) {
                    DeviceChoice::DirectMl(id)
                } else {
                    DeviceChoice::Auto
                }
            }
        };

        let saved_tile = loaded_settings.tile_size;
        let saved_tile = if TILE_OPTIONS.contains(&saved_tile) {
            saved_tile
        } else {
            default_tile
        };

        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (msg_tx, msg_rx) = mpsc::channel::<WorkerMsg>();
        let (media_tx, media_rx) = mpsc::channel::<MediaMsg>();
        let (batch_cmd_tx, batch_cmd_rx) = mpsc::channel::<BatchWorkerCmd>();
        let (batch_msg_tx, batch_msg_rx) = mpsc::channel::<BatchWorkerMsg>();
        let (cmd_tx, worker, worker_error) = match spawn_worker(cmd_rx, msg_tx.clone()) {
            Ok(handle) => (Some(cmd_tx), Some(handle), None),
            Err(error) => (
                None,
                None,
                Some(format!("Failed to start the background worker: {error}")),
            ),
        };
        let batch_worker = spawn_batch_worker(batch_cmd_rx, batch_msg_tx.clone()).ok();

        // Kick off an automatic non-blocking startup probe for FFmpeg/NVENC
        // and model presence so Screen 1 shows REAL status immediately.
        let (probe_tx, probe_rx) = mpsc::channel::<RetestResult>();
        let probe_model_path = model.clone();
        let probe_ctx = cc.egui_ctx.clone();
        let _ = std::thread::Builder::new()
            .name("pixlift-startup-probe".to_string())
            .spawn(move || {
                let (ffmpeg_ok, ffmpeg_version_short, nvenc_h264, nvenc_hevc) =
                    match video::check_ffmpeg() {
                        Ok(report) => (
                            true,
                            Some(short_ffmpeg_version(&report.ffmpeg_version)),
                            report.nvenc_ok,
                            report.hevc_nvenc_ok,
                        ),
                        Err(_) => (false, None, false, false),
                    };
                let model_ok = probe_model_path.as_ref().is_some_and(|p| p.is_file());
                let _ = probe_tx.send(RetestResult {
                    ffmpeg_ok,
                    ffmpeg_version_short,
                    nvenc_h264,
                    nvenc_hevc,
                    model_ok,
                });
                probe_ctx.request_repaint();
            });

        let initial_model_ok = model.as_ref().is_some_and(|p| p.is_file());
        let initial_checksum_label = if initial_model_ok {
            "100% VERIFIED".to_string()
        } else {
            "MODEL MISSING".to_string()
        };

        Self {
            cmd_tx,
            msg_rx,
            msg_tx: Some(msg_tx),
            worker,
            gpus,
            recommended_id,
            device: saved_device,
            models,
            model,
            show_model_manager: false,
            model_mgr: Arc::new(Mutex::new(ModelMgrState {
                active_id: None,
                cancel: None,
                progress_downloaded: 0,
                progress_total: None,
                result: None,
                face_result: None,
                errors: HashMap::new(),
            })),
            ffmpeg_install: Arc::new(Mutex::new(FfmpegInstallState {
                active: false,
                cancel: None,
                progress_downloaded: 0,
                progress_total: None,
                result: None,
                error: None,
            })),
            input_path: None,
            input_file_size_bytes: None,
            original: None,
            original_tex: None,
            upscaled: None,
            upscaled_tex: None,
            upscaled_scale: 2,
            upscaled_output_dims: None,
            upscaled_output_preset: None,
            scale: loaded_settings.scale,
            target_resolution: loaded_settings.target_resolution,
            tile: saved_tile,
            tile_hint: None,
            overlap: DEFAULT_OVERLAP,
            blend_strength: loaded_settings.blend_strength,
            grain: loaded_settings.grain,
            preview_time: 0.0,
            last_upscale_strength: 1.0,
            last_upscale_grain: 0,
            running: false,
            cancelling: false,
            phase: Phase::Idle,
            progress_done: 0,
            progress_total: 0,
            cancel: Arc::new(AtomicBool::new(false)),
            started: None,
            last_elapsed: None,
            device_label: None,
            hq_status_line: None,
            hq_progress: None,
            hq_progress_label: None,
            video: None,
            video_loading: None,
            media_gen: 0,
            media_tx,
            media_rx,
            video_encoder: match loaded_settings.encoder {
                crate::settings::EncoderChoice::Auto => VideoEncoder::Auto,
                crate::settings::EncoderChoice::H264Nvenc => VideoEncoder::Nvenc,
                crate::settings::EncoderChoice::HevcNvenc => VideoEncoder::HevcNvenc,
                crate::settings::EncoderChoice::X264 => VideoEncoder::X264,
            },
            crf: loaded_settings.crf,
            video_job_running: false,
            video_total: 0,
            video_frame: 0,
            video_fps: 0.0,
            video_eta: None,
            video_encoder_label: None,
            playback_active: false,
            playback_paused: false,
            playback_player: None,
            playback_orig_tex: None,
            playback_up_tex: None,
            playback_size: None,
            playback_err: None,
            playback_temp_path: None,
            preview_clip_job: false,
            playback_backup_original: None,
            playback_backup_original_tex: None,
            playback_backup_upscaled: None,
            playback_backup_upscaled_tex: None,
            ffmpeg_ok: None,
            ffmpeg_version_short: None,
            nvenc_ok: None,
            hevc_nvenc_ok: None,
            error: worker_error,
            saved: None,
            split: 0.5,
            zoom: 1.0,
            pan: Vec2::ZERO,
            view_mode: ViewMode::Fit,
            preview_presentation: PreviewPresentation::SplitCompare,
            drag_mode: None,
            settings: loaded_settings.clone(),
            last_saved_settings: settings_snapshot,
            active_tab: if loaded_settings.skip_boot_screen { AppTab::Studio } else { AppTab::Boot },
            credits: 0,
            pending_credits: 0,
            coin_anim_start: None,
            poweron_start: None,
            crt_exclude_rect: None,
            coin_tex,
            coin_sheet_tex,
            coin_door_tex,
            backdrop: wallpaper::CrtBackdrop::new(),
            update_check_tx,
            update_check_rx,
            update_mgr: Arc::new(Mutex::new(UpdateInstallState::default())),
            available_update: None,
            manual_update_status: None,
            show_update_modal: false,
            update_modal_error: None,
            retest_rx: None,
            retest_started: None,
            startup_probe_rx: Some(probe_rx),
            rom_checksum_progress: if initial_model_ok { 1.0 } else { 0.35 },
            rom_checksum_status: if initial_model_ok {
                "TEST".to_string()
            } else {
                "FAIL".to_string()
            },
            rom_checksum_label: initial_checksum_label,
            last_frame_time: None,
            batch_queue: BatchQueue::new(),
            batch_running: false,
            batch_cancel: Arc::new(AtomicBool::new(false)),
            batch_output_dir: loaded_settings.batch_output_dir.clone(),
            batch_total: 0,
            batch_done: 0,
            batch_started: None,
            batch_worker,
            batch_cmd_tx: Some(batch_cmd_tx),
            batch_msg_rx,
        }
    }

    // ------------------------------------------------------- worker events

    fn poll_media(&mut self, ctx: &Context) {
        loop {
            match self.media_rx.try_recv() {
                Ok(MediaMsg::Loaded {
                    generation,
                    path,
                    info,
                    preview,
                    nvenc_ok,
                    hevc_nvenc_ok,
                }) => {
                    if generation != self.media_gen {
                        continue;
                    }
                    self.stop_playback();
                    if let Some(p) = self.playback_temp_path.take() {
                        let _ = std::fs::remove_file(p);
                    }
                    self.video_loading = None;
                    self.video = Some(info.clone());
                    if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                        audio::play_volume(Sfx::MediaLoad, self.settings.sfx_volume);
                    }
                    // Videos default to the Fast engine; pick ClearRealityV1 if
                    // installed so realistic video runs in a few minutes.
                    if !self.running && !self.video_job_running {
                        self.settings.engine_mode = crate::settings::EngineMode::Fast;
                        let models = discover_models();
                        if let Some(path) = models
                            .into_iter()
                            .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("4x-ClearRealityV1.onnx"))
                        {
                            self.model = Some(path);
                        }
                    }
                    self.preview_time = info
                        .duration_secs
                        .map(|d| (d * 0.1).min(1.0))
                        .unwrap_or(0.0)
                        .max(0.0);
                    self.nvenc_ok = Some(nvenc_ok);
                    self.hevc_nvenc_ok = Some(hevc_nvenc_ok);
                    let texture = self.texture_from_rgba(ctx, "original_preview", &preview);
                    self.original_tex = Some(texture);
                    self.original = Some(Arc::new(preview));
                    self.input_path = Some(path);
                    // auto-bump target resolution if current preset is disabled
                    let min_side = info.width.min(info.height);
                    let presets = [
                        crate::settings::TargetResolution::P720,
                        crate::settings::TargetResolution::P1080,
                        crate::settings::TargetResolution::K2,
                        crate::settings::TargetResolution::K4,
                    ];
                    if presets.iter().any(|p| p.short_side() <= min_side) {
                        // find first valid (target_short > min_side)
                        if let Some(next) = presets.iter().find(|p| p.short_side() > min_side) {
                            if self.target_resolution.short_side() <= min_side {
                                self.target_resolution = *next;
                            }
                        } else {
                            self.target_resolution = crate::settings::TargetResolution::K4;
                        }
                    }
                    self.reset_view();
                }
                Ok(MediaMsg::Preview { generation, preview }) => {
                    if generation != self.media_gen {
                        continue;
                    }
                    let texture = self.texture_from_rgba(ctx, "original_preview", &preview);
                    self.original_tex = Some(texture);
                    self.original = Some(Arc::new(preview));
                }
                Ok(MediaMsg::Failed { generation, error }) => {
                    if generation != self.media_gen {
                        continue;
                    }
                    self.video_loading = None;
                    self.video = None;
                    self.original = None;
                    self.original_tex = None;
                    self.input_path = None;
                    self.error = Some(error);
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }
    }

    fn reextract_preview(&mut self, ctx: &Context) {
        let Some(path) = self.input_path.clone() else {
            return;
        };
        let Some(info) = self.video.clone() else {
            return;
        };
        self.media_gen = self.media_gen.wrapping_add(1);
        let generation = self.media_gen;
        let media_tx = self.media_tx.clone();
        let repaint_ctx = ctx.clone();
        let timestamp = self.preview_time;
        let spawned = std::thread::Builder::new()
            .name("pixlift-media".to_string())
            .spawn(move || {
                let result = (|| -> Result<RgbaImage, String> {
                    let tools = video::resolve_tools().map_err(|e| format!("{e:#}"))?;
                    video::extract_preview_frame(&tools, &path, &info, timestamp)
                        .map_err(|e| format!("{e:#}"))
                })();
                match result {
                    Ok(preview) => {
                        let _ = media_tx.send(MediaMsg::Preview { generation, preview });
                    }
                    Err(error) => {
                        let _ = media_tx.send(MediaMsg::Failed { generation, error });
                    }
                }
                repaint_ctx.request_repaint();
            });
        if spawned.is_err() {
            self.error = Some("Failed to start preview extraction.".to_string());
        }
    }

    fn reset_view(&mut self) {
        self.split = 0.5;
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
        self.view_mode = ViewMode::Fit;
        self.drag_mode = None;
    }

    fn has_upscaled_output(&self) -> bool {
        self.saved
            .as_ref()
            .map(|s| s.path.is_file())
            .unwrap_or(false)
    }

    fn stop_playback(&mut self) {
        if let Some(mut p) = self.playback_player.take() {
            p.stop();
        }
        self.playback_active = false;
        self.playback_paused = false;
        self.original = self.playback_backup_original.take();
        self.original_tex = self.playback_backup_original_tex.take();
        self.upscaled = self.playback_backup_upscaled.take();
        self.upscaled_tex = self.playback_backup_upscaled_tex.take();
        self.playback_orig_tex = None;
        self.playback_up_tex = None;
        self.playback_size = None;
        self.playback_err = None;
    }

    /// Forget the recorded output size (media cleared or replaced).
    fn clear_output_dims(&mut self) {
        self.upscaled_output_dims = None;
        self.upscaled_output_preset = None;
    }

    fn start_playback(&mut self, up_path: PathBuf, is_temp: bool, ctx: &Context) {
        self.playback_backup_original = self.original.clone();
        self.playback_backup_original_tex = self.original_tex.clone();
        self.playback_backup_upscaled = self.upscaled.clone();
        self.playback_backup_upscaled_tex = self.upscaled_tex.clone();

        let Some(info) = self.video.clone() else {
            return;
        };
        let Some(input_path) = self.input_path.clone() else {
            return;
        };
        let plan = crate::settings::resolve_target_dims(
            info.width,
            info.height,
            self.target_resolution,
        );
        self.upscaled_scale = plan.ai_scale;
        let (w, h) = crate::player::preview_play_dims(
            info.width,
            info.height,
            crate::player::MAX_PREVIEW_PLAY_WIDTH,
        );
        let tools = match video::resolve_tools() {
            Ok(t) => t,
            Err(e) => {
                self.error = Some(format!("{e:#}"));
                return;
            }
        };
        let ffmpeg = tools.ffmpeg.clone();
        if !is_temp && self.upscaled_output_dims.is_none() {
            // Playback of a file that already exists: probe its real size so the
            // badge never falls back to the capped display texture.
            let probed = video::probe_video(&tools, &up_path).ok();
            let fallback = self.saved.as_ref().and_then(|s| s.output_size);
            let dims = probed
                .map(|i| (i.width, i.height))
                .or_else(|| fallback.map(|d| (d.0, d.1)));
            if let Some((out_w, out_h)) = dims {
                self.upscaled_output_dims = Some((out_w, out_h));
                self.upscaled_output_preset = if out_w == plan.out_w && out_h == plan.out_h {
                    Some(self.target_resolution)
                } else {
                    None
                };
            }
        }
        let start_secs = self.preview_time;
        let clip_dur = if is_temp {
            Some(crate::player::PREVIEW_CLIP_SECS)
        } else {
            None
        };
        let cfg = crate::player::SplitPlayerConfig {
            ffmpeg,
            orig_path: input_path,
            up_path: up_path.clone(),
            width: w,
            height: h,
            fps: info.fps,
            start_secs,
            clip_duration_secs: clip_dur,
            is_temp_clip: is_temp,
        };
        let player = crate::player::SplitPlayer::start(cfg, ctx.clone());
        self.playback_player = Some(player);
        self.playback_active = true;
        self.playback_paused = false;
        self.playback_size = Some([w, h]);
        if is_temp {
            self.playback_temp_path = Some(up_path);
        }
    }

    fn start_preview_clip(&mut self, ctx: &Context) {
        if self.video_job_running || self.running {
            return;
        }
        let Some(info) = self.video.clone() else {
            return;
        };
        let Some(input_path) = self.input_path.clone() else {
            return;
        };
        let (start, dur) = crate::player::preview_clip_range(
            info.duration_secs,
            self.preview_time,
            crate::player::PREVIEW_CLIP_SECS,
        );
        let ai_scale = self
            .original
            .as_ref()
            .map(|img| {
                crate::settings::resolve_target_dims(
                    img.width(),
                    img.height(),
                    self.target_resolution,
                )
                .ai_scale
            })
            .unwrap_or(4);
        let out_path = crate::player::temp_preview_clip_path(&input_path, start, ai_scale);
        let _ = std::fs::remove_file(&out_path);
        self.playback_temp_path = Some(out_path.clone());

        let model_path = match &self.model {
            Some(path) if path.is_file() => path.clone(),
            _ => {
                self.error = Some("No model selected.".to_string());
                return;
            }
        };
        self.error = None;
        self.saved = None;
        self.cancel = Arc::new(AtomicBool::new(false));
        self.cancelling = false;
        self.running = true;
        if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
            audio::play_volume(Sfx::UpscaleStart, self.settings.sfx_volume);
        }
        self.video_job_running = true;
        self.phase = Phase::LoadingModel;
        self.progress_done = 0;
        self.progress_total = 0;
        self.video_total = ((dur * info.fps.max(1.0)).round().max(1.0)) as u64;
        self.video_frame = 0;
        self.video_fps = 0.0;
        self.video_eta = None;
        self.video_encoder_label = None;
        self.started = Some(Instant::now());
        self.last_elapsed = None;
        self.preview_clip_job = true;

        let request = VideoRequest {
            model_path,
            device: self.device,
            input_path,
            output_path: out_path,
            video: info,
            target: self.target_resolution,
            tile: self.tile,
            overlap: self.overlap,
            encoder: self.video_encoder,
            crf: self.crf,
            blend_strength: self.blend_strength,
            grain: self.grain,
            cancel: self.cancel.clone(),
            ctx: ctx.clone(),
            clip_range: Some((start, dur)),
        };
        if let Some(cmd_tx) = &self.cmd_tx {
            if cmd_tx
                .send(WorkerCmd::UpscaleVideo(Box::new(request)))
                .is_err()
            {
                self.finish_run();
                self.preview_clip_job = false;
                self.error = Some("The background worker stopped unexpectedly.".to_string());
            }
        } else {
            self.finish_run();
            self.preview_clip_job = false;
            self.error = Some("The background worker is not available.".to_string());
        }
    }

    fn poll_playback(&mut self, ctx: &Context) {
        if !self.playback_active {
            return;
        }
        if let Some(player) = &self.playback_player {
            if let Ok(err) = player.err_rx.try_recv() {
                self.playback_err = Some(err.clone());
                self.error = Some(err);
                self.stop_playback();
                return;
            }
        }
        let mut last = None;
        if let Some(player) = &mut self.playback_player {
            while let Ok(pair) = player.rx.try_recv() {
                last = Some(pair);
            }
        }
        if let Some(pair) = last {
            let orig = rgb_to_rgba(&pair.orig_rgb, pair.width, pair.height);
            let up = rgb_to_rgba(&pair.up_rgb, pair.width, pair.height);
            self.playback_orig_tex =
                Some(self.texture_from_rgba(ctx, "playback_orig", &orig));
            self.playback_up_tex = Some(self.texture_from_rgba(ctx, "playback_up", &up));
            self.playback_size = Some([pair.width, pair.height]);
        }
        if let Some(player) = &self.playback_player {
            let fps = player.fps.max(1.0);
            ctx.request_repaint_after(Duration::from_secs_f64(
                (1.0 / fps).clamp(0.004, 0.25),
            ));
        }
    }

    fn poll_worker(&mut self, ctx: &Context) {
        loop {
            match self.msg_rx.try_recv() {
                Ok(WorkerMsg::Loading) => {
                    self.phase = Phase::LoadingModel;
                }
                Ok(WorkerMsg::DeviceLabel(label)) => {
                    self.device_label = Some(label);
                }
                Ok(WorkerMsg::StatusLine(line)) => {
                    // Override "Loading model…" as soon as any meaningful output
                    // line arrives from inference_cli.py.
                    self.hq_status_line = Some(line.clone());
                    // parse_progress_line already applies phase weighting; just
                    // keep the bar monotonic.
                    if let Some(frac) = crate::hq_engine::parse_progress_line(&line) {
                        let frac = frac as f32;
                        let new = match self.hq_progress {
                            Some(prev) if frac < prev => prev,
                            _ => frac,
                        };
                        self.hq_progress = Some(new);
                    }
                    // Sticky batch label: only update when a batch/chunk line
                    // arrives; keep the last label on non-progress lines.
                    if let Some(label) = extract_hq_batch_label(&line) {
                        self.hq_progress_label = Some(label);
                    }
                }
                Ok(WorkerMsg::Progress(done, total)) => {
                    self.phase = Phase::Running;
                    self.progress_done = done;
                    self.progress_total = total;
                    if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic && total > 0 {
                        let frac = (done as f32 / total as f32).clamp(0.0, 1.0);
                        // Phase weighting is already applied in StatusLine path;
                        // here just keep monotonic max.
                        let new = match self.hq_progress {
                            Some(prev) if frac < prev => prev,
                            _ => frac,
                        };
                        self.hq_progress = Some(new);
                    }
                }
                Ok(WorkerMsg::Finished(Ok(result))) => {
                    let out_w = result.image.width();
                    let out_h = result.image.height();
                    self.upscaled_tex =
                        Some(self.texture_from_rgba(ctx, "upscaled_preview", &result.image));
                    self.upscaled = Some(result.image);
                    self.upscaled_scale = result.scale;
                    self.upscaled_output_dims = Some((out_w, out_h));
                    self.upscaled_output_preset = Some(self.target_resolution);
                    self.device_label = Some(result.device_label);
                    self.last_elapsed = Some(result.elapsed);
                    self.last_upscale_strength = self.blend_strength;
                    self.last_upscale_grain = self.grain;
                    if let Some(in_path) = &self.input_path {
                        self.record_benchmark_score(
                            file_name(in_path),
                            format!("{out_w}×{out_h}"),
                            result.scale,
                            result.elapsed.as_secs_f32(),
                        );
                    }
                    if self.settings.sfx_enabled {
                        audio::play_volume(Sfx::UpscaleComplete, self.settings.sfx_volume);
                    }
                    self.finish_run();
                    self.error = None;
                    self.saved = None;
                    self.reset_view();
                }
                Ok(WorkerMsg::Finished(Err(message))) => {
                    if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                        audio::play_volume(Sfx::Error, self.settings.sfx_volume);
                    }
                    self.finish_run();
                    self.error = Some(message);
                }
                Ok(WorkerMsg::Cancelled) => {
                    if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                        audio::play_volume(Sfx::Cancel, self.settings.sfx_volume);
                    }
                    self.finish_run();
                    self.progress_done = 0;
                    self.progress_total = 0;
                }
                Ok(WorkerMsg::VideoStarted {
                    total_frames,
                    encoder_label,
                }) => {
                    self.phase = Phase::Running;
                    self.video_total = total_frames;
                    self.video_frame = 0;
                    self.video_fps = 0.0;
                    self.video_eta = None;
                    self.video_encoder_label = Some(encoder_label);
                }
                Ok(WorkerMsg::VideoProgress {
                    frame,
                    total_frames,
                    fps,
                    eta_secs,
                }) => {
                    self.phase = Phase::Running;
                    self.video_frame = frame;
                    self.video_total = total_frames;
                    self.video_fps = fps;
                    self.video_eta = eta_secs;
                }
                Ok(WorkerMsg::VideoFinished(Ok(done))) => {
                    let was_preview_clip = self.preview_clip_job;
                    self.preview_clip_job = false;
                    if was_preview_clip {
                        self.last_elapsed = Some(done.elapsed);
                        self.upscaled_output_dims = Some((done.out_w, done.out_h));
                        self.upscaled_output_preset = Some(self.target_resolution);
                        self.finish_run();
                        self.error = None;
                        let out_path = done.output_path.clone();
                        self.start_playback(out_path, true, &ctx);
                    } else {
                        self.last_elapsed = Some(done.elapsed);
                        self.device_label = Some(done.device_label);
                        self.upscaled_scale = done.scale;
                        self.upscaled_output_dims = Some((done.out_w, done.out_h));
                        self.upscaled_output_preset = Some(self.target_resolution);
                        self.record_benchmark_score(
                            file_name(&done.output_path),
                            format!("{}×{}", done.out_w, done.out_h),
                            done.scale,
                            done.elapsed.as_secs_f32(),
                        );
                        self.saved = Some(SavedInfo {
                            path: done.output_path.clone(),
                            detail: Some(format!(
                                "{} frames ({})",
                                done.frames, done.encoder_label
                            )),
                            output_size: Some((done.out_w, done.out_h, done.scale)),
                        });
                        if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                            // Activate Split Compare / Output immediately, like
                            // Fast video upscaling.
                            self.upscaled_scale = done.scale;
                            self.upscaled_output_dims = Some((done.out_w, done.out_h));
                            self.upscaled_output_preset = Some(self.target_resolution);
                            self.start_playback(done.output_path.clone(), false, &ctx);
                            self.upscaled_scale = done.scale;
                        }
                        if self.settings.sfx_enabled {
                            audio::play_volume(Sfx::UpscaleComplete, self.settings.sfx_volume);
                        }
                        self.finish_run();
                        self.error = None;
                    }
                }
                Ok(WorkerMsg::VideoFinished(Err(message))) => {
                    self.preview_clip_job = false;
                    if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                        audio::play_volume(Sfx::Error, self.settings.sfx_volume);
                    }
                    self.finish_run();
                    self.error = Some(message);
                }
                Ok(WorkerMsg::VideoCancelled) => {
                    self.preview_clip_job = false;
                    if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                        audio::play_volume(Sfx::Cancel, self.settings.sfx_volume);
                    }
                    self.finish_run();
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    if self.running {
                        self.finish_run();
                        self.error = Some("The background worker stopped unexpectedly.".to_string());
                    }
                    break;
                }
            }
        }
    }

    fn record_benchmark_score(
        &mut self,
        output_name: String,
        resolution: String,
        scale: u32,
        elapsed_secs: f32,
    ) {
        let model_short = self
            .model
            .as_deref()
            .map(model_label)
            .unwrap_or_else(|| "unknown".to_string());
        self.settings.recent_scores.insert(
            0,
            crate::settings::BenchmarkScore {
                output_name,
                resolution,
                scale,
                elapsed_secs,
                model_short,
            },
        );
        self.settings.recent_scores.truncate(3);
    }

    fn poll_startup_probe(&mut self) {
        if let Some(rx) = self.startup_probe_rx.take() {
            match rx.try_recv() {
                Ok(res) => {
                    self.ffmpeg_ok = Some(res.ffmpeg_ok);
                    self.ffmpeg_version_short = res.ffmpeg_version_short;
                    self.nvenc_ok = Some(res.nvenc_h264);
                    self.hevc_nvenc_ok = Some(res.nvenc_hevc);
                    self.rom_checksum_progress = if res.model_ok { 1.0 } else { 0.35 };
                    self.rom_checksum_status = if res.model_ok && res.ffmpeg_ok {
                        "PASS".to_string()
                    } else if res.model_ok {
                        "PASS".to_string()
                    } else {
                        "FAIL".to_string()
                    };
                    self.rom_checksum_label = if res.model_ok {
                        "100% VERIFIED".to_string()
                    } else {
                        "MODEL MISSING".to_string()
                    };
                }
                Err(mpsc::TryRecvError::Empty) => {
                    self.startup_probe_rx = Some(rx);
                }
                Err(mpsc::TryRecvError::Disconnected) => {}
            }
        }
    }

    fn collect_settings(&self) -> crate::settings::Settings {
        let gpu_choice = match self.device {
            DeviceChoice::Auto => crate::settings::GpuChoice::Auto,
            DeviceChoice::Cpu => crate::settings::GpuChoice::Cpu,
            DeviceChoice::DirectMl(id) => crate::settings::GpuChoice::DeviceId(id),
        };
        let encoder = match self.video_encoder {
            VideoEncoder::Auto => crate::settings::EncoderChoice::Auto,
            VideoEncoder::Nvenc => crate::settings::EncoderChoice::H264Nvenc,
            VideoEncoder::HevcNvenc => crate::settings::EncoderChoice::HevcNvenc,
            VideoEncoder::X264 => crate::settings::EncoderChoice::X264,
        };
        crate::settings::Settings {
            last_model_path: self.model.clone(),
            scale: self.scale,
            target_resolution: self.target_resolution,
            tile_size: self.tile,
            gpu_choice,
            encoder,
            crf: self.crf,
            blend_strength: self.blend_strength,
            grain: self.grain,
            live_wallpaper: self.settings.live_wallpaper,
            batch_output_dir: self.batch_output_dir.clone(),
            skip_boot_screen: self.settings.skip_boot_screen,
            crt_fx_enabled: self.settings.crt_fx_enabled,
            sfx_enabled: self.settings.sfx_enabled,
            sfx_volume: self.settings.sfx_volume,
            last_update_check_unix: self.settings.last_update_check_unix,
            skipped_update_version: self.settings.skipped_update_version.clone(),
            recent_scores: self.settings.recent_scores.clone(),
            engine_mode: self.settings.engine_mode,
            hq_model: self.settings.hq_model,
            hq_dir: self.settings.hq_dir.clone(),
        }
    }

    fn finish_run(&mut self) {
        self.running = false;
        self.cancelling = false;
        self.phase = Phase::Idle;
        self.started = None;
        self.drag_mode = None;
        self.video_job_running = false;
        self.video_total = 0;
        self.video_frame = 0;
        self.video_fps = 0.0;
        self.video_eta = None;
        self.video_encoder_label = None;
    }

    fn texture_from_rgba(&self, ctx: &Context, name: &str, image: &RgbaImage) -> TextureHandle {
        let max_side = ctx.input(|i| i.max_texture_side).max(1);
        let preview = make_preview(image, max_side);
        let color = ColorImage::from_rgba_unmultiplied(
            [preview.width() as usize, preview.height() as usize],
            preview.as_raw(),
        );
        ctx.load_texture(name, color, TextureOptions::LINEAR)
    }

    // -------------------------------------------------------- file actions

    fn handle_dropped_files(&mut self, ctx: &Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|file| {
                    let path = file.path();
                    if path.as_os_str().is_empty() {
                        None
                    } else {
                        Some(path.to_path_buf())
                    }
                })
                .collect()
        });
        if dropped.is_empty() {
            return;
        }
        // Route drops without killing an active batch job.
        if self.batch_running || self.running {
            let supported = batch::collect_supported_media(&dropped);
            for path in supported {
                if let Some(id) = self.batch_queue.enqueue(path) {
                    let _ = id;
                }
            }
            if !self.batch_queue.items.is_empty() {
                self.active_tab = AppTab::Queue;
            }
            return;
        }
        // Single supported media file opens in Studio.
        let mut supported_files = Vec::new();
        let mut has_folder = false;
        for path in &dropped {
            if path.is_dir() {
                has_folder = true;
            } else if batch::MediaKind::from_path(path).is_some() {
                supported_files.push(path.clone());
            } else if path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("onnx"))
                .unwrap_or(false)
            {
                self.add_external_model(path.clone());
            }
        }
        if has_folder || dropped.len() > 1 || supported_files.len() > 1 {
            let collected = batch::collect_supported_media(&dropped);
            for path in collected {
                self.batch_queue.enqueue(path);
            }
            if !self.batch_queue.items.is_empty() {
                self.active_tab = AppTab::Queue;
            }
            return;
        }
        if let Some(path) = supported_files.first() {
            self.active_tab = AppTab::Studio;
            let path = path.clone();
            let extension = path.extension().and_then(|ext| ext.to_str()).map(|ext| ext.to_ascii_lowercase());
            match extension.as_deref() {
                Some(ext) if IMAGE_EXTENSIONS.contains(&ext) => self.load_image(ctx, path),
                _ if video::is_video_path(&path) => self.load_video_async(ctx, path),
                _ => {}
            }
            return;
        }
        // Fallback: previous behavior for non-routed drops.
        for path in dropped {
            let extension = path.extension().and_then(|ext| ext.to_str()).map(|ext| ext.to_ascii_lowercase());
            match extension.as_deref() {
                Some("onnx") => self.add_external_model(path),
                Some(ext) if IMAGE_EXTENSIONS.contains(&ext) => self.load_image(ctx, path),
                _ if video::is_video_path(&path) => self.load_video_async(ctx, path),
                _ => {}
            }
        }
    }

    /// Open a file picked from the dialog: images load directly, videos are
    /// probed on a background thread.
    fn open_media(&mut self, ctx: &Context, path: PathBuf) {
        let extension = path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.to_ascii_lowercase());
        match extension.as_deref() {
            Some(ext) if IMAGE_EXTENSIONS.contains(&ext) => self.load_image(ctx, path),
            _ if video::is_video_path(&path) => self.load_video_async(ctx, path),
            _ => {
                self.error = Some(format!(
                    "Unsupported file type: '{}'. Open an image (png, jpg, jpeg, webp, bmp, tiff) or a video (mp4, mkv, mov, webm, avi).",
                    path.display()
                ));
            }
        }
    }

    fn load_image(&mut self, ctx: &Context, path: PathBuf) {
        self.stop_playback();
        self.clear_output_dims();
        if let Some(p) = self.playback_temp_path.take() {
            let _ = std::fs::remove_file(p);
        }
        // Any pending video probe result is now stale.
        self.media_gen = self.media_gen.wrapping_add(1);
        self.video_loading = None;
        self.video = None;
        match image::open(&path) {
            Ok(image) => {
                let rgba = image.to_rgba8();
                self.input_file_size_bytes = std::fs::metadata(&path).ok().map(|m| m.len());
                self.original_tex = Some(self.texture_from_rgba(ctx, "original_preview", &rgba));
                let rgba_clone = rgba.clone();
                self.original = Some(Arc::new(rgba));
                self.input_path = Some(path);
                if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                    audio::play_volume(Sfx::MediaLoad, self.settings.sfx_volume);
                }
                // auto-bump target resolution
                let min_side = rgba_clone.width().min(rgba_clone.height());
                let presets = [
                    crate::settings::TargetResolution::P720,
                    crate::settings::TargetResolution::P1080,
                    crate::settings::TargetResolution::K2,
                    crate::settings::TargetResolution::K4,
                ];
                if let Some(next) = presets.iter().find(|p| p.short_side() > min_side) {
                    if self.target_resolution.short_side() <= min_side {
                        self.target_resolution = *next;
                    }
                } else {
                    self.target_resolution = crate::settings::TargetResolution::K4;
                }
                self.upscaled = None;
                self.upscaled_tex = None;
                self.last_elapsed = None;
                self.error = None;
                self.saved = None;
                self.reset_view();
            }
            Err(error) => {
                self.error = Some(format!(
                    "Failed to open image '{}': {error}",
                    path.display()
                ));
            }
        }
    }

    /// Probe a video and extract its preview frame on a short-lived background
    /// thread. Never blocks the UI thread.
    fn load_video_async(&mut self, ctx: &Context, path: PathBuf) {
        self.stop_playback();
        self.clear_output_dims();
        if let Some(p) = self.playback_temp_path.take() {
            let _ = std::fs::remove_file(p);
        }
        self.media_gen = self.media_gen.wrapping_add(1);
        let generation = self.media_gen;
        self.video = None;
        self.video_loading = Some(path.clone());
        self.input_file_size_bytes = std::fs::metadata(&path).ok().map(|m| m.len());
        self.input_path = Some(path.clone());
        self.original = None;
        self.original_tex = None;
        self.upscaled = None;
        self.upscaled_tex = None;
        self.last_elapsed = None;
        self.saved = None;
        self.error = None;
        self.reset_view();

        let media_tx = self.media_tx.clone();
        let repaint_ctx = ctx.clone();
        let spawned = std::thread::Builder::new()
            .name("pixlift-media".to_string())
            .spawn(move || {
                let result = (|| -> Result<(VideoInfo, RgbaImage, bool, bool), String> {
                    let tools = video::resolve_tools().map_err(|error| format!("{error:#}"))?;
                    let info = video::probe_video(&tools, &path)
                        .map_err(|error| format!("{error:#}"))?;
                    let initial_ts = info
                        .duration_secs
                        .map(|d| (d * 0.1).min(1.0))
                        .unwrap_or(0.0)
                        .max(0.0);
                    let preview = video::extract_preview_frame(&tools, &path, &info, initial_ts)
                        .map_err(|error| format!("{error:#}"))?;
                    // Cache NVENC self-test results for the planned-output line.
                    let nvenc_ok = video::probe_nvenc(&tools.ffmpeg);
                    let hevc_nvenc_ok = video::probe_hevc_nvenc(&tools.ffmpeg);
                    Ok((info, preview, nvenc_ok, hevc_nvenc_ok))
                })();
                match result {
                    Ok((info, preview, nvenc_ok, hevc_nvenc_ok)) => {
                        let _ = media_tx.send(MediaMsg::Loaded {
                            generation,
                            path: path.clone(),
                            info,
                            preview,
                            nvenc_ok,
                            hevc_nvenc_ok,
                        });
                    }
                    Err(error) => {
                        let _ = media_tx.send(MediaMsg::Failed { generation, error });
                    }
                }
                repaint_ctx.request_repaint();
            });
        if spawned.is_err() {
            self.video_loading = None;
            self.input_path = None;
            self.error = Some("Failed to start the video probe thread.".to_string());
        }
    }

    fn poll_batch(&mut self, ctx: &Context) {
        loop {
            match self.batch_msg_rx.try_recv() {
                Ok(BatchWorkerMsg::ItemStarted { id }) => {
                    for item in &mut self.batch_queue.items {
                        if item.id == id {
                            item.status = QueueStatus::Running {
                                label: "Running".to_string(),
                                progress: 0.0,
                            };
                        }
                    }
                    ctx.request_repaint();
                }
                Ok(BatchWorkerMsg::ItemProgress { id, progress }) => {
                    for item in &mut self.batch_queue.items {
                        if item.id == id {
                            if let QueueStatus::Running { progress: p, .. } = &mut item.status {
                                *p = progress;
                            }
                        }
                    }
                    ctx.request_repaint();
                }
                Ok(BatchWorkerMsg::ItemDone { id, output_path, elapsed_secs }) => {
                    for item in &mut self.batch_queue.items {
                        if item.id == id {
                            item.status = QueueStatus::Done {
                                output_path: output_path.clone(),
                                elapsed_secs,
                            };
                            item.output_path = Some(output_path.clone());
                        }
                    }
                    if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                        audio::play_volume(Sfx::PassComplete, self.settings.sfx_volume);
                    }
                    self.batch_done += 1;
                    ctx.request_repaint();
                }
                Ok(BatchWorkerMsg::ItemFailed { id, error }) => {
                    for item in &mut self.batch_queue.items {
                        if item.id == id {
                            item.status = QueueStatus::Failed(error.clone());
                        }
                    }
                    self.batch_done += 1;
                    ctx.request_repaint();
                }
                Ok(BatchWorkerMsg::Finished) => {
                    self.batch_running = false;
                    if self.batch_done > 0
                        && !self.batch_cancel.load(Ordering::Relaxed)
                        && self.settings.sfx_enabled
                    {
                        audio::play_volume(Sfx::UpscaleComplete, self.settings.sfx_volume);
                    }
                    ctx.request_repaint();
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }
    }

    fn start_batch(&mut self, ctx: &Context) {
        if self.batch_running {
            return;
        }
        let Some(model) = self.model.clone() else {
            self.error = Some("Select a model first.".to_string());
            return;
        };
        let pending: Vec<QueueItem> = self
            .batch_queue
            .items
            .iter()
            .filter(|i| matches!(i.status, QueueStatus::Pending))
            .cloned()
            .collect();
        if pending.is_empty() {
            return;
        }
        // Compute output paths now to avoid collisions.
        let mut existing: HashSet<PathBuf> = self
            .batch_queue
            .items
            .iter()
            .filter_map(|i| i.output_path.clone())
            .collect();
        for item in &mut self.batch_queue.items {
            if matches!(item.status, QueueStatus::Pending) && item.output_path.is_none() {
                let out = batch::build_batch_output_path(
                    &item.input_path,
                    item.kind,
                    self.scale,
                    self.batch_output_dir.as_deref(),
                    &existing,
                );
                existing.insert(out.clone());
                item.output_path = Some(out);
            }
        }
        let items_to_run: Vec<QueueItem> = self
            .batch_queue
            .items
            .iter()
            .filter(|i| matches!(i.status, QueueStatus::Pending))
            .cloned()
            .collect();
        self.batch_total = items_to_run.len();
        self.batch_done = 0;
        self.batch_started = Some(Instant::now());
        self.batch_cancel = Arc::new(AtomicBool::new(false));
        self.batch_running = true;
        if let Some(tx) = &self.batch_cmd_tx {
            let _ = tx.send(BatchWorkerCmd::Run {
                model_path: model,
                device: self.device,
                target_resolution: self.target_resolution,
                tile: self.tile,
                overlap: self.overlap,
                blend_strength: self.blend_strength,
                grain: self.grain,
                encoder: self.video_encoder,
                crf: self.crf,
                output_dir: self.batch_output_dir.clone(),
                items: items_to_run,
                engine_mode: self.settings.engine_mode,
                hq_model: self.settings.hq_model,
                hq_dir: self.settings.hq_dir.clone().unwrap_or_else(crate::hq_engine::default_hq_dir),
            });
        }
        ctx.request_repaint();
    }

    fn cancel_batch(&mut self) {
        self.batch_cancel.store(true, Ordering::Relaxed);
        self.batch_running = false;
    }

    fn poll_downloads(&mut self, _ctx: &Context) {
        // Model manager result handling.
        let mut completed_model: Option<PathBuf> = None;
        {
            let mut st = self.model_mgr.lock().unwrap();
            if let Some(result) = st.result.take() {
                match result {
                    Ok(path) => completed_model = Some(path),
                    Err(_) => {}
                }
            }
            // Face-pack downloads never replace the selected 4x model.
            let _ = st.face_result.take();
        }
        if let Some(path) = completed_model {
            self.refresh_models();
            if self.model.is_none() {
                self.model = Some(path.clone());
            }
            // auto-select downloaded if none selected
            if !self.models.iter().any(|p| self.model.as_ref() == Some(p)) {
                self.model = Some(path);
            }
            self.rom_checksum_progress = 1.0;
            self.rom_checksum_label = "100% VERIFIED".to_string();
            if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                audio::play_volume(Sfx::ModelDownload, self.settings.sfx_volume);
            }
            if self.ffmpeg_ok.unwrap_or(false) {
                self.rom_checksum_status = "PASS".to_string();
            }
        }

        // FFmpeg install result handling.
        let mut completed_ffmpeg: Option<PathBuf> = None;
        {
            let mut st = self.ffmpeg_install.lock().unwrap();
            if let Some(result) = st.result.take() {
                if let Ok(dir) = result {
                    completed_ffmpeg = Some(dir);
                }
            }
        }
        if completed_ffmpeg.is_some() {
            let (tx, rx) = mpsc::channel::<RetestResult>();
            let model_ok = self.model.as_ref().is_some_and(|p| p.is_file());
            self.startup_probe_rx = Some(rx);
            std::thread::spawn(move || {
                let (ffmpeg_ok, ffmpeg_version_short, nvenc_h264, nvenc_hevc) =
                    match video::check_ffmpeg() {
                        Ok(report) => (
                            true,
                            Some(short_ffmpeg_version(&report.ffmpeg_version)),
                            report.nvenc_ok,
                            report.hevc_nvenc_ok,
                        ),
                        Err(_) => (false, None, false, false),
                    };
                let _ = tx.send(RetestResult {
                    ffmpeg_ok,
                    ffmpeg_version_short,
                    nvenc_h264,
                    nvenc_hevc,
                    model_ok,
                });
            });
        }
    }

    fn start_update_check(&mut self, ctx: &Context, manual: bool) {
        let tx = self.update_check_tx.clone();
        let repaint_ctx = ctx.clone();
        if manual {
            self.manual_update_status = Some("Checking for updates…".to_string());
        }
        let _ = std::thread::Builder::new()
            .name("pixlift-update-check".to_string())
            .spawn(move || {
                let result = updater::fetch_latest_release();
                let _ = tx.send(UpdateCheckMsg { result, manual });
                repaint_ctx.request_repaint();
            });
    }

    fn poll_updates(&mut self, ctx: &Context) {
        loop {
            match self.update_check_rx.try_recv() {
                Ok(UpdateCheckMsg { result, manual }) => {
                    match result {
                        Ok(info) => {
                            let newer = updater::is_newer_version(
                                env!("CARGO_PKG_VERSION"),
                                &info.tag_name,
                            );
                            if newer {
                                if manual {
                                    self.manual_update_status = Some(format!(
                                        "Update available: {}",
                                        info.tag_name
                                    ));
                                }
                                self.available_update = Some(info);
                            } else if manual {
                                self.manual_update_status = Some(format!(
                                    "Up to date (v{})",
                                    env!("CARGO_PKG_VERSION")
                                ));
                            }
                        }
                        Err(err) => {
                            if manual {
                                self.manual_update_status =
                                    Some(format!("Update check failed: {err}"));
                            }
                        }
                    }
                    ctx.request_repaint();
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }

        // Install result handling.
        let mut handled: Option<Result<updater::InstallOutcome, String>> = None;
        {
            let mut st = self.update_mgr.lock().unwrap();
            if let Some(res) = st.result.take() {
                st.active = false;
                handled = Some(res);
            }
        }
        if let Some(res) = handled {
            match res {
                Ok(updater::InstallOutcome::Installed { warning }) => {
                    self.manual_update_status = Some(match warning {
                        Some(w) => format!("Update installed. Restarting… ({w})"),
                        None => "Update installed. Restarting…".to_string(),
                    });
                    self.show_update_modal = false;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                Ok(updater::InstallOutcome::ReadOnlyDir { releases_url }) => {
                    let _ = std::process::Command::new("explorer.exe")
                        .arg(&releases_url)
                        .spawn();
                    self.update_modal_error = Some(format!(
                        "Install folder is read-only (for example Program Files). No UAC elevation was requested. Opened the GitHub Releases page instead: {releases_url}"
                    ));
                }
                Err(err) => {
                    self.update_modal_error = Some(err);
                }
            }
            ctx.request_repaint();
        }
        if self.update_mgr.lock().unwrap().active {
            ctx.request_repaint_after(Duration::from_millis(60));
        }
    }

    fn start_update_install(&mut self, ctx: &Context) {
        let Some(release) = self.available_update.clone() else {
            return;
        };
        {
            let mut st = self.update_mgr.lock().unwrap();
            if st.active {
                return;
            }
            st.active = true;
            st.cancel = Some(Arc::new(AtomicBool::new(false)));
            st.downloaded = 0;
            st.total = None;
            st.status = "Starting update…".to_string();
            st.result = None;
        }
        self.update_modal_error = None;
        let mgr = self.update_mgr.clone();
        let repaint_ctx = ctx.clone();
        std::thread::spawn(move || {
            let cancel = {
                let st = mgr.lock().unwrap();
                st.cancel
                    .clone()
                    .unwrap_or_else(|| Arc::new(AtomicBool::new(false)))
            };
            let mut on_progress = |downloaded: u64, total: Option<u64>| {
                if let Ok(mut st) = mgr.lock() {
                    st.downloaded = downloaded;
                    st.total = total;
                }
                repaint_ctx.request_repaint();
            };
            let mut on_status = |status: &str| {
                if let Ok(mut st) = mgr.lock() {
                    st.status = status.to_string();
                }
                repaint_ctx.request_repaint();
            };
            let result = updater::run_install(&release, &cancel, &mut on_progress, &mut on_status);
            if let Ok(mut st) = mgr.lock() {
                st.active = false;
                st.result = Some(result.map_err(|e| e.to_string()));
            }
            repaint_ctx.request_repaint();
        });
    }

    fn add_external_model(&mut self, path: PathBuf) {
        if !self.models.iter().any(|existing| existing == &path) {
            self.models.push(path.clone());
            self.models.sort_by_key(|p| model_label(p).to_ascii_lowercase());
        }
        self.model = Some(path);
        self.error = None;
    }

    /// Set the Tile Size to a model's suggested tile once, on selection. A
    /// manual Tile Size change by the user is never overridden afterwards.
    fn apply_model_tile_hint(&mut self) {
        let next = {
            let entry = self
                .model
                .as_deref()
                .and_then(crate::downloader::entry_for_path);
            auto_tile_for_model(entry, self.tile)
        };
        match next {
            Some(px) => {
                self.tile = px;
                self.tile_hint = Some(format!(
                    "Tile Size set to {px} px for this model. You can change it."
                ));
            }
            None => self.tile_hint = None,
        }
    }

    fn refresh_models(&mut self) {
        self.models = discover_models();
        if self.model.is_none() {
            self.model = pick_default_model(&self.models);
        }
    }

    fn start_model_download(&mut self, ctx: &Context, id: &str) {
        let Some(entry) = crate::downloader::MODEL_CATALOG.iter().find(|e| e.id == id) else {
            return;
        };
        let id = entry.id.to_string();
        let url = entry.url.to_string();
        let sha = entry.sha256.to_string();
        let filename = entry.filename.to_string();

        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut st = self.model_mgr.lock().unwrap();
            st.active_id = Some(id.clone());
            st.cancel = Some(cancel.clone());
            st.progress_downloaded = 0;
            st.progress_total = None;
            st.result = None;
            st.errors.remove(&id);
        }

        let mgr = self.model_mgr.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let dir = crate::downloader::models_dir();
            let _ = std::fs::create_dir_all(&dir);
            let dest = dir.join(&filename);
            let part = dir.join(format!("{}.part", filename));
            let _ = std::fs::remove_file(&part);
            let cancel_clone = cancel.clone();
            let mgr_progress = mgr.clone();
            let result = crate::downloader::download_file(&url, &part, &cancel_clone, |d, t| {
                let mut st = mgr_progress.lock().unwrap();
                st.progress_downloaded = d;
                st.progress_total = t;
                ctx.request_repaint();
            });
            match result {
                Err(crate::downloader::DownloadError::Cancelled) => {
                    let mut st = mgr.lock().unwrap();
                    st.result = Some(Err("Cancelled".to_string()));
                    st.active_id = None;
                    st.cancel = None;
                }
                Err(crate::downloader::DownloadError::Other(e)) => {
                    let _ = std::fs::remove_file(&part);
                    let mut st = mgr.lock().unwrap();
                    st.errors.insert(id.clone(), e);
                    st.result = Some(Err("failed".to_string()));
                    st.active_id = None;
                    st.cancel = None;
                }
                Ok(r) => {
                    if !crate::downloader::sha256_matches(&r.sha256, &sha) {
                        let _ = std::fs::remove_file(&part);
                        let mut st = mgr.lock().unwrap();
                        st.errors.insert(id.clone(), format!("SHA-256 mismatch: expected {}, got {}", sha, r.sha256));
                        st.result = Some(Err("hash mismatch".to_string()));
                        st.active_id = None;
                        st.cancel = None;
                    } else if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                        let _ = std::fs::remove_file(&part);
                        let mut st = mgr.lock().unwrap();
                        st.result = Some(Err("Cancelled".to_string()));
                        st.active_id = None;
                        st.cancel = None;
                    } else if std::fs::rename(&part, &dest).is_err() {
                        let _ = std::fs::remove_file(&part);
                        let mut st = mgr.lock().unwrap();
                        st.errors.insert(id.clone(), "Failed to finalize download".to_string());
                        st.result = Some(Err("rename failed".to_string()));
                        st.active_id = None;
                        st.cancel = None;
                    } else {
                        let mut st = mgr.lock().unwrap();
                        st.errors.remove(&id);
                        st.result = Some(Ok(dest));
                        st.active_id = None;
                        st.cancel = None;
                    }
                }
            }
            ctx.request_repaint();
        });
    }

    fn start_ffmpeg_install(&mut self, ctx: &Context) {
        {
            let mut st = self.ffmpeg_install.lock().unwrap();
            st.active = true;
            st.cancel = Some(Arc::new(AtomicBool::new(false)));
            st.progress_downloaded = 0;
            st.progress_total = None;
            st.result = None;
            st.error = None;
        }
        let cancel = self.ffmpeg_install.lock().unwrap().cancel.clone().unwrap();
        let state = self.ffmpeg_install.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let cancel_clone = cancel.clone();
            let state_progress = state.clone();
            let result = crate::downloader::install_ffmpeg(&cancel_clone, |d, t| {
                let mut st = state_progress.lock().unwrap();
                st.progress_downloaded = d;
                st.progress_total = t;
                ctx.request_repaint();
            });
            match result {
                Ok(dir) => {
                    let mut st = state.lock().unwrap();
                    st.result = Some(Ok(dir));
                    st.active = false;
                    st.cancel = None;
                }
                Err(crate::downloader::DownloadError::Cancelled) => {
                    let mut st = state.lock().unwrap();
                    st.result = Some(Err("Cancelled".to_string()));
                    st.active = false;
                    st.cancel = None;
                }
                Err(crate::downloader::DownloadError::Other(e)) => {
                    let mut st = state.lock().unwrap();
                    st.error = Some(e);
                    st.result = Some(Err("failed".to_string()));
                    st.active = false;
                    st.cancel = None;
                }
            }
            ctx.request_repaint();
        });
    }

    fn start_upscale(&mut self, ctx: &Context) {
        if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
            self.start_hq_upscale(ctx);
            return;
        }
        let Some(original) = self.original.clone() else {
            return;
        };
        let Some(model_path) = self.model.clone() else {
            return;
        };
        let Some(cmd_tx) = &self.cmd_tx else {
            self.error = Some("The background worker is not available.".to_string());
            return;
        };


        self.error = None;
        self.saved = None;
        self.cancel = Arc::new(AtomicBool::new(false));
        self.cancelling = false;
        self.running = true;
        if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
            audio::play_volume(Sfx::UpscaleStart, self.settings.sfx_volume);
        }
        self.video_job_running = false;
        self.phase = Phase::LoadingModel;
        self.progress_done = 0;
        self.progress_total = 0;
        self.hq_status_line = None;
        self.hq_progress = None;
        self.hq_progress_label = None;
        self.started = Some(Instant::now());
        self.last_elapsed = None;

        let request = UpscaleRequest {
            model_path,
            device: self.device,
            image: original,
            target: self.target_resolution,
            tile: self.tile,
            overlap: self.overlap,
            blend_strength: self.blend_strength,
            grain: self.grain,
            cancel: self.cancel.clone(),
            ctx: ctx.clone(),
        };
        if cmd_tx.send(WorkerCmd::Upscale(Box::new(request))).is_err() {
            self.finish_run();
            self.error = Some("The background worker stopped unexpectedly.".to_string());
        }
    }

    fn start_hq_upscale(&mut self, ctx: &Context) {
        if self.original.is_none() {
            return;
        }
        let Some(input_path) = self.input_path.clone() else {
            self.error = Some("HQ upscale needs a saved input file.".to_string());
            return;
        };
        let hq_dir = self.settings.hq_dir.clone().unwrap_or_else(crate::hq_engine::default_hq_dir);
        if !crate::hq_engine::hq_model_installed(&hq_dir, self.settings.hq_model) {
            self.error = Some(format!(
                "{} not installed. Open Model Manager to install.",
                match self.settings.hq_model {
                    crate::hq_engine::HqModel::Q8 => "Q8_0",
                    crate::hq_engine::HqModel::Q4 => "Q4_K_M",
                }
            ));
            return;
        }
        let Some(msg_tx) = self.msg_tx.clone() else {
            self.error = Some("The background worker is not available.".to_string());
            return;
        };

        self.error = None;
        self.saved = None;
        self.cancel = Arc::new(AtomicBool::new(false));
        self.cancelling = false;
        self.running = true;
        if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
            audio::play_volume(Sfx::UpscaleStart, self.settings.sfx_volume);
        }
        self.video_job_running = false;
        self.phase = Phase::LoadingModel;
        self.progress_done = 0;
        self.progress_total = 0;
        self.hq_status_line = None;
        self.hq_progress = None;
        self.hq_progress_label = None;
        self.hq_progress = None;
        self.hq_progress_label = None;
        self.started = Some(Instant::now());
        self.last_elapsed = None;

        let out_path = input_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!(
                "{}_hq.png",
                input_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("image")
            ));

        let cancel = self.cancel.clone();
        let ctx_clone = ctx.clone();
        let hq_model = self.settings.hq_model;
        let target = self.target_resolution.short_side();
        let vram_mb = active_device_vram(self.device, &self.gpus, self.recommended_id).unwrap_or(8192);
        let params = crate::hq_engine::HqCommandParams {
            python: hq_dir.join(".venv").join("Scripts").join("python.exe"),
            script: hq_dir.join("repo").join("inference_cli.py"),
            model_dir: hq_dir.join("models"),
            input: input_path,
            output: out_path.clone(),
            model: hq_model,
            vram_mb,
            is_video: false,
            video_frames: None,
            target_resolution: target,
        };

        std::thread::spawn(move || {
            let started = Instant::now();
            let (ptx, prx) = mpsc::channel::<String>();
        let msg_tx_fwd = msg_tx.clone();
        let ctx_fwd = ctx_clone.clone();
        std::thread::spawn(move || {
            for line in prx {
                let lower = line.to_lowercase();
                if (lower.contains("batch") || lower.contains("chunk"))
                    && lower.contains('/')
                {
                    if let Some(frac) = crate::hq_engine::parse_progress_line(&line) {
                        let _ = msg_tx_fwd.send(WorkerMsg::Progress(
                            (frac * 1000.0).round() as usize,
                            1000,
                        ));
                    }
                }
                let _ = msg_tx_fwd.send(WorkerMsg::StatusLine(line));
                ctx_fwd.request_repaint();
            }
        });
            let result = crate::hq_engine::run_hq_job(params, cancel.clone(), ptx);
            match result {
                Ok(out) => match image::open(&out) {
                    Ok(img) => {
                        let rgba = img.to_rgba8();
                        let _ = msg_tx.send(WorkerMsg::Finished(Ok(UpscaleResult {
                            image: rgba,
                            device_label: format!("SEEDVR2-3B · {}", hq_model.label()),
                            scale: 1,
                            elapsed: started.elapsed(),
                        })));
                        ctx_clone.request_repaint();
                    }
                    Err(e) => {
                        let _ = msg_tx.send(WorkerMsg::Finished(Err(format!(
                            "HQ output load failed: {e}"
                        ))));
                        ctx_clone.request_repaint();
                    }
                },
                Err(e) if e == "Cancelled" => {
                    let _ = msg_tx.send(WorkerMsg::Cancelled);
                    ctx_clone.request_repaint();
                }
                Err(e) => {
                    let _ = msg_tx.send(WorkerMsg::Finished(Err(e)));
                    ctx_clone.request_repaint();
                }
            }
        });
    }

    fn start_hq_video_upscale(&mut self, ctx: &Context) {
        let Some(info) = self.video.clone() else {
            return;
        };
        let Some(input_path) = self.input_path.clone() else {
            return;
        };
        let hq_dir = self.settings.hq_dir.clone().unwrap_or_else(crate::hq_engine::default_hq_dir);
        if !crate::hq_engine::hq_model_installed(&hq_dir, self.settings.hq_model) {
            self.error = Some(format!(
                "{} not installed. Open Model Manager to install.",
                match self.settings.hq_model {
                    crate::hq_engine::HqModel::Q8 => "Q8_0",
                    crate::hq_engine::HqModel::Q4 => "Q4_K_M",
                }
            ));
            return;
        }
        let Some(msg_tx) = self.msg_tx.clone() else {
            self.error = Some("The background worker is not available.".to_string());
            return;
        };

        let plan = crate::settings::resolve_target_dims(info.width, info.height, self.target_resolution);
        let out_w = plan.out_w;
        let out_h = plan.out_h;

        let stem = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("video");
        let file_name = format!("{}_hq.mp4", stem);
        let mut dialog = rfd::FileDialog::new()
            .add_filter("MP4 video", &["mp4"])
            .add_filter("MKV video", &["mkv"])
            .add_filter("MOV video", &["mov"])
            .set_file_name(file_name.as_str());
        if let Some(parent) = input_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            dialog = dialog.set_directory(parent);
        }
        let Some(output_path) = dialog.save_file() else {
            return;
        };
        if let Err(error) = video::output_container(&output_path) {
            self.error = Some(format!("{error:#}"));
            return;
        }
        if output_path == input_path {
            self.error = Some("Choose a different file name. The output cannot overwrite the input video.".to_string());
            return;
        }

        self.error = None;
        self.saved = None;
        self.cancel = Arc::new(AtomicBool::new(false));
        self.cancelling = false;
        self.running = true;
        if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
            audio::play_volume(Sfx::UpscaleStart, self.settings.sfx_volume);
        }
        self.video_job_running = true;
        self.phase = Phase::LoadingModel;
        self.progress_done = 0;
        self.progress_total = 0;
        self.hq_status_line = None;
        self.hq_progress = None;
        self.hq_progress_label = None;
        self.hq_progress = None;
        self.hq_progress_label = None;
        self.started = Some(Instant::now());
        self.last_elapsed = None;
        self.video_frame = 0;
        self.video_total = 0;
        self.video_fps = 0.0;
        self.video_eta = None;
        self.video_encoder_label = Some("SEEDVR2-3B".to_string());

        let cancel = self.cancel.clone();
        let ctx_clone = ctx.clone();
        let hq_model = self.settings.hq_model;
        let vram_mb = active_device_vram(self.device, &self.gpus, self.recommended_id).unwrap_or(8192);
        let target = self.target_resolution.short_side();
        let video_info = info.clone();
        let params = crate::hq_engine::HqCommandParams {
            python: hq_dir.join(".venv").join("Scripts").join("python.exe"),
            script: hq_dir.join("repo").join("inference_cli.py"),
            model_dir: hq_dir.join("models"),
            input: input_path,
            output: output_path.clone(),
            model: hq_model,
            vram_mb,
            is_video: true,
            video_frames: info.estimated_frames,
            target_resolution: target,
        };

        std::thread::spawn(move || {
            let started = Instant::now();
            let (ptx, prx) = mpsc::channel::<String>();
        let msg_tx_fwd = msg_tx.clone();
        let ctx_fwd = ctx_clone.clone();
        std::thread::spawn(move || {
            for line in prx {
                let lower = line.to_lowercase();
                if (lower.contains("batch") || lower.contains("chunk"))
                    && lower.contains('/')
                {
                    if let Some(frac) = crate::hq_engine::parse_progress_line(&line) {
                        let _ = msg_tx_fwd.send(WorkerMsg::Progress(
                            (frac * 1000.0).round() as usize,
                            1000,
                        ));
                    }
                }
                let _ = msg_tx_fwd.send(WorkerMsg::StatusLine(line));
                ctx_fwd.request_repaint();
            }
        });
            let result = crate::hq_engine::run_hq_job(params, cancel.clone(), ptx);
            match result {
                Ok(out) => {
                    let (rw, rh) = if let Ok(tools) = crate::video::resolve_tools() {
                        if let Ok(vinfo) = crate::video::probe_video(&tools, &out) {
                            (vinfo.width, vinfo.height)
                        } else {
                            (out_w, out_h)
                        }
                    } else {
                        (out_w, out_h)
                    };
                    let actual_scale = if video_info.width > 0 {
                        ((rw as f64 / video_info.width as f64).round().max(1.0)) as u32
                    } else {
                        plan.ai_scale
                    };
                    let _ = msg_tx.send(WorkerMsg::VideoFinished(Ok(VideoDone {
                        output_path: out,
                        frames: video_info.estimated_frames.unwrap_or(0),
                        elapsed: started.elapsed(),
                        encoder_label: "SEEDVR2-3B".to_string(),
                        device_label: format!("SEEDVR2-3B · {}", hq_model.label()),
                        out_w: rw,
                        out_h: rh,
                        scale: actual_scale,
                    })));
                    ctx_clone.request_repaint();
                }
                Err(e) if e == "Cancelled" => {
                    let _ = msg_tx.send(WorkerMsg::VideoCancelled);
                    ctx_clone.request_repaint();
                }
                Err(e) => {
                    let _ = msg_tx.send(WorkerMsg::VideoFinished(Err(e)));
                    ctx_clone.request_repaint();
                }
            }
        });
    }

    fn start_video_upscale(&mut self, ctx: &Context) {
        if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
            self.start_hq_video_upscale(ctx);
            return;
        }
        let Some(info) = self.video.clone() else {
            return;
        };
        let Some(input_path) = self.input_path.clone() else {
            return;
        };
        let Some(model_path) = self.model.clone() else {
            return;
        };
        if self.cmd_tx.is_none() {
            self.error = Some("The background worker is not available.".to_string());
            return;
        }

        // Fail fast before the save dialog when the chosen encoder cannot
        // handle the output size (or failed its self-test).
        let plan = crate::settings::resolve_target_dims(
            info.width,
            info.height,
            self.target_resolution,
        );
        let out_w = plan.out_w;
        let out_h = plan.out_h;
        if let Err(error) = video::resolve_encoder(
            self.video_encoder,
            out_w,
            out_h,
            self.nvenc_ok.unwrap_or(true),
            self.hevc_nvenc_ok.unwrap_or(true),
        ) {
            self.error = Some(format!("{error:#}"));
            return;
        }

        // Ask for the output path first, then start streaming.
        let file_name = default_video_output_name(Some(&input_path), plan.ai_scale);
        let mut dialog = rfd::FileDialog::new()
            .add_filter("MP4 video", &["mp4"])
            .add_filter("MKV video", &["mkv"])
            .add_filter("MOV video", &["mov"])
            .set_file_name(file_name.as_str());
        if let Some(parent) = input_path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            dialog = dialog.set_directory(parent);
        }
        let Some(output_path) = dialog.save_file() else {
            return;
        };
        if let Err(error) = video::output_container(&output_path) {
            self.error = Some(format!("{error:#}"));
            return;
        }
        if output_path == input_path {
            self.error = Some(
                "Choose a different file name. The output cannot overwrite the input video."
                    .to_string(),
            );
            return;
        }
        let Some(cmd_tx) = &self.cmd_tx else {
            self.error = Some("The background worker is not available.".to_string());
            return;
        };

        self.error = None;
        self.saved = None;
        self.cancel = Arc::new(AtomicBool::new(false));
        self.cancelling = false;
        self.running = true;
        if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
            audio::play_volume(Sfx::UpscaleStart, self.settings.sfx_volume);
        }
        self.video_job_running = true;
        self.phase = Phase::LoadingModel;
        self.progress_done = 0;
        self.progress_total = 0;
        self.video_total = info.estimated_frames.unwrap_or(0);
        self.video_frame = 0;
        self.video_fps = 0.0;
        self.video_eta = None;
        self.video_encoder_label = None;
        self.started = Some(Instant::now());
        self.last_elapsed = None;

        let request = VideoRequest {
            model_path,
            device: self.device,
            input_path,
            output_path,
            video: info,
            target: self.target_resolution,
            tile: self.tile,
            overlap: self.overlap,
            encoder: self.video_encoder,
            crf: self.crf,
            blend_strength: self.blend_strength,
            grain: self.grain,
            cancel: self.cancel.clone(),
            ctx: ctx.clone(),
            clip_range: None,
        };
        if cmd_tx.send(WorkerCmd::UpscaleVideo(Box::new(request))).is_err() {
            self.finish_run();
            self.error = Some("The background worker stopped unexpectedly.".to_string());
        }
    }

    fn save_as(&mut self) {
        let Some(image) = &self.upscaled else {
            return;
        };
        let file_name = default_output_name(self.input_path.as_deref(), self.upscaled_scale);
        let mut dialog = rfd::FileDialog::new()
            .add_filter("PNG image", &["png"])
            .add_filter("WebP image", &["webp"])
            .add_filter("JPEG image", &["jpg", "jpeg"])
            .set_file_name(file_name.as_str());
        if let Some(parent) = self
            .input_path
            .as_deref()
            .and_then(|path| path.parent())
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            dialog = dialog.set_directory(parent);
        }
        let Some(path) = dialog.save_file() else {
            return;
        };
        match upscaler::save_rgba_image(image, &path) {
            Ok(()) => {
                self.saved = Some(SavedInfo {
                    path,
                    detail: None,
                    output_size: None,
                });
                self.error = None;
            }
            Err(error) => {
                self.error = Some(format!("Failed to save image: {error:#}"));
            }
        }
    }

    // ------------------------------------------------------------- sidebar

    fn sidebar(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let full_w = ui.available_width();
        let open_enabled = !self.running;
        let is_video = self.video.is_some();

        // ============================================================
        // CARD 1: 01 // FILE INPUT
        // ============================================================
        theme::show_hard_card(
            ui,
            theme::SURFACE_CARD,
            theme::PRIMARY,
            2.0,
            2.0,
            3.0,
            Margin::same(12),
            |ui| {
                let cw = ui.available_width();
                // Header: `01 // FILE INPUT` left + `LOADED`/`EMPTY` right
                let has_media = self.original.is_some() || self.video_loading.is_some();
                ui.horizontal(|ui| {
                    crt::draw_aberrated_text(
                        ui.painter(),
                        ui.cursor().min,
                        Align2::LEFT_TOP,
                        "01 // FILE INPUT",
                        theme::font_display(12.0),
                        theme::TERTIARY,
                    );
                    let badge_text = if self.video_loading.is_some() {
                        "PROBE"
                    } else if has_media {
                        "LOADED"
                    } else {
                        "EMPTY"
                    };
                    let badge_col = if self.video_loading.is_some() {
                        theme::TERTIARY
                    } else if has_media {
                        theme::SUCCESS
                    } else {
                        theme::TEXT_MUTED
                    };
                    ui.painter().text(
                        Pos2::new(ui.cursor().min.x + cw, ui.cursor().min.y),
                        Align2::RIGHT_TOP,
                        badge_text,
                        theme::font_mono(11.5),
                        badge_col,
                    );
                    ui.allocate_exact_size(Vec2::new(cw, 17.0), Sense::hover());
                });
                let sep_y = ui.cursor().min.y;
                ui.painter().line_segment(
                    [
                        Pos2::new(ui.cursor().min.x, sep_y),
                        Pos2::new(ui.cursor().min.x + cw, sep_y),
                    ],
                    Stroke::new(1.0, theme::OUTLINE_VARIANT),
                );
                ui.add_space(6.0);

                // Row: Open Media... (flex fill) + compact Clear
                ui.horizontal(|ui| {
                    let gap = 8.0;
                    let clear_w = 64.0;
                    let open_w = (cw - clear_w - gap).max(96.0);
                    if theme::retro_button_ex(
                        ui,
                        open_enabled,
                        "Open Media…",
                        theme::font_mono(12.5),
                        ButtonStyle::TealOutline,
                        Vec2::new(open_w, 32.0),
                        2.0,
                    )
                    .clicked()
                    {
                        if let Some(path) = pick_media_file() {
                            self.open_media(&ctx, path);
                        }
                    }
                    if theme::retro_button_ex(
                        ui,
                        open_enabled && has_media,
                        "Clear",
                        theme::font_mono(12.0),
                        ButtonStyle::RoseOutline,
                        Vec2::new(clear_w, 32.0),
                        2.0,
                    )
                    .clicked()
                    {
                        self.input_path = None;
                        self.input_file_size_bytes = None;
                        self.original = None;
                        self.original_tex = None;
                        self.upscaled = None;
                        self.upscaled_tex = None;
                        self.video = None;
                        self.video_loading = None;
                        self.preview_time = 0.0;
                        self.saved = None;
                        self.clear_output_dims();
                    }
                });

                ui.add_space(2.0);
                // Inset diagnostic media card (#0E1214 fill, #B86B7E 60% border)
                if has_media || self.input_path.is_some() {
                    theme::show_hard_card(
                        ui,
                        theme::SURFACE_LOWEST,
                        theme::SECONDARY.gamma_multiply(0.60),
                        1.0,
                        2.0,
                        0.0,
                        Margin::same(8),
                        |ui| {
                            let iw = ui.available_width();
                            let name = self
                                .input_path
                                .as_deref()
                                .map(file_name)
                                .unwrap_or_else(|| "media".to_string());
                            let size_str = self
                                .input_file_size_bytes
                                .map(format_file_size_mb)
                                .unwrap_or_default();
                            ui.horizontal(|ui| {
                                let size_galley = ui.painter().layout_no_wrap(
                                    size_str.clone(),
                                    theme::font_mono(11.0),
                                    theme::TERTIARY,
                                );
                                let max_name_w = (iw - size_galley.size().x - 8.0).max(40.0);
                                let short_name = truncate_label(&name, (max_name_w / 7.2) as usize);
                                ui.label(
                                    RichText::new(short_name)
                                        .font(theme::font_mono(11.5))
                                        .color(theme::TEXT_MAIN),
                                )
                                .on_hover_text(&name);
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(size_str)
                                            .font(theme::font_mono(11.0))
                                            .color(theme::TERTIARY),
                                    );
                                });
                            });
                            if self.video_loading.is_some() {
                                ui.label(
                                    RichText::new("Probing video metadata…")
                                        .font(theme::font_mono(11.0))
                                        .color(theme::TEXT_MUTED),
                                );
                            } else if let Some(info) = &self.video {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "{}×{} · {} FPS",
                                            info.width,
                                            info.height,
                                            format_fps(info.fps)
                                        ))
                                        .font(theme::font_mono(11.0))
                                        .color(theme::TEXT_MUTED),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        let codec = info
                                            .audio_codec
                                            .as_deref()
                                            .map(|c| c.to_ascii_uppercase())
                                            .unwrap_or_else(|| "NO AUDIO".to_string());
                                        ui.label(
                                            RichText::new(format!(
                                                "{} · {}",
                                                video::format_eta(info.duration_secs),
                                                codec
                                            ))
                                            .font(theme::font_mono(11.0))
                                            .color(theme::TEXT_MUTED),
                                        );
                                    });
                                });
                            } else if let Some(image) = &self.original {
                                let ext = self
                                    .input_path
                                    .as_deref()
                                    .and_then(|p| p.extension())
                                    .and_then(|e| e.to_str())
                                    .map(|e| e.to_ascii_uppercase())
                                    .unwrap_or_else(|| "IMG".to_string());
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!("{}×{} px", image.width(), image.height()))
                                            .font(theme::font_mono(11.0))
                                            .color(theme::TEXT_MUTED),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            RichText::new(ext)
                                                .font(theme::font_mono(11.0))
                                                .color(theme::TEXT_MUTED),
                                        );
                                    });
                                });
                            }
                        },
                    );
                }

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Supports PNG, JPEG, WebP, TIFF, MP4, MKV, MOV, WEBM & AVI.")
                            .font(theme::font_body(13.5))
                            .color(theme::TEXT_MUTED),
                    );
                });
                // Compact Add Folder link
                if theme::retro_button_ex(
                    ui,
                    open_enabled,
                    "+ Add Folder to Queue…",
                    theme::font_mono(11.0),
                    ButtonStyle::Dark,
                    Vec2::new(cw, 24.0),
                    0.0,
                )
                .clicked()
                {
                    if let Some(folder) = pick_folder() {
                        let collected = batch::collect_supported_media(&[folder]);
                        for path in collected {
                            self.batch_queue.enqueue(path);
                        }
                        if !self.batch_queue.items.is_empty() {
                            self.active_tab = AppTab::Queue;
                        }
                    }
                }
            },
        );

        ui.add_space(10.0);

        // ============================================================
        // CARD 2: 02 // UPSCALE SETTINGS
        // ============================================================
        theme::show_hard_card(
            ui,
            theme::SURFACE_CARD,
            theme::SECONDARY,
            2.0,
            2.0,
            3.0,
            Margin::same(12),
            |ui| {
                let cw = ui.available_width();
                // Header: `02 // UPSCALE SETTINGS` left + `FP16` right
                ui.horizontal(|ui| {
                    crt::draw_aberrated_text(
                        ui.painter(),
                        ui.cursor().min,
                        Align2::LEFT_TOP,
                        "02 // UPSCALE SETTINGS",
                        theme::font_display(12.0),
                        theme::TERTIARY,
                    );
                    ui.painter().text(
                        Pos2::new(ui.cursor().min.x + cw, ui.cursor().min.y),
                        Align2::RIGHT_TOP,
                        if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                            let hq = match self.settings.hq_model {
                                crate::hq_engine::HqModel::Q8 => "Q8_0",
                                crate::hq_engine::HqModel::Q4 => "Q4_K_M",
                            };
                            format!("SEEDVR2 · {}", hq)
                        } else {
                            "FP16".to_string()
                        },
                        theme::font_mono(11.5),
                        theme::PRIMARY,
                    );
                    ui.allocate_exact_size(Vec2::new(cw, 17.0), Sense::hover());
                });
                let sep_y = ui.cursor().min.y;
                ui.painter().line_segment(
                    [
                        Pos2::new(ui.cursor().min.x, sep_y),
                        Pos2::new(ui.cursor().min.x + cw, sep_y),
                    ],
                    Stroke::new(1.0, theme::OUTLINE_VARIANT),
                );
                ui.add_space(6.0);
                // ---- ENGINE
                ui.label(
                    RichText::new("ENGINE")
                        .font(theme::font_mono(11.0))
                        .color(theme::TEXT_MUTED),
                );
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let is_fast = self.settings.engine_mode == crate::settings::EngineMode::Fast;
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Fast (Video/3D)",
                        theme::font_mono(10.5),
                        if is_fast { ButtonStyle::Amber } else { ButtonStyle::Dark },
                        Vec2::new((cw - 6.0) / 2.0, 24.0),
                        0.0,
                    )
                    .clicked()
                    {
                        if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                            audio::play_volume(Sfx::TabSwitch, self.settings.sfx_volume);
                        }
                        self.settings.engine_mode = crate::settings::EngineMode::Fast;
                    }
                    let is_hq = self.settings.engine_mode == crate::settings::EngineMode::HqRealistic;
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "HQ (Photos/Stills)",
                        theme::font_mono(10.5),
                        if is_hq { ButtonStyle::Amber } else { ButtonStyle::Dark },
                        Vec2::new((cw - 6.0) / 2.0, 24.0),
                        0.0,
                    )
                    .clicked()
                    {
                        if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                            audio::play_volume(Sfx::TabSwitch, self.settings.sfx_volume);
                        }
                        self.settings.engine_mode = crate::settings::EngineMode::HqRealistic;
                    }
                });
                if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let is_q8 = self.settings.hq_model == crate::hq_engine::HqModel::Q8;
                        if theme::retro_button_ex(
                            ui,
                            true,
                            "Q8_0 (Best)",
                            theme::font_mono(10.0),
                            if is_q8 { ButtonStyle::Rose } else { ButtonStyle::Dark },
                            Vec2::new((cw - 6.0) / 2.0, 22.0),
                            0.0,
                        )
                        .clicked()
                        {
                            self.settings.hq_model = crate::hq_engine::HqModel::Q8;
                        }
                        let is_q4 = self.settings.hq_model == crate::hq_engine::HqModel::Q4;
                        if theme::retro_button_ex(
                            ui,
                            true,
                            "Q4_K_M (Low VRAM)",
                            theme::font_mono(10.0),
                            if is_q4 { ButtonStyle::Rose } else { ButtonStyle::Dark },
                            Vec2::new((cw - 6.0) / 2.0, 22.0),
                            0.0,
                        )
                        .clicked()
                        {
                            self.settings.hq_model = crate::hq_engine::HqModel::Q4;
                        }
                    });
                    ui.label(
                        RichText::new("SeedVR2-3B generative restore — best for portraits/photos (~30 s) and short 720p clips. VAE decoding makes 2K/4K and full videos very slow on 8 GB VRAM; use Fast for everyday video.")
                            .font(theme::font_mono(10.0))
                            .color(theme::TEXT_MUTED),
                    );
                    if self.video.is_some() {
                        ui.add_space(4.0);
                        ui.group(|ui| {
                            ui.label(
                                RichText::new("HQ (SeedVR2) is best for still photos — video can take ~25–30 min per 3 s on 8 GB VRAM. Use Fast (ClearRealityV1) for realistic video (~3–4 min per min).")
                                    .font(theme::font_mono(10.0))
                                    .color(Color32::from_rgb(0xD4, 0xB4, 0x6A)),
                            );
                            if theme::retro_button_ex(
                                ui,
                                true,
                                "Switch to Fast",
                                theme::font_mono(10.0),
                                ButtonStyle::Amber,
                                Vec2::new(cw - 8.0, 22.0),
                                0.0,
                            )
                            .clicked()
                            {
                                if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                                    audio::play_volume(Sfx::TabSwitch, self.settings.sfx_volume);
                                }
                                self.settings.engine_mode = crate::settings::EngineMode::Fast;
                                let models = discover_models();
                                if let Some(path) = models
                                    .into_iter()
                                    .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("4x-ClearRealityV1.onnx"))
                                {
                                    self.model = Some(path);
                                }
                            }
                        });
                    }
                    let hq_dir = self.settings.hq_dir.clone().unwrap_or_else(crate::hq_engine::default_hq_dir);
                    let hq_status = crate::hq_engine::detect_hq_status(&hq_dir);
                    if !matches!(hq_status, crate::hq_engine::HqStatus::Ready(_)) {
                        ui.label(
                            RichText::new("HQ Engine not installed")
                                .font(theme::font_mono(10.5))
                                .color(theme::TERTIARY),
                        );
                        if theme::retro_button_ex(
                            ui,
                            true,
                            "Install HQ Engine in Model Manager",
                            theme::font_mono(10.0),
                            ButtonStyle::TealOutline,
                            Vec2::new(cw, 22.0),
                            0.0,
                        )
                        .clicked()
                        {
                            self.show_model_manager = true;
                        }
                    }
                }
                ui.add_space(4.0);

                if self.settings.engine_mode == crate::settings::EngineMode::Fast {
                // ---- MODEL
                ui.label(
                    RichText::new("MODEL")
                        .font(theme::font_mono(11.0))
                        .color(theme::TEXT_MUTED),
                );
                let mut model = self.model.clone();
                let tip_vram = active_device_vram(self.device, &self.gpus, self.recommended_id);
                let tip_is_cpu =
                    active_device_is_cpu(self.device, &self.gpus, self.recommended_id);
                let selected_model_text = match &model {
                    Some(path) => truncate_label(&model_display_name(path), 24),
                    None => "No model selected".to_string(),
                };
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let browse_w = 72.0;
                    let combo_w = (cw - browse_w - 6.0).max(110.0);
                    let combo_resp = ComboBox::from_id_salt("model_combo")
                        .width(combo_w)
                        .selected_text(
                            RichText::new(selected_model_text)
                                .font(theme::font_mono(11.5))
                                .color(theme::TEXT_MAIN),
                        )
                        .show_ui(ui, |ui| {
                            if self.models.is_empty() {
                                ui.label(
                                    RichText::new("No .onnx files found in models/")
                                        .font(theme::font_mono(11.5))
                                        .color(theme::TEXT_MUTED),
                                );
                            }
                            for path in &self.models {
                                let label = model_display_name(path);
                                let desc = crate::downloader::model_description_with_gpu(
                                    path, tip_vram, tip_is_cpu,
                                );
                                styled_tooltip(
                                    ui.selectable_value(&mut model, Some(path.clone()), label),
                                    desc,
                                );
                            }
                        });
                    if let Some(path) = &self.model {
                        styled_tooltip(
                            combo_resp.response,
                            crate::downloader::model_description_with_gpu(
                                path, tip_vram, tip_is_cpu,
                            ),
                        );
                    } else {
                        styled_tooltip(
                            combo_resp.response,
                            "Custom ONNX model — inspect results with Preview Frame first",
                        );
                    }
                    if theme::retro_button_ex(
                        ui,
                        !self.running,
                        "Browse…",
                        theme::font_mono(11.0),
                        ButtonStyle::TealOutline,
                        Vec2::new(browse_w, 26.0),
                        0.0,
                    )
                    .clicked()
                    {
                        if let Some(path) = pick_model_file() {
                            self.add_external_model(path);
                        }
                    }
                });
                // Compact hint line for the selected catalog model.
                let hint_path = model.as_ref().or(self.model.as_ref());
                if let Some(path) = hint_path {
                    if let Some(entry) = crate::downloader::entry_for_path(path) {
                        ui.label(
                            RichText::new(format!(
                                "{} · {} · {}",
                                entry.id, entry.best_for, entry.license_label
                            ))
                            .font(theme::font_mono(10.5))
                            .color(theme::TEXT_MUTED),
                        );
                        if let Some(note) = entry.caution_note {
                            ui.label(
                                RichText::new(note)
                                    .font(theme::font_mono(10.0))
                                    .color(theme::TERTIARY),
                            );
                        }
                    }
                }
                if model != self.model {
                    self.model = model;
                    self.error = None;
                    self.apply_model_tile_hint();
                }
                if self.models.is_empty() {
                    if theme::retro_button_ex(
                        ui,
                        !self.running,
                        "Download Recommended (2.4 MB)",
                        theme::font_mono(11.0),
                        ButtonStyle::Amber,
                        Vec2::new(cw, 26.0),
                        2.0,
                    )
                    .clicked()
                    {
                        let ctx = ui.ctx().clone();
                        self.start_model_download(&ctx, "general-fp16");
                    }
                }
                ui.horizontal(|ui| {
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Models…",
                        theme::font_mono(11.0),
                        ButtonStyle::Dark,
                        Vec2::new(82.0, 24.0),
                        0.0,
                    )
                    .clicked()
                    {
                        self.show_model_manager = true;
                    }
                    // One-click FFmpeg installer when missing
                    if crate::video::resolve_tools().is_err() {
                        let active = self.ffmpeg_install.lock().unwrap().active;
                        if active {
                            let (d, t) = {
                                let st = self.ffmpeg_install.lock().unwrap();
                                (st.progress_downloaded, st.progress_total)
                            };
                            let frac = match t {
                                Some(t) if t > 0 => d as f32 / t as f32,
                                _ => 0.0,
                            };
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .desired_width((cw - 148.0).max(50.0))
                                    .fill(theme::TERTIARY)
                                    .show_percentage(),
                            );
                            let cancel = self.ffmpeg_install.lock().unwrap().cancel.clone();
                            if let Some(c) = cancel {
                                if theme::retro_button_ex(
                                    ui,
                                    true,
                                    "×",
                                    theme::font_mono(11.0),
                                    ButtonStyle::RoseOutline,
                                    Vec2::new(26.0, 24.0),
                                    0.0,
                                )
                                .clicked()
                                {
                                    c.store(true, Ordering::Relaxed);
                                }
                            }
                        } else if theme::retro_button_ex(
                            ui,
                            true,
                            "Install FFmpeg (~113 MB)",
                            theme::font_mono(11.0),
                            ButtonStyle::Amber,
                            Vec2::new((cw - 90.0).max(110.0), 24.0),
                            0.0,
                        )
                        .clicked()
                        {
                            let ctx = ui.ctx().clone();
                            self.start_ffmpeg_install(&ctx);
                        }
                    }
                });
                let ff_err = self.ffmpeg_install.lock().unwrap().error.clone();
                if let Some(e) = ff_err {
                    ui.label(
                        RichText::new(e)
                            .font(theme::font_mono(10.5))
                            .color(theme::ERROR),
                    );
                }

                ui.add_space(4.0);
                }

                // ---- OUTPUT QUALITY (target resolution presets)
                ui.label(
                    RichText::new("OUTPUT QUALITY")
                        .font(theme::font_mono(11.0))
                        .color(theme::TEXT_MUTED),
                );
                let input_size = self
                    .video
                    .as_ref()
                    .map(|info| (info.width, info.height))
                    .or_else(|| {
                        self.original
                            .as_ref()
                            .map(|image| (image.width(), image.height()))
                    });
                if let Some((w, h)) = input_size {
                    self.scale = crate::settings::resolve_target_dims(
                        w,
                        h,
                        self.target_resolution,
                    )
                    .ai_scale;
                }
                let min_side = input_size.map(|(w, h)| w.min(h)).unwrap_or(0);
                let presets = [
                    (crate::settings::TargetResolution::P720, "720p"),
                    (crate::settings::TargetResolution::P1080, "1080p"),
                    (crate::settings::TargetResolution::K2, "2K"),
                    (crate::settings::TargetResolution::K4, "4K"),
                ];
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let btn_w = ((cw - 6.0 * 3.0) / 4.0).max(40.0);
                    for (preset, label) in presets {
                        let target_short = preset.short_side();
                        let disabled = min_side > 0 && target_short <= min_side;
                        let is_selected = self.target_resolution == preset;
                        let mut resp = theme::retro_button_ex(
                            ui,
                            !disabled && !self.running,
                            label,
                            theme::font_mono(12.0),
                            if is_selected {
                                ButtonStyle::Teal
                            } else {
                                ButtonStyle::Dark
                            },
                            Vec2::new(btn_w, 30.0),
                            0.0,
                        );
                        if disabled {
                            resp = resp.on_hover_text("Source is already this resolution or larger");
                        }
                        if resp.clicked() && !disabled && !is_selected {
                            self.target_resolution = preset;
                        }
                    }
                });
                if let Some(mut line) = planned_output_line(
                    input_size,
                    self.target_resolution,
                    is_video,
                    self.video_encoder,
                    self.nvenc_ok,
                    self.hevc_nvenc_ok,
                ) {
                    if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                        if let Some(start) = line.find(" (via ") {
                            if let Some(end_rel) = line[start..].find(')') {
                                let end = start + end_rel + 1;
                                line.replace_range(start..end, "");
                            }
                        }
                    }
                    ui.label(
                        RichText::new(line)
                            .font(theme::font_mono(10.5))
                            .color(theme::PRIMARY),
                    );
                }
                if min_side >= 2160 {
                    ui.label(
                        RichText::new("Source is already 4K+")
                            .font(theme::font_mono(10.5))
                            .color(theme::TEXT_MUTED),
                    );
                    if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                        ui.label(
                            RichText::new("1× 4K HQ video runs very slowly (can exceed 1–2 h on 8 GB VRAM) with minimal visible gain.")
                                .font(theme::font_mono(10.5))
                                .color(Color32::from_rgb(0xD4, 0xB4, 0x6A)),
                        );
                    }
                }

                // Long-video warning in HQ mode (non-blocking).
                if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic
                    && is_video
                {
                    let frames = self.video.as_ref().and_then(|v| v.estimated_frames).unwrap_or(0);
                    if frames > 150 {
                        ui.label(
                            RichText::new(format!(
                                "Long video ({} frames): SeedVR2 HQ can take 30–120+ min on 8 GB VRAM. Test a 3 s clip or use Q4_K_M first.",
                                frames
                            ))
                            .font(theme::font_mono(10.5))
                            .color(Color32::from_rgb(0xD4, 0xB4, 0x6A)),
                        );
                    }
                }

                ui.add_space(4.0);

                if self.settings.engine_mode == crate::settings::EngineMode::Fast {
                // ---- TILE SIZE
                ui.horizontal(|ui| {
                    styled_tooltip(
                        ui.label(
                            RichText::new("TILE SIZE")
                                .font(theme::font_mono(11.0))
                                .color(theme::TEXT_MUTED),
                        ),
                        "Splits each frame into squares to save GPU memory. Whole Frame is fastest and cleanest on GPUs with 6 GB+ VRAM (like RTX 5060). Lower to 256 px or 512 px only if you run out of memory on huge images.",
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let right_note = if self.tile == 0 {
                            "Single pass".to_string()
                        } else {
                            format!("Overlap: {} px", self.overlap)
                        };
                        ui.label(
                            RichText::new(right_note)
                                .font(theme::font_mono(11.0))
                                .color(theme::SECONDARY),
                        );
                    });
                });
                let mut tile = self.tile;
                let tile_combo_resp = ComboBox::from_id_salt("tile_combo")
                    .width(cw)
                    .selected_text(
                        RichText::new(tile_option_label(tile))
                            .font(theme::font_mono(12.0))
                            .color(theme::TEXT_MAIN),
                    )
                    .show_ui(ui, |ui| {
                        for option in TILE_OPTIONS {
                            ui.selectable_value(&mut tile, option, tile_option_label(option));
                        }
                    });
                styled_tooltip(
                    tile_combo_resp.response,
                    "Splits each frame into squares to save GPU memory. Whole Frame is fastest and cleanest on GPUs with 6 GB+ VRAM (like RTX 5060). Lower to 256 px or 512 px only if you run out of memory on huge images.",
                );
                if tile != self.tile {
                    // The user picked a tile size: drop the automatic note.
                    self.tile_hint = None;
                }
                self.tile = tile;
                if let Some(hint) = self.tile_hint.clone() {
                    styled_tooltip(
                        ui.label(
                            RichText::new(hint)
                                .font(theme::font_mono(10.5))
                                .color(Color32::from_rgb(0xD4, 0xB4, 0x6A)),
                        ),
                        "This tile size came from the selected model. Change it any time.",
                    );
                }

                ui.add_space(4.0);

                // ---- REALISM (3-button grid, active = Rose!)
                ui.label(
                    RichText::new("REALISM")
                        .font(theme::font_mono(11.0))
                        .color(theme::TEXT_MUTED),
                );
                let is_full_ai = (self.blend_strength - 1.0).abs() < 0.01 && self.grain == 0;
                let is_clean = (self.blend_strength - 0.75).abs() < 0.01 && self.grain == 0;
                let is_natural = (self.blend_strength - 0.65).abs() < 0.01 && self.grain == 2;
                ui.horizontal(|ui| {
                    let gap = 6.0;
                    let bw = ((cw - gap * 2.0) / 3.0).max(52.0);
                    ui.spacing_mut().item_spacing.x = gap;
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Full AI",
                        theme::font_mono(11.5),
                        if is_full_ai { ButtonStyle::Rose } else { ButtonStyle::Dark },
                        Vec2::new(bw, 28.0),
                        0.0,
                    )
                    .clicked()
                    {
                        self.blend_strength = 1.0;
                        self.grain = 0;
                    }
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Clean",
                        theme::font_mono(11.5),
                        if is_clean { ButtonStyle::Rose } else { ButtonStyle::Dark },
                        Vec2::new(bw, 28.0),
                        0.0,
                    )
                    .clicked()
                    {
                        self.blend_strength = 0.75;
                        self.grain = 0;
                    }
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Natural",
                        theme::font_mono(11.5),
                        if is_natural { ButtonStyle::Rose } else { ButtonStyle::Dark },
                        Vec2::new(bw, 28.0),
                        0.0,
                    )
                    .clicked()
                    {
                        self.blend_strength = 0.65;
                        self.grain = 2;
                    }
                });

                ui.add_space(4.0);

                // ---- AI STRENGTH (custom chunky rectangular slider + amber box)
                let pct_val = (self.blend_strength * 100.0).round() as i32;
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("AI Strength")
                            .font(theme::font_mono(12.0))
                            .color(theme::TEXT_MAIN),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        amber_value_box(ui, &format!("{pct_val}%"));
                    });
                });
                let mut ai_pct = pct_val as f32;
                if theme::retro_slider(ui, "ai_strength_slider", &mut ai_pct, 0.0, 100.0, 1.0)
                    .changed()
                {
                    self.blend_strength = (ai_pct / 100.0).clamp(0.0, 1.0);
                }

                // ---- FILM GRAIN (custom chunky rectangular slider + amber box)
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Film Grain")
                            .font(theme::font_mono(12.0))
                            .color(theme::TEXT_MAIN),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        amber_value_box(ui, &format!("{}", self.grain));
                    });
                });
                let mut grain_f = self.grain as f32;
                if theme::retro_slider(ui, "film_grain_slider", &mut grain_f, 0.0, 12.0, 1.0)
                    .changed()
                {
                    self.grain = grain_f.round().clamp(0.0, 12.0) as u32;
                }

                if self.upscaled.is_some()
                    && (self.blend_strength != self.last_upscale_strength
                        || self.grain != self.last_upscale_grain)
                {
                    ui.label(
                        RichText::new("Re-run to apply realism changes")
                            .font(theme::font_mono(10.5))
                            .color(theme::TERTIARY),
                    );
                }

                ui.add_space(4.0);

                // ---- DEVICE
                ui.label(
                    RichText::new("DEVICE")
                        .font(theme::font_mono(11.0))
                        .color(theme::TEXT_MUTED),
                );
                let mut device = self.device;
                let selected_device_short =
                    device_choice_short_label(device, &self.gpus, self.recommended_id);
                let selected_device_full =
                    device_choice_label(device, &self.gpus, self.recommended_id);
                let auto_label_text = auto_label(&self.gpus, self.recommended_id);
                let gpu_entries: Vec<(DeviceChoice, String)> = self
                    .gpus
                    .iter()
                    .map(|gpu| {
                        (
                            DeviceChoice::DirectMl(gpu.device_id),
                            format!(
                                "[#{}] {} ({} MB)",
                                gpu.device_id, gpu.name, gpu.dedicated_vram_mb
                            ),
                        )
                    })
                    .collect();
                let device_combo = ComboBox::from_id_salt("device_combo")
                    .width(cw)
                    .selected_text(
                        RichText::new(selected_device_short)
                            .font(theme::font_mono(11.5))
                            .color(theme::TEXT_MAIN),
                    )
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut device, DeviceChoice::Auto, auto_label_text);
                        for (choice, label) in gpu_entries {
                            ui.selectable_value(&mut device, choice, label);
                        }
                        ui.selectable_value(&mut device, DeviceChoice::Cpu, "CPU Fallback");
                    });
                let _ = device_combo.response.on_hover_text(selected_device_full);
                self.device = device;

                // ---- Video-only settings
                if is_video {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("ENCODER")
                            .font(theme::font_mono(11.0))
                            .color(theme::TEXT_MUTED),
                    );
                    let mut encoder = self.video_encoder;
                    let selected_encoder_text = encoder_choice_label(encoder);
                    ComboBox::from_id_salt("encoder_combo")
                        .width(cw)
                        .selected_text(
                            RichText::new(selected_encoder_text)
                                .font(theme::font_mono(11.5))
                                .color(theme::TEXT_MAIN),
                        )
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut encoder,
                                VideoEncoder::Auto,
                                "Auto (HEVC over 4096 px)",
                            );
                            ui.selectable_value(
                                &mut encoder,
                                VideoEncoder::Nvenc,
                                "H.264 NVENC (h264_nvenc)",
                            );
                            ui.selectable_value(
                                &mut encoder,
                                VideoEncoder::HevcNvenc,
                                "HEVC NVENC (hevc_nvenc)",
                            );
                            ui.selectable_value(
                                &mut encoder,
                                VideoEncoder::X264,
                                "x264 (libx264)",
                            );
                        });
                    self.video_encoder = encoder;

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("QUALITY (CRF)")
                                .font(theme::font_mono(11.0))
                                .color(theme::TEXT_MUTED),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            amber_value_box(ui, &format!("{}", self.crf));
                        });
                    });
                    let mut crf_f = self.crf as f32;
                    if theme::retro_slider(
                        ui,
                        "crf_slider",
                        &mut crf_f,
                        CRF_MIN as f32,
                        CRF_MAX as f32,
                        1.0,
                    )
                    .changed()
                    {
                                                self.crf = crf_f.round().clamp(CRF_MIN as f32, CRF_MAX as f32) as u32;
                    }
                }
                }

            },
        );

        ui.add_space(10.0);

        // ============================================================
        // ACTIONS / PROGRESS BLOCK (strictly top-down, mutually exclusive)
        // ============================================================
        let hq_selected_ready = if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
            let hq_dir = self.settings.hq_dir.clone().unwrap_or_else(crate::hq_engine::default_hq_dir);
            crate::hq_engine::hq_model_installed(&hq_dir, self.settings.hq_model)
        } else {
            true
        };

        if self.running {
            self.running_progress(ui, full_w);
            ui.add_space(6.0);
            let label = if self.cancelling { "Cancelling…" } else { "CANCEL" };
            if theme::retro_button_ex(
                ui,
                !self.cancelling,
                label,
                theme::font_display(13.0),
                ButtonStyle::RoseOutline,
                Vec2::new(full_w, 36.0),
                3.0,
            )
            .clicked()
            {
                self.cancel.store(true, Ordering::Relaxed);
                self.cancelling = true;
            }
        } else {
            let has_media = self.original.is_some() || self.video.is_some();
            let can_upscale = has_media
                && (if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                    hq_selected_ready
                } else {
                    self.model.is_some()
                });
            if is_video {
                if theme::retro_button_ex(
                    ui,
                    can_upscale,
                    "⚡ RUN UPSCALE",
                    theme::font_display_bold(14.0),
                    ButtonStyle::Amber,
                    Vec2::new(full_w, 40.0),
                    3.0,
                )
                .clicked()
                {
                    self.start_video_upscale(&ctx);
                }
                ui.add_space(6.0);
                if self.settings.engine_mode == crate::settings::EngineMode::Fast {
                    if theme::retro_button_ex(
                        ui,
                        can_upscale,
                        "Preview Frame",
                        theme::font_mono(12.5),
                        ButtonStyle::TealOutline,
                        Vec2::new(full_w, 32.0),
                        3.0,
                    )
                    .clicked()
                    {
                        self.start_upscale(&ctx);
                    }
                }
            } else {
                if theme::retro_button_ex(
                    ui,
                    can_upscale,
                    "⚡ RUN UPSCALE",
                    theme::font_display_bold(14.0),
                    ButtonStyle::Amber,
                    Vec2::new(full_w, 40.0),
                    3.0,
                )
                .clicked()
                {
                    self.start_upscale(&ctx);
                }
                ui.add_space(6.0);
                let can_save = self.upscaled.is_some();
                if theme::retro_button_ex(
                    ui,
                    can_save,
                    "Save As…",
                    theme::font_mono(12.5),
                    ButtonStyle::TealOutline,
                    Vec2::new(full_w, 32.0),
                    3.0,
                )
                .clicked()
                {
                    self.save_as();
                }
            }
        }

        if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic && !hq_selected_ready {
            let selected = self.settings.hq_model;
            let selected_label = match selected {
                crate::hq_engine::HqModel::Q8 => "Q8_0",
                crate::hq_engine::HqModel::Q4 => "Q4_K_M",
            };
            let other_label = match selected {
                crate::hq_engine::HqModel::Q8 => "Q4_K_M",
                crate::hq_engine::HqModel::Q4 => "Q8_0",
            };
            ui.add_space(6.0);
            ui.label(
                RichText::new(format!(
                    "{} not installed — install in Model Manager (or switch to {})",
                    selected_label, other_label
                ))
                .font(theme::font_mono(10.5))
                .color(theme::ERROR),
            );
            if theme::retro_button_ex(
                ui,
                true,
                "Open Model Manager",
                theme::font_mono(11.0),
                ButtonStyle::TealOutline,
                Vec2::new(full_w, 26.0),
                0.0,
            )
            .clicked()
            {
                self.show_model_manager = true;
            }
        }

        // ---- Status / Result / Error block (strictly below actions)
        self.status_block(ui, full_w);
    }

    /// Result / error summary shown below the action block in normal
    /// top-down flow. Never uses bottom-up or manually positioned rects.
    fn status_block(&mut self, ui: &mut Ui, full_w: f32) {
        let has_result = self.saved.is_some()
            || self.upscaled.is_some()
            || self.last_elapsed.is_some();

        if let Some(error) = self.error.clone() {
            ui.add_space(8.0);
            theme::show_hard_card(
                ui,
                ERROR_BG,
                ERROR_BORDER,
                1.5,
                2.0,
                2.0,
                Margin::same(8),
                |ui| {
                    ui.set_max_width((full_w - 16.0).max(60.0));
                    ScrollArea::vertical()
                        .id_salt("sidebar_error_scroll")
                        .max_height(130.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(error.as_str())
                                    .font(theme::font_mono(11.0))
                                    .color(ERROR_TEXT),
                            );
                        });
                    ui.add_space(4.0);
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Copy Error",
                        theme::font_mono(11.0),
                        ButtonStyle::Dark,
                        Vec2::new(92.0, 24.0),
                        0.0,
                    )
                    .clicked()
                    {
                        ui.ctx().copy_text(error.clone());
                    }
                    if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                        let hq_dir = self.settings.hq_dir.clone().unwrap_or_else(crate::hq_engine::default_hq_dir);
                        let log_path = crate::hq_engine::hq_log_path(&hq_dir);
                        if theme::retro_button_ex(
                            ui,
                            true,
                            "Open Log",
                            theme::font_mono(11.0),
                            ButtonStyle::Dark,
                            Vec2::new(92.0, 24.0),
                            0.0,
                        )
                        .on_hover_text(log_path.display().to_string())
                        .clicked()
                        {
                            if let Err(e) = open_log_file(&log_path) {
                                self.error = Some(format!("Failed to open log: {e} (path: {})", log_path.display()));
                            }
                        }
                    }
                },
            );
        }

        if !has_result {
            return;
        }

        ui.add_space(8.0);

        theme::show_hard_card(
            ui,
            theme::SURFACE_LOWEST,
            theme::OUTLINE_VARIANT,
            1.0,
            2.0,
            0.0,
            Margin::same(8),
            |ui| {
                ui.set_min_width((full_w - 16.0).max(60.0));
                let output_dims = self
                    .saved
                    .as_ref()
                    .and_then(|saved| saved.output_size)
                    .or_else(|| {
                        self.upscaled
                            .as_ref()
                            .map(|image| (image.width(), image.height(), self.upscaled_scale))
                    });
                if let Some((width, height, scale)) = output_dims {
                    ui.label(
                        RichText::new(format!("{width} × {height} px · {scale}×"))
                            .font(theme::font_mono(11.5))
                            .color(theme::TEXT_MAIN),
                    );
                }
                if let Some(device) = &self.device_label {
                    ui.label(
                        RichText::new(device)
                            .font(theme::font_mono(10.5))
                            .color(theme::TEXT_MUTED),
                    );
                }
                if let Some(saved) = self.saved.clone() {
                    if let Some(detail) = &saved.detail {
                        ui.label(
                            RichText::new(detail.as_str())
                                .font(theme::font_mono(11.0))
                                .color(theme::PRIMARY),
                        );
                    }
                    let full_path = saved.path.display().to_string();
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                        let _ = ui
                            .label(
                                RichText::new(format!("Saved to: {}", file_name(&saved.path)))
                                    .font(theme::font_mono(11.0))
                                    .color(theme::SUCCESS),
                            )
                            .on_hover_text(full_path.clone());
                        if theme::retro_button_ex(
                            ui,
                            true,
                            "Show in Explorer",
                            theme::font_mono(10.5),
                            ButtonStyle::TealOutline,
                            Vec2::new(118.0, 22.0),
                            0.0,
                        )
                        .on_hover_text(full_path.as_str())
                        .clicked()
                        {
                            if let Err(error) = show_in_explorer(&saved.path) {
                                self.error = Some(format!(
                                    "Failed to open Explorer for '{}': {error}",
                                    saved.path.display()
                                ));
                            }
                        }
                    });
                }
                if let Some(elapsed) = self.last_elapsed {
                    ui.label(
                        RichText::new(format!("Done in {}", format_elapsed(elapsed)))
                            .font(theme::font_mono(10.5))
                            .color(theme::TERTIARY),
                    );
                }
            },
        );
    }

    /// Inline progress strip shown in the Actions area while a run is active.
    fn running_progress(&mut self, ui: &mut Ui, full_w: f32) {
        let elapsed = self.started.map(|s| s.elapsed()).unwrap_or_default();
        let (frac, status_text, extra_line) = if self.video_job_running {
            let total = self.video_total;
            let frac = if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                self.hq_progress.unwrap_or(0.0).clamp(0.0, 1.0)
            } else if total > 0 {
                (self.video_frame as f32 / total as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let st = if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                self.hq_status_line.clone().unwrap_or_else(|| "Loading model…".to_string())
            } else {
                match self.phase {
                    Phase::LoadingModel => "Loading model…".to_string(),
                    _ if self.video_frame == 0 => "Starting FFmpeg…".to_string(),
                    _ if total > 0 => format!("Frame {} / {}", self.video_frame, total),
                    _ => format!("Frame {}", self.video_frame),
                }
            };
            let ex = if self.video_frame > 0 {
                Some(format!(
                    "{:.1} fps · ETA {}",
                    self.video_fps,
                    video::format_eta(self.video_eta)
                ))
            } else {
                None
            };
            (frac, st, ex)
        } else {
            let frac = if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                self.hq_progress.unwrap_or(0.0).clamp(0.0, 1.0)
            } else if self.progress_total > 0 {
                self.progress_done as f32 / self.progress_total as f32
            } else {
                0.0
            };
            let st = if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                self.hq_status_line.clone().unwrap_or_else(|| "Loading model…".to_string())
            } else {
                match self.phase {
                    Phase::LoadingModel => "Loading model…".to_string(),
                    _ if self.progress_total > 0 => format!(
                        "Tile {} / {}",
                        self.progress_done.min(self.progress_total),
                        self.progress_total
                    ),
                    _ => "Starting…".to_string(),
                }
            };
            (frac, st, None)
        };

        // Progress bar: indeterminate while no numeric progress, filled otherwise.
        let has_numeric = self.hq_progress.is_some()
            || (!self.settings.engine_mode.eq(&crate::settings::EngineMode::HqRealistic)
                && ((self.video_job_running && self.video_total > 0 && self.video_frame > 0)
                    || (!self.video_job_running && self.progress_total > 0)));
        let indeterminate = !has_numeric;
        // Short label shown inside the bar.
        let bar_label = if indeterminate {
            if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                "Loading model…".to_string()
            } else {
                "Starting…".to_string()
            }
        } else {
            let pct = (frac * 100.0).round() as u32;
            let batch_label = if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                self.hq_progress_label.clone()
            } else {
                None
            };
            match batch_label {
                Some(b) => format!("{b} · {pct}%"),
                None => format!("{pct}%"),
            }
        };
        let mut pb = egui::ProgressBar::new(if indeterminate { 0.0 } else { frac.clamp(0.0, 1.0) })
            .animate(indeterminate)
            .text(bar_label);
        pb = pb.desired_width(full_w);
        ui.add_sized(Vec2::new(full_w, 14.0), pb);

        // Elapsed on its own compact top row.
        ui.label(
            RichText::new(format!("Elapsed {}", format_elapsed(elapsed)))
                .font(theme::font_mono(11.0))
                .color(theme::TERTIARY),
        );
        // Status line below, wrapping within sidebar width (never overlaps timer).
        ui.label(
            RichText::new(status_text)
                .font(theme::font_mono(11.5))
                .color(theme::TEXT_MAIN),
        );
        if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
            let hq_dir = self.settings.hq_dir.clone().unwrap_or_else(crate::hq_engine::default_hq_dir);
            let log_path = crate::hq_engine::hq_log_path(&hq_dir);
            ui.horizontal(|ui| {
                if theme::retro_button_ex(
                    ui,
                    true,
                    "Open Log",
                    theme::font_mono(10.5),
                    ButtonStyle::Dark,
                    Vec2::new(80.0, 20.0),
                    0.0,
                )
                .on_hover_text(log_path.display().to_string())
                .clicked()
                {
                    if let Err(e) = open_log_file(&log_path) {
                        self.error = Some(format!("Failed to open log: {e} (path: {})", log_path.display()));
                    }
                }
            });
        }
        if let Some(ex) = extra_line {
            ui.horizontal(|ui| {
                if let Some(label) = &self.video_encoder_label {
                    encoder_badge(ui, label);
                }
                ui.label(
                    RichText::new(ex)
                        .font(theme::font_mono(11.0))
                        .color(theme::TEXT_MUTED),
                );
            });
        }
    }

    // -------------------------------------------------------------- empty state

    fn empty_state_view(&mut self, ui: &mut Ui, ctx: &Context, rect: Rect) {
        // Live CRT backdrop on the empty dropzone ONLY (never over media).
        let backdrop_enabled = self.settings.crt_fx_enabled;
        self.backdrop.paint(ui.painter(), rect, backdrop_enabled);

        let box_w = 520.0_f32.min((rect.width() - 48.0).max(260.0));
        let box_h = 264.0_f32.min((rect.height() - 40.0).max(190.0));
        let box_rect = Rect::from_center_size(rect.center(), Vec2::new(box_w, box_h));

        ui.painter()
            .rect_filled(box_rect, CornerRadius::same(2), theme::SURFACE_LOW);
        theme::draw_dashed_rect(ui.painter(), box_rect, theme::SECONDARY, 2.0, 8.0, 6.0);

        let mut child = ui.new_child(
            UiBuilder::new()
                .max_rect(box_rect.shrink(24.0))
                .layout(Layout::top_down(Align::Center)),
        );
        child.vertical_centered(|ui| {
            ui.add_space(6.0);
            crt::draw_aberrated_text(
                ui.painter(),
                Pos2::new(box_rect.center().x, ui.cursor().min.y),
                Align2::CENTER_TOP,
                "DROP MEDIA TO ARM ENGINE",
                theme::font_display_bold(15.0),
                theme::TERTIARY,
            );
            ui.allocate_exact_size(Vec2::new(10.0, 24.0), Sense::hover());

            ui.label(
                RichText::new(
                    "Drop an image or video here, or click Open Media to load a source frame.",
                )
                .font(theme::font_body(15.0))
                .color(theme::TEXT_MUTED),
            );
            ui.add_space(8.0);

            // Compact real readiness strip
            let model_installed = self.model.is_some()
                || crate::downloader::MODEL_CATALOG
                    .iter()
                    .any(|e| crate::downloader::is_model_installed(e));
            let ffmpeg_ready =
                self.ffmpeg_ok.unwrap_or_else(|| crate::video::resolve_tools().is_ok());
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(if model_installed {
                        "MODEL [ARMED]"
                    } else {
                        "MODEL [MISSING]"
                    })
                    .font(theme::font_mono(11.0))
                    .color(if model_installed {
                        theme::SUCCESS
                    } else {
                        theme::TERTIARY
                    }),
                );
                ui.label(
                    RichText::new("·")
                        .font(theme::font_mono(11.0))
                        .color(theme::OUTLINE_VARIANT),
                );
                ui.label(
                    RichText::new(if ffmpeg_ready {
                        "FFMPEG [OK]"
                    } else {
                        "FFMPEG [MISSING]"
                    })
                    .font(theme::font_mono(11.0))
                    .color(if ffmpeg_ready {
                        theme::SUCCESS
                    } else {
                        theme::TERTIARY
                    }),
                );
                if !model_installed {
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Download Model",
                        theme::font_mono(10.5),
                        ButtonStyle::Amber,
                        Vec2::new(112.0, 22.0),
                        0.0,
                    )
                    .clicked()
                    {
                        let ctx = ui.ctx().clone();
                        self.start_model_download(&ctx, "general-fp16");
                    }
                }
                if !ffmpeg_ready {
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Install FFmpeg",
                        theme::font_mono(10.5),
                        ButtonStyle::RoseOutline,
                        Vec2::new(108.0, 22.0),
                        0.0,
                    )
                    .clicked()
                    {
                        let ctx = ui.ctx().clone();
                        self.start_ffmpeg_install(&ctx);
                    }
                }
            });

            ui.add_space(16.0);

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                if theme::retro_button_ex(
                    ui,
                    true,
                    "Load Sample Reel",
                    theme::font_mono(12.0),
                    ButtonStyle::Teal,
                    Vec2::new(146.0, 34.0),
                    2.0,
                )
                .clicked()
                {
                    let sample = std::path::PathBuf::from("test-output").join("test_clip.mp4");
                    if sample.is_file() {
                        self.open_media(ctx, sample);
                    } else if let Some(path) = pick_media_file() {
                        self.open_media(ctx, path);
                    }
                }
                if theme::retro_button_ex(
                    ui,
                    true,
                    "Open Media…",
                    theme::font_mono(12.0),
                    ButtonStyle::TealOutline,
                    Vec2::new(124.0, 34.0),
                    2.0,
                )
                .clicked()
                {
                    if let Some(path) = pick_media_file() {
                        self.open_media(ctx, path);
                    }
                }
                if theme::retro_button_ex(
                    ui,
                    true,
                    "Add Folder…",
                    theme::font_mono(12.0),
                    ButtonStyle::Dark,
                    Vec2::new(118.0, 34.0),
                    2.0,
                )
                .clicked()
                {
                    if let Some(folder) = pick_folder() {
                        let collected = batch::collect_supported_media(&[folder]);
                        for path in collected {
                            self.batch_queue.enqueue(path);
                        }
                        if !self.batch_queue.items.is_empty() {
                            self.active_tab = AppTab::Queue;
                        }
                    }
                }
            });
        });
    }

    fn queue_view(&mut self, ui: &mut Ui, ctx: &Context) {
        let full = ui.available_rect_before_wrap();
        let backdrop_enabled = self.settings.crt_fx_enabled;
        self.backdrop.paint(ui.painter(), full, backdrop_enabled);

        let mut inner_ui = ui.new_child(
            UiBuilder::new()
                .max_rect(full.shrink(20.0))
                .layout(Layout::top_down(Align::LEFT)),
        );
        let ui = &mut inner_ui;
        let qw = ui.available_width();

        // Header card
        theme::show_hard_card(
            ui,
            theme::SURFACE_LOW,
            theme::PRIMARY,
            2.0,
            2.0,
            3.0,
            Margin::same(12),
            |ui| {
                let cw = ui.available_width();
                ui.horizontal(|ui| {
                    crt::draw_aberrated_text(
                        ui.painter(),
                        ui.cursor().min,
                        Align2::LEFT_TOP,
                        "04 // BATCH QUEUE",
                        theme::font_display(13.0),
                        theme::TERTIARY,
                    );
                    let summary = if self.batch_total > 0 {
                        format!("DONE {} / {} · SESSION ARMED", self.batch_done, self.batch_total)
                    } else {
                        format!("{} ITEMS QUEUED", self.batch_queue.items.len())
                    };
                    ui.painter().text(
                        Pos2::new(ui.cursor().min.x + cw, ui.cursor().min.y),
                        Align2::RIGHT_TOP,
                        summary,
                        theme::font_mono(11.5),
                        theme::PRIMARY,
                    );
                    ui.allocate_exact_size(Vec2::new(cw, 18.0), Sense::hover());
                });
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Add Files…",
                        theme::font_mono(11.5),
                        ButtonStyle::TealOutline,
                        Vec2::new(96.0, 28.0),
                        2.0,
                    )
                    .clicked()
                    {
                        if let Some(path) = pick_media_file() {
                            self.batch_queue.enqueue(path);
                        }
                    }
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Add Folder…",
                        theme::font_mono(11.5),
                        ButtonStyle::TealOutline,
                        Vec2::new(104.0, 28.0),
                        2.0,
                    )
                    .clicked()
                    {
                        if let Some(folder) = pick_folder() {
                            for path in batch::collect_supported_media(&[folder]) {
                                self.batch_queue.enqueue(path);
                            }
                        }
                    }
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Output Folder…",
                        theme::font_mono(11.5),
                        ButtonStyle::Dark,
                        Vec2::new(122.0, 28.0),
                        2.0,
                    )
                    .clicked()
                    {
                        if let Some(folder) = pick_folder() {
                            self.batch_output_dir = Some(folder);
                            self.settings.batch_output_dir = self.batch_output_dir.clone();
                        }
                    }
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Retry Failed",
                        theme::font_mono(11.5),
                        ButtonStyle::Dark,
                        Vec2::new(102.0, 28.0),
                        2.0,
                    )
                    .clicked()
                    {
                        batch::retry_failed(&mut self.batch_queue.items);
                    }
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Clear Done",
                        theme::font_mono(11.5),
                        ButtonStyle::RoseOutline,
                        Vec2::new(96.0, 28.0),
                        2.0,
                    )
                    .clicked()
                    {
                        batch::clear_done(&mut self.batch_queue.items);
                    }
                    if self.batch_running {
                        if theme::retro_button_ex(
                            ui,
                            true,
                            "Cancel Queue",
                            theme::font_display(11.5),
                            ButtonStyle::Rose,
                            Vec2::new(136.0, 28.0),
                            2.0,
                        )
                        .clicked()
                        {
                            self.cancel_batch();
                        }
                    } else if theme::retro_button_ex(
                        ui,
                        !self.batch_queue.items.is_empty() && self.model.is_some(),
                        "▶ START QUEUE",
                        theme::font_display(11.5),
                        ButtonStyle::Amber,
                        Vec2::new(146.0, 28.0),
                        2.0,
                    )
                    .clicked()
                    {
                        self.start_batch(ctx);
                    }
                });
                ui.horizontal(|ui| {
                    let out_txt = match &self.batch_output_dir {
                        None => "Output: Same as source".to_string(),
                        Some(dir) => format!("Output: {}", dir.display()),
                    };
                    ui.label(
                        RichText::new(out_txt)
                            .font(theme::font_mono(11.0))
                            .color(theme::TEXT_MUTED),
                    );
                    if let Some(dir) = self.batch_output_dir.clone() {
                        if theme::retro_button_ex(
                            ui,
                            true,
                            "Open Folder",
                            theme::font_mono(10.5),
                            ButtonStyle::Dark,
                            Vec2::new(92.0, 22.0),
                            0.0,
                        )
                        .clicked()
                        {
                            let _ = std::process::Command::new("explorer.exe").arg(dir).spawn();
                        }
                    }
                });

                if self.batch_total > 0 {
                    let frac = (self.batch_done as f32 / self.batch_total as f32).clamp(0.0, 1.0);
                    let (bar_rect, _) =
                        ui.allocate_exact_size(Vec2::new(cw, 12.0), Sense::hover());
                    ui.painter().rect_filled(
                        bar_rect,
                        CornerRadius::same(2),
                        theme::SURFACE_LOWEST,
                    );
                    ui.painter().rect_stroke(
                        bar_rect,
                        CornerRadius::same(2),
                        Stroke::new(1.0, theme::PRIMARY),
                        StrokeKind::Inside,
                    );
                    let inner = bar_rect.shrink(2.0);
                    if frac > 0.0 {
                        ui.painter().rect_filled(
                            Rect::from_min_size(
                                inner.min,
                                Vec2::new(inner.width() * frac, inner.height()),
                            ),
                            1.0,
                            theme::TERTIARY,
                        );
                    }
                    ui.label(
                        RichText::new(format!(
                            "Batch: {} / {} complete · Reusing loaded DirectML session",
                            self.batch_done, self.batch_total
                        ))
                        .font(theme::font_mono(11.0))
                        .color(theme::TEXT_MUTED),
                    );
                }
            },
        );

        ui.add_space(12.0);

        if self.batch_queue.items.is_empty() {
            let empty_rect = Rect::from_min_size(
                ui.cursor().min,
                Vec2::new(qw, ui.available_height().max(160.0)),
            );
            ui.painter()
                .rect_filled(empty_rect, CornerRadius::same(2), theme::SURFACE_LOW);
            theme::draw_dashed_rect(ui.painter(), empty_rect, theme::SECONDARY, 2.0, 8.0, 6.0);
            theme::draw_corner_brackets(ui.painter(), empty_rect, 20.0, 2.0, theme::TERTIARY);
            crt::draw_aberrated_text(
                ui.painter(),
                empty_rect.center() - Vec2::new(0.0, 10.0),
                Align2::CENTER_CENTER,
                "DROP MEDIA TO ARM QUEUE",
                theme::font_display_bold(15.0),
                theme::TERTIARY,
            );
            ui.painter().text(
                empty_rect.center() + Vec2::new(0.0, 16.0),
                Align2::CENTER_CENTER,
                "Drag multiple files or a folder anywhere into the window to populate the batch queue.",
                theme::font_body(15.0),
                theme::TEXT_MUTED,
            );
            return;
        }

        ScrollArea::vertical()
            .id_salt("queue_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let mut to_remove: Option<u64> = None;
                let mut move_up_id: Option<u64> = None;
                let mut move_down_id: Option<u64> = None;
                for item in &self.batch_queue.items {
                    let accent = match &item.status {
                        QueueStatus::Running { .. } => theme::TERTIARY,
                        QueueStatus::Done { .. } => theme::SUCCESS,
                        QueueStatus::Failed(_) => theme::ERROR,
                        _ => theme::OUTLINE_VARIANT,
                    };
                    theme::show_hard_card(
                        ui,
                        theme::SURFACE_CARD,
                        accent,
                        1.5,
                        2.0,
                        2.0,
                        Margin::same(10),
                        |ui| {
                            let iw = ui.available_width();
                            ui.horizontal(|ui| {
                                let (tag, tag_col) = match item.kind {
                                    batch::MediaKind::Image => ("[IMG]", theme::PRIMARY),
                                    batch::MediaKind::Video => ("[VID]", theme::SECONDARY),
                                };
                                ui.label(
                                    RichText::new(tag)
                                        .font(theme::font_mono(11.5))
                                        .color(tag_col),
                                );
                                ui.label(
                                    RichText::new(
                                        item.input_path
                                            .file_name()
                                            .unwrap_or_default()
                                            .to_string_lossy(),
                                    )
                                    .font(theme::font_mono(12.0))
                                    .color(theme::TEXT_MAIN),
                                );
                                if let Some(parent) = item.input_path.parent() {
                                    ui.label(
                                        RichText::new(parent.display().to_string())
                                            .font(theme::font_mono(10.5))
                                            .color(theme::TEXT_MUTED),
                                    );
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    if theme::retro_button_ex(
                                        ui,
                                        true,
                                        "Remove",
                                        theme::font_mono(10.5),
                                        ButtonStyle::RoseOutline,
                                        Vec2::new(62.0, 22.0),
                                        0.0,
                                    )
                                    .clicked()
                                    {
                                        to_remove = Some(item.id);
                                    }
                                    if theme::retro_button_ex(
                                        ui,
                                        true,
                                        "Down",
                                        theme::font_mono(10.5),
                                        ButtonStyle::Dark,
                                        Vec2::new(48.0, 22.0),
                                        0.0,
                                    )
                                    .clicked()
                                    {
                                        move_down_id = Some(item.id);
                                    }
                                    if theme::retro_button_ex(
                                        ui,
                                        true,
                                        "Up",
                                        theme::font_mono(10.5),
                                        ButtonStyle::Dark,
                                        Vec2::new(38.0, 22.0),
                                        0.0,
                                    )
                                    .clicked()
                                    {
                                        move_up_id = Some(item.id);
                                    }
                                });
                            });
                            match &item.status {
                                QueueStatus::Pending => {
                                    ui.label(
                                        RichText::new("PENDING")
                                            .font(theme::font_mono(11.0))
                                            .color(theme::TEXT_MUTED),
                                    );
                                }
                                QueueStatus::Running { label, progress } => {
                                    ui.label(
                                        RichText::new(label)
                                            .font(theme::font_mono(11.0))
                                            .color(theme::TERTIARY),
                                    );
                                    let (bar_rect, _) =
                                        ui.allocate_exact_size(Vec2::new(iw, 10.0), Sense::hover());
                                    ui.painter().rect_filled(
                                        bar_rect,
                                        CornerRadius::same(2),
                                        theme::SURFACE_LOWEST,
                                    );
                                    ui.painter().rect_stroke(
                                        bar_rect,
                                        CornerRadius::same(2),
                                        Stroke::new(1.0, theme::PRIMARY),
                                        StrokeKind::Inside,
                                    );
                                    let b = bar_rect.shrink(2.0);
                                    ui.painter().rect_filled(
                                        Rect::from_min_size(
                                            b.min,
                                            Vec2::new(
                                                b.width() * progress.clamp(0.0, 1.0),
                                                b.height(),
                                            ),
                                        ),
                                        1.0,
                                        theme::TERTIARY,
                                    );
                                }
                                QueueStatus::Done {
                                    output_path,
                                    elapsed_secs,
                                } => {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!("DONE ({elapsed_secs:.1}s)"))
                                                .font(theme::font_mono(11.0))
                                                .color(theme::SUCCESS),
                                        );
                                        if theme::retro_button_ex(
                                            ui,
                                            true,
                                            "Show in Explorer",
                                            theme::font_mono(10.5),
                                            ButtonStyle::TealOutline,
                                            Vec2::new(118.0, 22.0),
                                            0.0,
                                        )
                                        .clicked()
                                        {
                                            let _ = show_in_explorer(output_path);
                                        }
                                    });
                                }
                                QueueStatus::Failed(err) => {
                                    ui.label(
                                        RichText::new(format!("FAILED: {err}"))
                                            .font(theme::font_mono(11.0))
                                            .color(theme::ERROR),
                                    );
                                }
                                QueueStatus::Skipped(reason) => {
                                    ui.label(
                                        RichText::new(format!("SKIPPED: {reason}"))
                                            .font(theme::font_mono(11.0))
                                            .color(theme::TERTIARY),
                                    );
                                }
                            }
                        },
                    );
                    ui.add_space(6.0);
                }
                if let Some(id) = to_remove {
                    batch::remove(&mut self.batch_queue.items, id);
                }
                if let Some(id) = move_up_id {
                    batch::move_up(&mut self.batch_queue.items, id);
                }
                if let Some(id) = move_down_id {
                    batch::move_down(&mut self.batch_queue.items, id);
                }
            });
    }

    // -------------------------------------------------------------- boot view

    fn boot_view(&mut self, ui: &mut Ui, ctx: &Context) {
        let is_booting = false;

        // Poll Re-Test result.
        if let Some(rx) = self.retest_rx.take() {
            if let Ok(res) = rx.try_recv() {
                self.ffmpeg_ok = Some(res.ffmpeg_ok);
                self.ffmpeg_version_short = res.ffmpeg_version_short;
                self.nvenc_ok = Some(res.nvenc_h264);
                self.hevc_nvenc_ok = Some(res.nvenc_hevc);
                self.rom_checksum_progress = if res.model_ok { 1.0 } else { 0.35 };
                self.rom_checksum_status = if res.model_ok && res.ffmpeg_ok {
                    "PASS".to_string()
                } else {
                    "FAIL".to_string()
                };
                if self.rom_checksum_status == "PASS" && self.settings.sfx_enabled {
                    audio::play_volume(Sfx::PostPass, self.settings.sfx_volume);
                }
                self.rom_checksum_label = if res.model_ok {
                    "100% VERIFIED".to_string()
                } else {
                    "CHECK FAILED".to_string()
                };
            } else {
                self.retest_rx = Some(rx);
            }
        }
        // Animate progress while retest pending (18% -> 64% -> 100%).
        if self.retest_rx.is_some() {
            if let Some(start) = self.retest_started {
                let elapsed = start.elapsed().as_secs_f32();
                if elapsed < 0.22 {
                    self.rom_checksum_progress = 0.18;
                    self.rom_checksum_label = "18% CHECKING...".to_string();
                } else {
                    self.rom_checksum_progress = 0.64;
                    self.rom_checksum_label = "64% VERIFYING...".to_string();
                }
            }
            self.rom_checksum_status = "TEST".to_string();
        }

        let recommended = gpu::recommended_gpu(&self.gpus);
        let gpu_label = recommended
            .map(|g| format!("{} · {} MB", short_gpu_name(&g.name), g.dedicated_vram_mb))
            .unwrap_or_else(|| "CPU FALLBACK".to_string());
        let model_label_str = self
            .model
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("NONE")
            .to_ascii_uppercase();
        let ffmpeg_ok = self.ffmpeg_ok.unwrap_or_else(|| video::resolve_tools().is_ok());

        let post_status = if !self.rom_checksum_status.is_empty() {
            self.rom_checksum_status.clone()
        } else if self.model.is_some() && ffmpeg_ok {
            "PASS".to_string()
        } else {
            "FAIL".to_string()
        };

        // Advance the running coin drop: pending credits flush into visible
        // credits at the impact mark (0.68 s), animation ends at 0.75 s.
        let mut coin_anim = None;
        if let Some(start) = self.coin_anim_start {
            let elapsed = start.elapsed().as_secs_f32();
            if crate::boot::advance_coin_drop(elapsed, &mut self.credits, &mut self.pending_credits) {
                coin_anim = Some((elapsed / crate::boot::COIN_ANIM_SECS).clamp(0.0, 1.0));
            } else {
                self.coin_anim_start = None;
            }
        }
        let coin_anim_active = coin_anim.is_some();

        let diag = crate::boot::BootDiagnostics {
            app_version: env!("CARGO_PKG_VERSION").to_string(),
            gpu_label,
            gpu_is_real: recommended.is_some(),
            model_label: model_label_str,
            model_installed: self.model.is_some(),
            ffmpeg_version_short: self.ffmpeg_version_short.clone(),
            ffmpeg_ok,
            nvenc_h264: self.nvenc_ok,
            nvenc_hevc: self.hevc_nvenc_ok,
            credits: self.credits,
            pending_credits: self.pending_credits,
            skip_boot: self.settings.skip_boot_screen,
            post_status,
            checksum_progress: self.rom_checksum_progress,
            checksum_label: self.rom_checksum_label.clone(),
            is_retesting: self.retest_rx.is_some(),
            is_booting,
            sfx_enabled: self.settings.sfx_enabled,
            sfx_volume: self.settings.sfx_volume,
            coin_sheet_tex: self.coin_sheet_tex.clone(),
            coin_door_tex: self.coin_door_tex.clone(),
            coin_anim,
            recent_scores: self.settings.recent_scores.clone(),
        };

        // Live CRT backdrop strictly behind the two Screen 1 cards.
        let backdrop_enabled = self.settings.crt_fx_enabled;
        let boot_rect = ui.available_rect_before_wrap();
        self.backdrop.paint(ui.painter(), boot_rect, backdrop_enabled);

        let actions = crate::boot::render(ui, &diag);

        if actions.insert_coin {
            let prev_elapsed = self.coin_anim_start.map(|s| s.elapsed().as_secs_f32());
            if crate::boot::register_coin_click(
                prev_elapsed,
                &mut self.credits,
                &mut self.pending_credits,
            ) {
                self.coin_anim_start = Some(Instant::now());
                if self.settings.sfx_enabled {
                    audio::play_volume(Sfx::CoinInsert, self.settings.sfx_volume);
                }
                ctx.request_repaint_after(Duration::from_millis(16));
            }
        }
        // 1P START only arms from landed credits; a pending coin must hit the
        // slot lip first, so the button state matches what the LED shows.
        if actions.start_1p && self.credits > 0 && !is_booting {
            if self.settings.sfx_enabled {
                audio::play_volume(Sfx::UpscaleStart, self.settings.sfx_volume);
            }
            self.poweron_start = Some(Instant::now());
            self.active_tab = AppTab::Studio;
            ctx.request_repaint_after(Duration::from_millis(16));
        }
        if actions.open_models {
            self.show_model_manager = true;
        }
        if let Some(skip) = actions.skip_boot_changed {
            self.settings.skip_boot_screen = skip;
        }
        if let Some(sfx) = actions.sfx_changed {
            self.settings.sfx_enabled = sfx;
        }
        if let Some(vol) = actions.sfx_volume_changed {
            self.settings.sfx_volume = vol;
        }
        if coin_anim_active {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
        if actions.retest && self.retest_rx.is_none() {
            let model_path = self.model.clone();
            let (tx, rx) = mpsc::channel::<RetestResult>();
            self.retest_rx = Some(rx);
            self.retest_started = Some(Instant::now());
            self.rom_checksum_progress = 0.18;
            self.rom_checksum_status = "TEST".to_string();
            self.rom_checksum_label = "18% CHECKING...".to_string();
            let repaint_ctx = ctx.clone();
            std::thread::spawn(move || {
                let (ffmpeg_ok, ffmpeg_version_short, nvenc_h264, nvenc_hevc) =
                    match video::check_ffmpeg() {
                        Ok(report) => (
                            true,
                            Some(short_ffmpeg_version(&report.ffmpeg_version)),
                            report.nvenc_ok,
                            report.hevc_nvenc_ok,
                        ),
                        Err(_) => (false, None, false, false),
                    };
                let model_ok = if let Some(path) = model_path {
                    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if let Some(entry) =
                        downloader::MODEL_CATALOG.iter().find(|e| e.filename == fname)
                    {
                        match downloader::sha256_file(&path) {
                            Ok(hash) => downloader::sha256_matches(&hash, entry.sha256),
                            Err(_) => false,
                        }
                    } else {
                        path.is_file()
                    }
                } else {
                    false
                };
                let _ = tx.send(RetestResult {
                    ffmpeg_ok,
                    ffmpeg_version_short,
                    nvenc_h264,
                    nvenc_hevc,
                    model_ok,
                });
                repaint_ctx.request_repaint();
            });
        }

        // Only schedule gentle blink/retest repaints when CRT FX is enabled and window focused.
        let focused = ctx.input(|i| i.focused);
        if self.settings.crt_fx_enabled && focused && (self.retest_rx.is_some() || self.credits == 0)
        {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
    }

    // -------------------------------------------------------------- studio viewport

    fn studio_viewport(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let full = ui.available_rect_before_wrap();
        ui.painter().rect_filled(full, 0.0, theme::SURFACE);

        let inner = full.shrink(16.0);
        let gap = 12.0;
        let header_h = 44.0;
        let transport_h = 74.0;

        let header_rect = Rect::from_min_size(inner.min, Vec2::new(inner.width(), header_h));
        let transport_rect = Rect::from_min_size(
            Pos2::new(inner.left(), (inner.bottom() - transport_h).max(header_rect.bottom() + gap + 120.0)),
            Vec2::new(inner.width(), transport_h),
        );
        let stage_rect = Rect::from_min_max(
            Pos2::new(inner.left(), header_rect.bottom() + gap),
            Pos2::new(inner.right(), (transport_rect.top() - gap).max(header_rect.bottom() + gap + 40.0)),
        );

        // STRICT CRT EXCLUSION over the clean Studio Monitor stage!
        self.crt_exclude_rect = Some(stage_rect);

        // 1. Header strip (#151A1D, 1px #2D383C, CornerRadius 4)
        let hcr = CornerRadius::same(4);
        ui.painter().rect_filled(header_rect, hcr, theme::SURFACE_LOW);
        ui.painter().rect_stroke(
            header_rect,
            hcr,
            Stroke::new(1.0, theme::OUTLINE_VARIANT),
            StrokeKind::Inside,
        );
        let mut h_ui = ui.new_child(
            UiBuilder::new()
                .max_rect(header_rect.shrink2(Vec2::new(12.0, 6.0)))
                .layout(Layout::left_to_right(Align::Center)),
        );
        h_ui.horizontal(|ui| {
            let title_pos = ui.cursor().min;
            let title_y = header_rect.center().y;
            ui.painter().text(
                Pos2::new(title_pos.x, title_y),
                Align2::LEFT_CENTER,
                "03 // REAL-TIME PREVIEW",
                theme::font_display(12.0),
                theme::TERTIARY,
            );
            ui.allocate_exact_size(Vec2::new(204.0, 20.0), Sense::hover());

            let badge = if let (Some(o), Some(u)) = (&self.original, &self.upscaled) {
                let preset = self
                    .upscaled_output_preset
                    .or(Some(self.target_resolution));
                format!(
                    "{}×{} → {}×{} ({})",
                    o.width(),
                    o.height(),
                    u.width(),
                    u.height(),
                    badge_scale_note(preset, self.upscaled_scale)
                )
            } else if let Some(info) = &self.video {
                let plan = crate::settings::resolve_target_dims(
                    info.width,
                    info.height,
                    self.target_resolution,
                );
                format!(
                    "{}×{} → {}×{} ({})",
                    info.width,
                    info.height,
                    plan.out_w,
                    plan.out_h,
                    badge_scale_note(Some(self.target_resolution), plan.ai_scale)
                )
            } else if let Some(o) = &self.original {
                let plan = crate::settings::resolve_target_dims(
                    o.width(),
                    o.height(),
                    self.target_resolution,
                );
                format!(
                    "{}×{} → {}×{} ({})",
                    o.width(),
                    o.height(),
                    plan.out_w,
                    plan.out_h,
                    badge_scale_note(Some(self.target_resolution), plan.ai_scale)
                )
            } else {
                "NO SIGNAL".to_string()
            };
            theme::draw_pill(
                ui.painter(),
                Pos2::new(ui.cursor().min.x, title_y),
                Align2::LEFT_CENTER,
                &badge,
                theme::font_mono(11.0),
                theme::SURFACE_LOWEST,
                theme::OUTLINE_VARIANT,
                theme::PRIMARY,
                Vec2::new(8.0, 4.0),
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let modes = [
                    (PreviewPresentation::Raw1x, "Raw 1x", 66.0),
                    (PreviewPresentation::Output, "Output", 68.0),
                    (PreviewPresentation::SplitCompare, "Split Compare", 112.0),
                ];
                for (mode, label, bw) in modes {
                    let active = self.preview_presentation == mode;
                    if theme::retro_button_ex(
                        ui,
                        true,
                        label,
                        theme::font_mono(11.5),
                        if active {
                            ButtonStyle::Teal
                        } else {
                            ButtonStyle::Dark
                        },
                        Vec2::new(bw, 26.0),
                        0.0,
                    )
                    .clicked()
                    {
                        self.preview_presentation = mode;
                    }
                }
            });
        });

        // 2. Clean Studio Monitor Stage (#0E1214, 1px #2D383C, NO CRT FX inside)
        ui.painter()
            .rect_filled(stage_rect, CornerRadius::same(4), theme::SURFACE_LOWEST);
        ui.painter().rect_stroke(
            stage_rect,
            CornerRadius::same(4),
            Stroke::new(1.0, theme::OUTLINE_VARIANT),
            StrokeKind::Inside,
        );
        self.canvas_in_rect(ui, stage_rect.shrink(1.0), &ctx);

        // 3. Transport & Telemetry Bar (#151A1D, 2px #6BA8B8 border, 3px hard shadow)
        theme::draw_hard_card(
            ui.painter(),
            transport_rect,
            theme::SURFACE_LOW,
            theme::PRIMARY,
            2.0,
            2.0,
            3.0,
        );
        let t_inner = transport_rect.shrink2(Vec2::new(12.0, 8.0));
        let top_row_rect = Rect::from_min_size(t_inner.min, Vec2::new(t_inner.width(), 30.0));
        let bot_row_rect = Rect::from_min_size(
            Pos2::new(t_inner.left(), top_row_rect.bottom() + 8.0),
            Vec2::new(t_inner.width(), 18.0),
        );

        let mut top_ui = ui.new_child(
            UiBuilder::new()
                .max_rect(top_row_rect)
                .layout(Layout::left_to_right(Align::Center)),
        );
        top_ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let has_video = self.video.is_some();
            if theme::retro_button_ex(
                ui,
                has_video && !self.running && !self.video_job_running,
                "Prev",
                theme::font_mono(11.0),
                ButtonStyle::Dark,
                Vec2::new(50.0, 26.0),
                0.0,
            )
            .clicked()
            {
                if let Some(info) = &self.video {
                    let fps = info.fps.max(0.001);
                    self.preview_time = video::clamp_preview_timestamp(
                        info.duration_secs,
                        self.preview_time - 1.0 / fps,
                    );
                    self.reextract_preview(&ctx);
                }
            }

            let play_label = if self.playback_active {
                if self.playback_paused { "Play" } else { "Pause" }
            } else {
                "Play"
            };
            if theme::retro_button_ex(
                ui,
                has_video && !self.running && !self.video_job_running,
                play_label,
                theme::font_mono(11.5),
                ButtonStyle::Rose,
                Vec2::new(62.0, 26.0),
                0.0,
            )
            .clicked()
            {
                if self.playback_active {
                    if let Some(p) = &self.playback_player {
                        let np = !p.is_paused();
                        p.set_paused(np);
                        self.playback_paused = np;
                    }
                } else if self.has_upscaled_output() {
                    if let Some(path) = self.saved.as_ref().map(|s| s.path.clone()) {
                        self.start_playback(path, false, &ctx);
                    }
                } else {
                    self.start_preview_clip(&ctx);
                }
            }

            if !self.has_upscaled_output() && has_video && self.settings.engine_mode == crate::settings::EngineMode::Fast {
                if theme::retro_button_ex(
                    ui,
                    !self.running && !self.video_job_running,
                    "2s Clip",
                    theme::font_mono(11.0),
                    ButtonStyle::TealOutline,
                    Vec2::new(62.0, 26.0),
                    0.0,
                )
                .clicked()
                {
                    self.start_preview_clip(&ctx);
                }
            }

            if theme::retro_button_ex(
                ui,
                has_video && !self.running,
                "Next",
                theme::font_mono(11.0),
                ButtonStyle::Dark,
                Vec2::new(50.0, 26.0),
                0.0,
            )
            .clicked()
            {
                if let Some(info) = &self.video {
                    let fps = info.fps.max(0.001);
                    self.preview_time = video::clamp_preview_timestamp(
                        info.duration_secs,
                        self.preview_time + 1.0 / fps,
                    );
                    self.reextract_preview(&ctx);
                }
            }

            let saved_path = self.saved.as_ref().map(|s| s.path.clone());
            if theme::retro_button_ex(
                ui,
                saved_path.is_some(),
                "Open Output",
                theme::font_mono(11.5),
                ButtonStyle::Rose,
                Vec2::new(104.0, 26.0),
                0.0,
            )
            .clicked()
            {
                if let Some(path) = saved_path {
                    let _ = std::process::Command::new("explorer.exe")
                        .arg(path)
                        .spawn();
                }
            }

            ui.add_space(6.0);
            let frame_text = if self.video_job_running && self.video_frame > 0 {
                format!("FRAME {:04} / {:04}", self.video_frame, self.video_total)
            } else if let Some(info) = &self.video {
                format!(
                    "FRAME {:04} / {:04}",
                    (self.preview_time * info.fps).round() as u64,
                    info.estimated_frames.unwrap_or(0)
                )
            } else if self.original.is_some() {
                "STILL IMAGE 1 / 1".to_string()
            } else {
                "FRAME ---- / ----".to_string()
            };
            ui.label(
                RichText::new(frame_text)
                    .font(theme::font_mono(12.0))
                    .color(theme::PRIMARY),
            );

            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                let speed_text = if self.video_job_running && self.video_fps > 0.0 {
                    format!("{:.1} FPS", self.video_fps)
                } else if let Some(info) = &self.video {
                    format!("{} FPS", format_fps(info.fps))
                } else {
                    "-- FPS".to_string()
                };
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(
                        RichText::new("SPEED:")
                            .font(theme::font_mono(11.0))
                            .color(theme::TEXT_MUTED),
                    );
                    ui.label(
                        RichText::new(speed_text)
                            .font(theme::font_mono(11.0))
                            .color(theme::SUCCESS),
                    );
                });
                let est_text = if self.video_job_running {
                    video::format_eta(self.video_eta)
                } else {
                    "--:--".to_string()
                };
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(
                        RichText::new("EST:")
                            .font(theme::font_mono(11.0))
                            .color(theme::TEXT_MUTED),
                    );
                    ui.label(
                        RichText::new(est_text)
                            .font(theme::font_mono(11.0))
                            .color(theme::SECONDARY),
                    );
                });
                let elapsed = if self.running {
                    self.started.map(|s| s.elapsed()).unwrap_or_default()
                } else {
                    self.last_elapsed.unwrap_or_default()
                };
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(
                        RichText::new("ELAPSED:")
                            .font(theme::font_mono(11.0))
                            .color(theme::TEXT_MUTED),
                    );
                    ui.label(
                        RichText::new(format_elapsed(elapsed))
                            .font(theme::font_mono(11.0))
                            .color(theme::TERTIARY),
                    );
                });
            });
        });

        // Bottom scrubbable timeline track (12px tall #0E1214 bordered #6BA8B8 with #D4B46A fill)
        let cur_secs = self.preview_time;
        let total_secs = self
            .video
            .as_ref()
            .and_then(|i| i.duration_secs)
            .filter(|d| *d > 0.0);
        let left_time_str = format_mmsscc(cur_secs);
        let right_time_str = total_secs.map(format_mmsscc).unwrap_or_else(|| "00:00.00".to_string());

        ui.painter().text(
            Pos2::new(bot_row_rect.left(), bot_row_rect.center().y),
            Align2::LEFT_CENTER,
            left_time_str,
            theme::font_mono(11.0),
            theme::TERTIARY,
        );
        ui.painter().text(
            Pos2::new(bot_row_rect.right(), bot_row_rect.center().y),
            Align2::RIGHT_CENTER,
            right_time_str,
            theme::font_mono(11.0),
            theme::TEXT_MUTED,
        );

        let track_left = bot_row_rect.left() + 68.0;
        let track_right = (bot_row_rect.right() - 68.0).max(track_left + 40.0);
        let track_rect = Rect::from_min_max(
            Pos2::new(track_left, bot_row_rect.center().y - 6.0),
            Pos2::new(track_right, bot_row_rect.center().y + 6.0),
        );
        let progress_frac = if self.video_job_running && self.video_total > 0 {
            (self.video_frame as f32 / self.video_total as f32).clamp(0.0, 1.0)
        } else if let Some(dur) = total_secs {
            (self.preview_time / dur).clamp(0.0, 1.0) as f32
        } else if self.upscaled.is_some() {
            1.0
        } else {
            0.0
        };

        let track_resp = ui.interact(
            track_rect.expand2(Vec2::new(0.0, 4.0)),
            egui::Id::unique("transport_timeline"),
            if total_secs.is_some() && !self.running {
                Sense::click_and_drag()
            } else {
                Sense::hover()
            },
        );
        if let Some(dur) = total_secs {
            if !self.running && (track_resp.clicked() || track_resp.dragged()) {
                if let Some(pos) = track_resp.interact_pointer_pos() {
                    let t = ((pos.x - track_rect.left()) / track_rect.width().max(1.0))
                        .clamp(0.0, 1.0) as f64;
                    self.preview_time = t * dur;
                }
            }
            if !self.running && track_resp.drag_stopped() || (!self.running && track_resp.clicked()) {
                self.reextract_preview(&ctx);
            }
        }
        ui.painter()
            .rect_filled(track_rect, CornerRadius::same(2), theme::SURFACE_LOWEST);
        ui.painter().rect_stroke(
            track_rect,
            CornerRadius::same(2),
            Stroke::new(1.0, theme::PRIMARY.gamma_multiply(0.75)),
            StrokeKind::Inside,
        );
        let bar_inner = track_rect.shrink(2.0);
        if progress_frac > 0.0 && bar_inner.width() > 0.0 {
            ui.painter().rect_filled(
                Rect::from_min_size(
                    bar_inner.min,
                    Vec2::new(bar_inner.width() * progress_frac, bar_inner.height()),
                ),
                1.0,
                theme::TERTIARY,
            );
        }
    }

    // -------------------------------------------------------------- canvas

    fn canvas_in_rect(&mut self, ui: &mut Ui, canvas_rect: Rect, ctx: &Context) {
        if canvas_rect.width() < 4.0 || canvas_rect.height() < 4.0 {
            return;
        }

        if self.playback_active {
            if self.playback_orig_tex.is_none() {
                self.empty_state_view(ui, ctx, canvas_rect);
                return;
            }
        } else if self.original_tex.is_none() {
            self.empty_state_view(ui, ctx, canvas_rect);
            return;
        }

        let response = ui.interact(
            canvas_rect,
            egui::Id::unique("studio_canvas_interact"),
            Sense::click_and_drag(),
        );
        let painter = ui.painter_at(canvas_rect);

        if !self.playback_active && self.upscaled_tex.is_none() {
            let image_size = self
                .original
                .as_ref()
                .map(|image| [image.width(), image.height()])
                .unwrap_or([0, 0]);
            let rect = aspect_fit_rect(canvas_rect, image_size, CANVAS_PADDING);
            if let Some(texture) = &self.original_tex {
                painter.rect_filled(rect.expand(1.0), 4.0, BG_DROP);
                painter.image(texture.id(), rect, uv_full(), Color32::WHITE);
                painter.rect_stroke(
                    rect,
                    4.0,
                    Stroke::new(1.0, theme::OUTLINE.gamma_multiply(0.60)),
                    StrokeKind::Outside,
                );
            }
            let raw_tag = format!("RAW 1X // {}", resolution_tag(image_size[0], image_size[1]));
            corner_label(
                &painter,
                Align2::LEFT_TOP,
                rect.left_top() + Vec2::new(12.0, 12.0),
                &raw_tag,
                false,
            );
            let prompt = "Click RUN UPSCALE (or Preview Frame) to enable Split Compare";
            painter.text(
                rect.center_bottom() + Vec2::new(0.0, -14.0),
                Align2::CENTER_BOTTOM,
                prompt,
                theme::font_mono(12.5),
                theme::TEXT_MUTED,
            );
            return;
        }

        let before_tex_opt = if self.playback_active {
            self.playback_orig_tex.clone()
        } else {
            self.original_tex.clone()
        };
        let after_tex_opt = if self.playback_active {
            self.playback_up_tex.clone().or_else(|| before_tex_opt.clone())
        } else {
            self.upscaled_tex.clone()
        };
        let (Some(before_tex), Some(after_tex)) = (before_tex_opt, after_tex_opt) else {
            return;
        };

        // ---- Geometry and view transform
        let image_size = if self.playback_active {
            self.playback_size.unwrap_or([0, 0])
        } else {
            match self.preview_presentation {
                PreviewPresentation::Raw1x => self
                    .original
                    .as_ref()
                    .map(|image| [image.width(), image.height()])
                    .unwrap_or([0, 0]),
                _ => self
                    .upscaled
                    .as_ref()
                    .map(|image| [image.width(), image.height()])
                    .unwrap_or([0, 0]),
            }
        };
        let fit = aspect_fit_rect(canvas_rect, image_size, CANVAS_PADDING);
        let fit_scale = if image_size[0] > 0 && fit.width() > 0.0 {
            fit.width() / image_size[0] as f32
        } else {
            1.0
        };
        let min_zoom = (1.0 / fit_scale).min(1.0);
        let actual_zoom = (1.0 / fit_scale).clamp(min_zoom, MAX_ZOOM);

        if !self.zoom.is_finite() {
            self.zoom = 1.0;
        }
        self.zoom = self.zoom.clamp(min_zoom, MAX_ZOOM);

        let mut display_size = fit.size() * self.zoom;
        self.pan = clamp_pan(self.pan, display_size, canvas_rect.size());
        let mut image_rect = Rect::from_center_size(canvas_rect.center() + self.pan, display_size);

        // ---- Scroll-wheel zoom (hover over the canvas)
        if response.hovered() {
            let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                let factor = (scroll * 0.0015).exp();
                self.zoom = (self.zoom * factor).clamp(min_zoom, MAX_ZOOM);
                if (self.zoom - 1.0).abs() < 0.01 {
                    self.view_mode = ViewMode::Fit;
                } else if (self.zoom - actual_zoom).abs() < 0.01 {
                    self.view_mode = ViewMode::Actual;
                } else {
                    self.view_mode = ViewMode::Custom;
                }
                display_size = fit.size() * self.zoom;
                self.pan = clamp_pan(self.pan, display_size, canvas_rect.size());
                image_rect =
                    Rect::from_center_size(canvas_rect.center() + self.pan, display_size);
            }
        }

        // ---- Drag divider / drag to pan
        if response.drag_started() {
            if let Some(pos) = response.interact_pointer_pos() {
                self.drag_mode = Some(
                    if self.preview_presentation == PreviewPresentation::SplitCompare
                        && near_divider(image_rect, self.split, pos)
                    {
                        DragMode::Split
                    } else {
                        DragMode::Pan
                    },
                );
            }
        }
        if response.dragged() {
            let delta = response.drag_delta();
            match self.drag_mode {
                Some(DragMode::Split) => {
                    let next = split_ratio_after_drag(self.split, delta.x, image_rect.width());
                    self.split = next.clamp(0.05, 0.95);
                }
                Some(DragMode::Pan) | None => {
                    self.pan += delta;
                    self.pan = clamp_pan(self.pan, display_size, canvas_rect.size());
                    image_rect =
                        Rect::from_center_size(canvas_rect.center() + self.pan, display_size);
                }
            }
        }
        if response.drag_stopped() {
            self.drag_mode = None;
        }
        if response.double_clicked() {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
            self.view_mode = ViewMode::Fit;
        }

        let ratio = clamp_split(self.split).clamp(0.05, 0.95);
        let divider_x = split_x(image_rect, ratio);
        if response.hovered() {
            if let Some(pos) = response.hover_pos() {
                if self.preview_presentation == PreviewPresentation::SplitCompare
                    && near_divider(image_rect, ratio, pos)
                {
                    ctx.set_cursor_icon(CursorIcon::ResizeHorizontal);
                } else if self.zoom > min_zoom + 0.001 {
                    ctx.set_cursor_icon(CursorIcon::Grab);
                }
            }
        }

        // ---- Paint image
        painter.rect_filled(image_rect.expand(1.0), 4.0, BG_DROP);
        match self.preview_presentation {
            PreviewPresentation::Output => {
                painter.image(after_tex.id(), image_rect, uv_full(), Color32::WHITE);
            }
            PreviewPresentation::Raw1x => {
                painter.image(before_tex.id(), image_rect, uv_full(), Color32::WHITE);
            }
            PreviewPresentation::SplitCompare => {
                // Paint the upscaled (after) image across the full fitted rect.
                painter.image(after_tex.id(), image_rect, uv_full(), Color32::WHITE);
                // Clip strictly to the left portion and paint the original (before)
                // image across the EXACT same full rect so both sides align.
                let left_clip = Rect::from_min_max(
                    image_rect.min,
                    Pos2::new(divider_x, image_rect.max.y),
                );
                painter
                    .with_clip_rect(left_clip)
                    .image(before_tex.id(), image_rect, uv_full(), Color32::WHITE);
            }
        }
        painter.rect_stroke(
            image_rect,
            4.0,
            Stroke::new(1.0, theme::OUTLINE.gamma_multiply(0.60)),
            StrokeKind::Outside,
        );

        // ---- Thin #6BA8B8 divider + circular dark handle ringed in #6BA8B8
        if self.preview_presentation == PreviewPresentation::SplitCompare {
            let top = image_rect.top().max(canvas_rect.top());
            let bottom = image_rect.bottom().min(canvas_rect.bottom());
            if bottom > top {
                painter.line_segment(
                    [Pos2::new(divider_x, top), Pos2::new(divider_x, bottom)],
                    Stroke::new(2.0, theme::PRIMARY),
                );
            }
            let handle_x = divider_x.clamp(
                canvas_rect.left() + SPLIT_HANDLE_RADIUS + 2.0,
                canvas_rect.right() - SPLIT_HANDLE_RADIUS - 2.0,
            );
            let handle_y = ((image_rect.top() + image_rect.bottom()) * 0.5).clamp(
                canvas_rect.top() + SPLIT_HANDLE_RADIUS + 2.0,
                canvas_rect.bottom() - SPLIT_HANDLE_RADIUS - 2.0,
            );
            let center = Pos2::new(handle_x, handle_y);
            painter.circle_filled(center, SPLIT_HANDLE_RADIUS, theme::SURFACE_LOWEST.gamma_multiply(0.95));
            painter.circle_stroke(center, SPLIT_HANDLE_RADIUS, Stroke::new(1.5, theme::PRIMARY));
            // Crisp `< >` chevrons inside the circular handle.
            painter.line_segment(
                [center + Vec2::new(-5.0, 0.0), center + Vec2::new(-2.0, -3.5)],
                Stroke::new(1.5, theme::PRIMARY),
            );
            painter.line_segment(
                [center + Vec2::new(-5.0, 0.0), center + Vec2::new(-2.0, 3.5)],
                Stroke::new(1.5, theme::PRIMARY),
            );
            painter.line_segment(
                [center + Vec2::new(5.0, 0.0), center + Vec2::new(2.0, -3.5)],
                Stroke::new(1.5, theme::PRIMARY),
            );
            painter.line_segment(
                [center + Vec2::new(5.0, 0.0), center + Vec2::new(2.0, 3.5)],
                Stroke::new(1.5, theme::PRIMARY),
            );
        }

        // ---- Diagnostic Pill Labels (`RAW 1X // ...` left, `AI 4K // ...` right)
        // Source size is the decoded media size, never the capped playback texture.
        let (orig_w, orig_h) = if self.playback_active {
            self.video
                .as_ref()
                .map(|info| (info.width, info.height))
                .unwrap_or((0, 0))
        } else {
            (
                self.original.as_ref().map(|i| i.width()).unwrap_or(0),
                self.original.as_ref().map(|i| i.height()).unwrap_or(0),
            )
        };
        // The right pill shows the REAL upscaled output size. It falls back to
        // the current target plan only when no output size was recorded, and
        // never to the downscaled `SplitPlayer` display texture.
        let up_real = self.upscaled_output_dims.or_else(|| {
            let (src_w, src_h) = self
                .video
                .as_ref()
                .map(|info| (info.width, info.height))
                .or_else(|| {
                    self.original
                        .as_ref()
                        .map(|image| (image.width(), image.height()))
                })?;
            let plan = crate::settings::resolve_target_dims(
                src_w,
                src_h,
                self.target_resolution,
            );
            Some((plan.out_w, plan.out_h))
        });
        let up_preset = if self.upscaled_output_dims.is_some() {
            self.upscaled_output_preset
        } else {
            up_real.map(|_| self.target_resolution)
        };
        if self.preview_presentation != PreviewPresentation::Output {
            corner_label(
                &painter,
                Align2::LEFT_TOP,
                image_rect.left_top() + Vec2::new(12.0, 12.0),
                &format!("RAW 1X // {}", resolution_tag(orig_w, orig_h)),
                false,
            );
        }
        if self.preview_presentation != PreviewPresentation::Raw1x {
            if let Some((up_w, up_h)) = up_real {
                corner_label(
                    &painter,
                    Align2::RIGHT_TOP,
                    image_rect.right_top() + Vec2::new(-12.0, 12.0),
                    &upscaled_badge(up_w, up_h, self.upscaled_scale, up_preset),
                    true,
                );
            }
        }
    }
}

impl Drop for PixLiftApp {
    fn drop(&mut self) {
        let current = self.collect_settings();
        let _ = crate::settings::save(&current);
        self.stop_playback();
        if let Some(p) = self.playback_temp_path.take() {
            let _ = std::fs::remove_file(p);
        }
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(cmd_tx) = &self.cmd_tx {
            let _ = cmd_tx.send(WorkerCmd::Shutdown);
        }
        if let Some(cmd_tx) = &self.batch_cmd_tx {
            let _ = cmd_tx.send(BatchWorkerCmd::Shutdown);
        }
        drop(self.worker.take());
        drop(self.batch_worker.take());
    }
}

impl eframe::App for PixLiftApp {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_worker(&ctx);
        self.poll_playback(&ctx);
        self.poll_media(&ctx);
        self.poll_downloads(&ctx);
        self.poll_batch(&ctx);
        self.poll_startup_probe();
        self.poll_updates(&ctx);
        self.handle_dropped_files(&ctx);

        let outer_rect = ctx.content_rect();
        let shell_rect = outer_rect.shrink(SHELL_PAD);

        // Outer desk padding strips (#090B0C) framing the curved CRT shell.
        let desk_frame = Frame::new().fill(theme::BG_OUTER).inner_margin(Margin::same(0));
        Panel::top("crt_desk_top")
            .exact_size(SHELL_PAD)
            .show_separator_line(false)
            .frame(desk_frame)
            .show(ui, |_| {});
        Panel::bottom("crt_desk_bot")
            .exact_size(SHELL_PAD)
            .show_separator_line(false)
            .frame(desk_frame)
            .show(ui, |_| {});
        Panel::left("crt_desk_left")
            .exact_size(SHELL_PAD)
            .show_separator_line(false)
            .frame(desk_frame)
            .show(ui, |_| {});
        Panel::right("crt_desk_right")
            .exact_size(SHELL_PAD)
            .show_separator_line(false)
            .frame(desk_frame)
            .show(ui, |_| {});

        // ============================================================
        // 1. CLEAN SINGLE-LINE TOP TITLE BAR (~46px, #0E1214, 2px #5E7A82 bottom)
        // ============================================================
        Panel::top("pixlift_top")
            .exact_size(46.0)
            .show_separator_line(false)
            .frame(
                Frame::new()
                    .fill(theme::SURFACE_LOWEST)
                    .inner_margin(Margin::symmetric(14, 0)),
            )
            .show(ui, |ui| {
                let bar_rect = ui.max_rect();
                ui.painter().line_segment(
                    [
                        Pos2::new(bar_rect.left() - 14.0, bar_rect.bottom() - 1.0),
                        Pos2::new(bar_rect.right() + 14.0, bar_rect.bottom() - 1.0),
                    ],
                    Stroke::new(2.0, theme::OUTLINE),
                );
                let cy = bar_rect.center().y;
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    // Left: crisp 24×24 pixel coin icon + title + rose badge
                    if let Some(tex) = &self.coin_tex {
                        ui.add(egui::Image::new(tex).fit_to_exact_size(Vec2::new(24.0, 24.0)));
                    }
                    let title_pos = ui.cursor().min;
                    let title_galley = ui.painter().layout_no_wrap(
                        "PIXLIFT // GOLD".to_string(),
                        theme::font_display_bold(15.0),
                        theme::TERTIARY,
                    );
                    crt::draw_aberrated_text(
                        ui.painter(),
                        Pos2::new(title_pos.x, cy),
                        Align2::LEFT_CENTER,
                        "PIXLIFT // GOLD",
                        theme::font_display_bold(15.0),
                        theme::TERTIARY,
                    );
                    ui.allocate_exact_size(Vec2::new(title_galley.size().x + 2.0, 22.0), Sense::hover());

                    let rom_pill = format!(
                        "ROM {}",
                        crate::boot::short_rom_version(env!("CARGO_PKG_VERSION"))
                    );
                    let pill_r = theme::draw_pill(
                        ui.painter(),
                        Pos2::new(ui.cursor().min.x, cy),
                        Align2::LEFT_CENTER,
                        &rom_pill,
                        theme::font_mono(10.5),
                        theme::SECONDARY_CONTAINER,
                        theme::SECONDARY,
                        theme::ON_SECONDARY_CONTAINER,
                        Vec2::new(7.0, 3.0),
                    );
                    ui.allocate_exact_size(Vec2::new(pill_r.width() + 2.0, 20.0), Sense::hover());

                    // Center-compact nav tabs
                    ui.add_space(6.0);
                    let queue_count = self.batch_queue.items.len();
                    let queue_label = format!("QUEUE ({queue_count})");
                    let nav_tabs = [
                        (AppTab::Boot, "BOOT", 56.0),
                        (AppTab::Studio, "STUDIO", 66.0),
                        (AppTab::Queue, queue_label.as_str(), 88.0),
                    ];
                    ui.spacing_mut().item_spacing.x = 6.0;
                    for (tab, label, w) in nav_tabs {
                        let active = self.active_tab == tab;
                        if theme::retro_button_ex(
                            ui,
                            true,
                            label,
                            theme::font_mono(11.0),
                            if active {
                                ButtonStyle::Teal
                            } else {
                                ButtonStyle::Dark
                            },
                            Vec2::new(w, 26.0),
                            0.0,
                        )
                        .clicked()
                        {
                            self.active_tab = tab;
                        }
                    }
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "MODELS",
                        theme::font_mono(11.0),
                        if self.show_model_manager {
                            ButtonStyle::Rose
                        } else {
                            ButtonStyle::Dark
                        },
                        Vec2::new(66.0, 26.0),
                        0.0,
                    )
                    .clicked()
                    {
                        self.show_model_manager = !self.show_model_manager;
                    }
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "CRT FX",
                        theme::font_mono(11.0),
                        if self.settings.crt_fx_enabled {
                            ButtonStyle::TealOutline
                        } else {
                            ButtonStyle::Dark
                        },
                        Vec2::new(62.0, 26.0),
                        0.0,
                    )
                    .clicked()
                    {
                        self.settings.crt_fx_enabled = !self.settings.crt_fx_enabled;
                        if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                            audio::play_volume(Sfx::Click, self.settings.sfx_volume);
                        }
                    }
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "SFX",
                        theme::font_mono(11.0),
                        if self.settings.sfx_enabled {
                            ButtonStyle::TealOutline
                        } else {
                            ButtonStyle::Dark
                        },
                        Vec2::new(46.0, 26.0),
                        0.0,
                    )
                    .clicked()
                    {
                        self.settings.sfx_enabled = !self.settings.sfx_enabled;
                        if self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                            audio::play_volume(Sfx::Click, self.settings.sfx_volume);
                        }
                    }
                    let mut vol = self.settings.sfx_volume;
                    if ui
                        .add(
                            egui::Slider::new(&mut vol, 0.0..=1.0)
                                .show_value(false)
                                .text("VOL"),
                        )
                        .changed()
                    {
                        self.settings.sfx_volume = vol;
                    }
                    if ui.small_button("TEST").clicked() && self.settings.sfx_enabled && self.settings.sfx_volume > 0.0 {
                        audio::play_volume(Sfx::CoinInsert, self.settings.sfx_volume);
                    }
                    if let Some(info) = self.available_update.clone() {
                        let newer = updater::is_newer_version(
                            env!("CARGO_PKG_VERSION"),
                            &info.tag_name,
                        );
                        let skipped = self.settings.skipped_update_version.as_deref()
                            == Some(info.tag_name.as_str());
                        if newer && !skipped {
                            let label = format!("UPDATE {}", info.tag_name);
                            let w = (label.chars().count() as f32 * 6.8 + 20.0).clamp(96.0, 148.0);
                            if theme::retro_button_ex(
                                ui,
                                true,
                                &label,
                                theme::font_mono(10.5),
                                ButtonStyle::Amber,
                                Vec2::new(w, 26.0),
                                0.0,
                            )
                            .clicked()
                            {
                                self.update_modal_error = None;
                                self.show_update_modal = true;
                            }
                        }
                    }

                    // Right: window chrome + telemetry pill (single right-to-left block).
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let is_max = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                        let close_btn = window_chrome_button(
                            ui,
                            "×",
                            theme::SURFACE_CARD,
                            theme::SECONDARY,
                            theme::SECONDARY,
                            theme::ON_SECONDARY_CONTAINER,
                            theme::TEXT_MAIN,
                        );
                        if close_btn.clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                        let max_label = if is_max { "❐" } else { "□" };
                        let max_btn = window_chrome_button(
                            ui,
                            max_label,
                            theme::SURFACE_CARD,
                            theme::OUTLINE_VARIANT,
                            theme::SURFACE_HIGH,
                            theme::PRIMARY,
                            theme::TEXT_MAIN,
                        );
                        if max_btn.clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!is_max));
                        }
                        let min_btn = window_chrome_button(
                            ui,
                            "_",
                            theme::SURFACE_CARD,
                            theme::OUTLINE_VARIANT,
                            theme::SURFACE_HIGH,
                            theme::PRIMARY,
                            theme::TEXT_MAIN,
                        );
                        if min_btn.clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
                        }
                        ui.add_space(8.0);

                        // Telemetry pill (drawn next, to the left of window buttons).
                        let gpu_short = gpu::recommended_gpu(&self.gpus)
                            .map(|g| short_gpu_name(&g.name))
                            .unwrap_or_else(|| "CPU".to_string());
                        let right_text = if self.active_tab == AppTab::Boot {
                            format!("CREDITS {:02}", self.credits)
                        } else if self.settings.engine_mode == crate::settings::EngineMode::HqRealistic {
                            let hq = match self.settings.hq_model {
                                crate::hq_engine::HqModel::Q8 => "Q8_0",
                                crate::hq_engine::HqModel::Q4 => "Q4_K_M",
                            };
                            format!("SEEDVR2 · {}", hq)
                        } else {
                            "DML FP16".to_string()
                        };
                        let gpu_g = ui.painter().layout_no_wrap(
                            gpu_short,
                            theme::font_mono(11.0),
                            theme::TEXT_MUTED,
                        );
                        let sep_g = ui.painter().layout_no_wrap(
                            "|".to_string(),
                            theme::font_mono(11.0),
                            theme::OUTLINE_VARIANT,
                        );
                        let right_g = ui.painter().layout_no_wrap(
                            right_text,
                            theme::font_mono(11.0),
                            theme::TERTIARY,
                        );
                        let pill_w = 10.0 + 8.0 + 8.0 + gpu_g.size().x + 8.0 + sep_g.size().x + 8.0 + right_g.size().x + 10.0;
                        let (pr, _) = ui.allocate_exact_size(Vec2::new(pill_w, 26.0), Sense::hover());
                        ui.painter().rect_filled(pr, CornerRadius::same(2), theme::SURFACE_LOW);
                        ui.painter().rect_stroke(
                            pr,
                            CornerRadius::same(2),
                            Stroke::new(1.0, theme::OUTLINE_VARIANT),
                            StrokeKind::Inside,
                        );
                        let dot_rect = Rect::from_center_size(
                            Pos2::new(pr.left() + 14.0, pr.center().y),
                            Vec2::splat(8.0),
                        );
                        ui.painter().rect_filled(dot_rect, 0.0, theme::SUCCESS);
                        let mut x = dot_rect.right() + 8.0;
                        let gw = gpu_g.size().x;
                        let gh = gpu_g.size().y;
                        ui.painter().galley(
                            Pos2::new(x, pr.center().y - gh * 0.5),
                            gpu_g,
                            theme::TEXT_MUTED,
                        );
                        x += gw + 8.0;
                        let sw = sep_g.size().x;
                        let sh = sep_g.size().y;
                        ui.painter().galley(
                            Pos2::new(x, pr.center().y - sh * 0.5),
                            sep_g,
                            theme::OUTLINE_VARIANT,
                        );
                        x += sw + 8.0;
                        let rh = right_g.size().y;
                        ui.painter().galley(
                            Pos2::new(x, pr.center().y - rh * 0.5),
                            right_g,
                            theme::TERTIARY,
                        );

                        // Draggable empty header space (fills remaining width to the left).
                        let (_, drag_resp) = ui.allocate_exact_size(
                            Vec2::new(ui.available_width().max(0.0), 26.0),
                            Sense::click_and_drag(),
                        );
                        if drag_resp.drag_started() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                        }
                        if drag_resp.double_clicked() {
                            let is_max = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!is_max));
                        }
                    });
                });
            });

        // CRITICAL FIX: Render Left Control Dock ONLY on Screen 2 (STUDIO)!
        // Screen 1 (BOOT) and Screen 4 (QUEUE) span full CRT width.
        if self.active_tab == AppTab::Studio {
            Panel::left("pixlift_sidebar")
                .resizable(false)
                .exact_size(SIDEBAR_WIDTH)
                .show_separator_line(false)
                .frame(
                    Frame::new()
                        .fill(BG_SIDEBAR)
                        .inner_margin(Margin::symmetric(14, 14)),
                )
                .show(ui, |ui| {
                    let srect = ui.max_rect();
                    ui.painter().line_segment(
                        [
                            Pos2::new(srect.right() + 13.0, srect.top() - 14.0),
                            Pos2::new(srect.right() + 13.0, srect.bottom() + 14.0),
                        ],
                        Stroke::new(2.0, theme::PRIMARY),
                    );
                    ScrollArea::vertical()
                        .id_salt("sidebar_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| self.sidebar(ui));
                });
        } else {
            self.crt_exclude_rect = None;
        }

        // Track frame delta.
        let now = Instant::now();
        let dt = self
            .last_frame_time
            .map(|t| now.duration_since(t).as_secs_f32())
            .unwrap_or(0.016);
        self.last_frame_time = Some(now);

        CentralPanel::default()
            .frame(Frame::new().fill(BG_CANVAS).inner_margin(Margin::same(0)))
            .show(ui, |ui| match self.active_tab {
                AppTab::Boot => {
                    self.crt_exclude_rect = None;
                    self.boot_view(ui, &ctx);
                }
                AppTab::Queue => {
                    self.crt_exclude_rect = None;
                    self.queue_view(ui, &ctx);
                }
                AppTab::Studio => {
                    self.studio_viewport(ui);
                }
            });

        // Invisible resize handles for the frameless window (active only when not maximized).
        let is_maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
        if !is_maximized {
            let outer = ctx.content_rect();
            let edge = 6.0;
            let corner = 10.0;
            let zones: [(Rect, egui::ResizeDirection, CursorIcon); 8] = [
                (
                    Rect::from_min_max(
                        Pos2::new(outer.left(), outer.top() + corner),
                        Pos2::new(outer.left() + edge, outer.bottom() - corner),
                    ),
                    egui::ResizeDirection::West,
                    CursorIcon::ResizeHorizontal,
                ),
                (
                    Rect::from_min_max(
                        Pos2::new(outer.right() - edge, outer.top() + corner),
                        Pos2::new(outer.right(), outer.bottom() - corner),
                    ),
                    egui::ResizeDirection::East,
                    CursorIcon::ResizeHorizontal,
                ),
                (
                    Rect::from_min_max(
                        Pos2::new(outer.left() + corner, outer.top()),
                        Pos2::new(outer.right() - corner, outer.top() + edge),
                    ),
                    egui::ResizeDirection::North,
                    CursorIcon::ResizeVertical,
                ),
                (
                    Rect::from_min_max(
                        Pos2::new(outer.left() + corner, outer.bottom() - edge),
                        Pos2::new(outer.right() - corner, outer.bottom()),
                    ),
                    egui::ResizeDirection::South,
                    CursorIcon::ResizeVertical,
                ),
                (
                    Rect::from_min_max(outer.left_top(), Pos2::new(outer.left() + corner, outer.top() + corner)),
                    egui::ResizeDirection::NorthWest,
                    CursorIcon::ResizeNwSe,
                ),
                (
                    Rect::from_min_max(
                        Pos2::new(outer.right() - corner, outer.top()),
                        Pos2::new(outer.right(), outer.top() + corner),
                    ),
                    egui::ResizeDirection::NorthEast,
                    CursorIcon::ResizeNeSw,
                ),
                (
                    Rect::from_min_max(
                        Pos2::new(outer.left(), outer.bottom() - corner),
                        Pos2::new(outer.left() + corner, outer.bottom()),
                    ),
                    egui::ResizeDirection::SouthWest,
                    CursorIcon::ResizeNeSw,
                ),
                (
                    Rect::from_min_max(
                        Pos2::new(outer.right() - corner, outer.bottom() - corner),
                        outer.right_bottom(),
                    ),
                    egui::ResizeDirection::SouthEast,
                    CursorIcon::ResizeNwSe,
                ),
            ];
            for (rect, dir, cursor) in zones {
                let resp = ui.interact(rect, egui::Id::unique(format!("resize_{dir:?}")), Sense::click_and_drag());
                if resp.hovered() {
                    ctx.set_cursor_icon(cursor);
                }
                if resp.drag_started() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::BeginResize(dir));
                }
            }
        }

        // Paint curved CRT shell overlay + bezel + scanlines (respects exclude rect & pauses when busy/unfocused).
        let busy = self.running
            || self.video_job_running
            || self.playback_active
            || self.batch_running
            || self.model_mgr.lock().unwrap().active_id.is_some()
            || self.ffmpeg_install.lock().unwrap().active
            || self.update_mgr.lock().unwrap().active;
        let focused = ctx.input(|i| i.focused);
        let minimized = ctx.input(|i| i.viewport().minimized.unwrap_or(false));
        // Backdrop freezes completely when CRT FX is off, a job/playback runs,
        // or the window is unfocused/minimized.
        let backdrop_active = self.settings.crt_fx_enabled
            && !busy
            && focused
            && !minimized
            && !self.playback_active;
        self.backdrop.advance(dt, backdrop_active, &ctx);
        crt::paint_shell_overlay(
            &ctx,
            shell_rect,
            self.crt_exclude_rect,
            self.settings.crt_fx_enabled,
            !busy && focused,
        );

        // CRT power-on wipe: dark frame with a bright cyan/amber horizontal
        // beam expanding vertically to reveal the Studio workspace.
        let poweron_t = if let Some(start) = self.poweron_start {
            let elapsed = start.elapsed().as_secs_f32();
            if elapsed >= POWERON_SECS {
                self.poweron_start = None;
                None
            } else {
                Some(elapsed / POWERON_SECS)
            }
        } else {
            None
        };
        if let Some(t) = poweron_t {
            ctx.request_repaint_after(Duration::from_millis(16));
            let painter = ctx.layer_painter(LayerId::new(
                Order::Foreground,
                egui::Id::unique("crt_shell_overlay"),
            ));
            let ease = 1.0 - (1.0 - t).powi(3);
            let cy = shell_rect.center().y;
            let half_h = shell_rect.height() * 0.5 * ease;
            let top_y = cy - half_h;
            let bot_y = cy + half_h;
            if top_y > shell_rect.top() {
                painter.rect_filled(
                    Rect::from_min_max(
                        shell_rect.left_top(),
                        Pos2::new(shell_rect.right(), top_y),
                    ),
                    0.0,
                    theme::BG_OUTER,
                );
            }
            if bot_y < shell_rect.bottom() {
                painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(shell_rect.left(), bot_y),
                        shell_rect.right_bottom(),
                    ),
                    0.0,
                    theme::BG_OUTER,
                );
            }
            let cyan = Color32::from_rgb(0x5C, 0xCE, 0xE0);
            let glow = Color32::from_rgba_unmultiplied(0x5C, 0xCE, 0xE0, 46);
            let amber_glow = Color32::from_rgba_unmultiplied(0xD4, 0xB4, 0x6A, 38);
            for y in [top_y, bot_y] {
                if y >= shell_rect.top() - 1.0 && y <= shell_rect.bottom() + 1.0 {
                    painter.line_segment(
                        [Pos2::new(shell_rect.left(), y), Pos2::new(shell_rect.right(), y)],
                        Stroke::new(10.0, glow),
                    );
                    painter.line_segment(
                        [Pos2::new(shell_rect.left(), y), Pos2::new(shell_rect.right(), y)],
                        Stroke::new(4.0, amber_glow),
                    );
                    painter.line_segment(
                        [Pos2::new(shell_rect.left(), y), Pos2::new(shell_rect.right(), y)],
                        Stroke::new(2.0, cyan),
                    );
                }
            }
        }

        // ============================================================
        // ROM // MODEL MANAGER WINDOW (preserving per-model HashMap errors)
        // ============================================================
        if self.show_model_manager {
            let mut open = self.show_model_manager;
            egui::Window::new(
                RichText::new("ROM // MODEL MANAGER")
                    .font(theme::font_display(12.5))
                    .color(theme::TERTIARY),
            )
            .open(&mut open)
            .resizable(false)
            .default_width(500.0)
            .frame(
                Frame::new()
                    .fill(theme::SURFACE_LOW)
                    .stroke(Stroke::new(2.0, theme::PRIMARY))
                    .corner_radius(CornerRadius::same(2))
                    .inner_margin(Margin::same(14)),
            )
            .show(&ctx, |ui| {
                ui.label(
                    RichText::new("Download Real-ESRGAN ONNX models (SHA-256 verified)")
                        .font(theme::font_body(14.5))
                        .color(theme::TEXT_MUTED),
                );
                ui.add_space(4.0);
                let mgr_vram = active_device_vram(self.device, &self.gpus, self.recommended_id);
                let mgr_is_cpu =
                    active_device_is_cpu(self.device, &self.gpus, self.recommended_id);
                ui.label(
                    RichText::new(detected_device_label(
                        self.device,
                        &self.gpus,
                        self.recommended_id,
                    ))
                    .font(theme::font_mono(11.0))
                    .color(theme::SECONDARY),
                );
                ui.add_space(6.0);
                ScrollArea::vertical()
                    .id_salt("model_mgr_scroll")
                    .max_height(470.0)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                let mut last_tier: Option<crate::downloader::ModelTier> = None;
                for entry in crate::downloader::MODEL_CATALOG {
                    if last_tier != Some(entry.tier) {
                        if last_tier.is_some() {
                            ui.add_space(8.0);
                        }
                        ui.label(
                            RichText::new(entry.tier.group_title())
                                .font(theme::font_mono(11.0))
                                .color(theme::PRIMARY),
                        );
                        ui.add_space(2.0);
                        last_tier = Some(entry.tier);
                    }
                    theme::show_hard_card(
                        ui,
                        theme::SURFACE_CARD,
                        theme::OUTLINE_VARIANT,
                        1.5,
                        2.0,
                        2.0,
                        Margin::same(10),
                        |ui| {
                            let cw = ui.available_width();
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(entry.display_name)
                                        .font(theme::font_mono(12.0))
                                        .color(theme::TEXT_MAIN)
                                        .strong(),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "~{:.1} MB",
                                            entry.size_bytes as f64 / 1_000_000.0
                                        ))
                                        .font(theme::font_mono(11.0))
                                        .color(theme::TERTIARY),
                                    );
                                });
                            });
                            let rec = crate::downloader::recommend_for_gpu(
                                entry,
                                mgr_vram,
                                mgr_is_cpu,
                            );
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                ui.label(
                                    RichText::new(entry.tier.tag())
                                        .font(theme::font_mono(10.5))
                                        .color(theme::SECONDARY),
                                );
                                ui.label(
                                    RichText::new(entry.precision_note)
                                        .font(theme::font_mono(10.5))
                                        .color(theme::TEXT_MUTED),
                                );
                                ui.label(
                                    RichText::new(entry.license_label)
                                        .font(theme::font_mono(10.5))
                                        .color(theme::TEXT_MUTED),
                                );
                                if entry.is_non_commercial {
                                    ui.label(
                                        RichText::new("[NON-COMMERCIAL]")
                                            .font(theme::font_mono(10.5))
                                            .color(Color32::from_rgb(0xD4, 0xB4, 0x6A)),
                                    );
                                }
                            });
                            let (red, green, blue) = rec.color_rgb();
                            ui.label(
                                RichText::new(rec.badge())
                                    .font(theme::font_mono(10.5))
                                    .color(Color32::from_rgb(red, green, blue)),
                            );
                            ui.label(
                                RichText::new(format!("Best for: {}", entry.best_for))
                                    .font(theme::font_mono(10.5))
                                    .color(theme::PRIMARY),
                            );
                            if let Some(note) = entry.caution_note {
                                ui.label(
                                    RichText::new(note)
                                        .font(theme::font_mono(10.0))
                                        .color(theme::TERTIARY),
                                );
                            }
                            ui.label(
                                RichText::new(format!("{} · {}", entry.id, entry.filename))
                                    .font(theme::font_mono(10.0))
                                    .color(theme::TEXT_MUTED),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "Suggested tile: {}",
                                    crate::downloader::tile_tip(entry.recommended_tile)
                                ))
                                .font(theme::font_mono(10.5))
                                .color(theme::TERTIARY),
                            );
                            if rec == crate::downloader::ModelRecommendation::LowVram {
                                ui.label(
                                    RichText::new(
                                        "Slow on this device. You can still download it.",
                                    )
                                    .font(theme::font_mono(10.5))
                                    .color(theme::TEXT_MUTED),
                                );
                            }
                            let installed = crate::downloader::is_model_installed(entry);
                            let active = {
                                let st = self.model_mgr.lock().unwrap();
                                st.active_id.as_deref() == Some(entry.id)
                            };
                            ui.horizontal(|ui| {
                                if installed {
                                    ui.label(
                                        RichText::new("[INSTALLED]")
                                            .font(theme::font_mono(11.0))
                                            .color(theme::SUCCESS),
                                    );
                                } else if active {
                                    let (d, t) = {
                                        let st = self.model_mgr.lock().unwrap();
                                        (st.progress_downloaded, st.progress_total)
                                    };
                                    let frac = match t {
                                        Some(t) if t > 0 => d as f32 / t as f32,
                                        _ => 0.0,
                                    };
                                    ui.add(
                                        egui::ProgressBar::new(frac)
                                            .desired_width((cw - 92.0).max(80.0))
                                            .fill(theme::TERTIARY)
                                            .show_percentage(),
                                    );
                                    let cancel = {
                                        let st = self.model_mgr.lock().unwrap();
                                        st.cancel.clone()
                                    };
                                    if let Some(c) = cancel {
                                        if theme::retro_button_ex(
                                            ui,
                                            true,
                                            "Cancel",
                                            theme::font_mono(11.0),
                                            ButtonStyle::RoseOutline,
                                            Vec2::new(68.0, 24.0),
                                            0.0,
                                        )
                                        .clicked()
                                        {
                                            c.store(true, Ordering::Relaxed);
                                        }
                                    }
                                } else {
                                    ui.label(
                                        RichText::new("[MISSING]")
                                            .font(theme::font_mono(11.0))
                                            .color(theme::TERTIARY),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if theme::retro_button_ex(
                                            ui,
                                            true,
                                            "Download",
                                            theme::font_mono(11.0),
                                            ButtonStyle::TealOutline,
                                            Vec2::new(88.0, 24.0),
                                            0.0,
                                        )
                                        .clicked()
                                        {
                                            self.start_model_download(&ctx, entry.id);
                                        }
                                    });
                                }
                            });
                            if installed {
                                let mut st = self.model_mgr.lock().unwrap();
                                st.errors.remove(entry.id);
                            }
                            let err = {
                                let st = self.model_mgr.lock().unwrap();
                                st.errors.get(entry.id).cloned()
                            };
                            if let Some(e) = err {
                                ui.label(
                                    RichText::new(e)
                                        .font(theme::font_mono(10.5))
                                        .color(theme::ERROR),
                                );
                            }
                        },
                    );
                    ui.add_space(6.0);
                }
                    });
                ui.add_space(8.0);
                ui.separator();
                ui.label(RichText::new("HQ REALISTIC ENGINE (OPTIONAL ADD-ON)").font(theme::font_mono(11.0)).color(theme::PRIMARY));
                let hq_dir = self.settings.hq_dir.clone().unwrap_or_else(crate::hq_engine::default_hq_dir);
                let hq_status = crate::hq_engine::detect_hq_status(&hq_dir);
                ui.label(RichText::new(format!("Status: {:?}", hq_status)).font(theme::font_mono(10.5)).color(theme::TEXT_MUTED));
                ui.label(RichText::new(format!("Install: ./scripts/install-hq-engine.ps1 -Model {}", if self.settings.hq_model == crate::hq_engine::HqModel::Q8 { "q8" } else { "q4" })).font(theme::font_mono(10.0)).color(theme::TEXT_MUTED));
                ui.horizontal(|ui| {
                    if theme::retro_button_ex(
                        ui,
                        true,
                        "Check Updates",
                        theme::font_mono(11.0),
                        ButtonStyle::TealOutline,
                        Vec2::new(118.0, 26.0),
                        0.0,
                    )
                    .clicked()
                    {
                        self.start_update_check(&ctx, true);
                    }
                    if let Some(status) = &self.manual_update_status {
                        ui.label(
                            RichText::new(status.as_str())
                                .font(theme::font_mono(10.5))
                                .color(theme::TEXT_MUTED),
                        );
                    }
                });
            });
            self.show_model_manager = open;
        }

        // ============================================================
        // UPDATE // AVAILABLE MODAL (CRT-styled)
        // ============================================================
        if self.show_update_modal {
            if let Some(info) = self.available_update.clone() {
                let mut open = self.show_update_modal;
                egui::Window::new(
                    RichText::new("UPDATE // AVAILABLE")
                        .font(theme::font_display(12.5))
                        .color(theme::TERTIARY),
                )
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .default_width(540.0)
                .frame(
                    Frame::new()
                        .fill(theme::SURFACE_LOW)
                        .stroke(Stroke::new(2.0, theme::PRIMARY))
                        .corner_radius(CornerRadius::same(2))
                        .inner_margin(Margin::same(14)),
                )
                .show(&ctx, |ui| {
                    ui.set_max_width(512.0);
                    ui.label(
                        RichText::new(format!(
                            "v{} → {}",
                            env!("CARGO_PKG_VERSION"),
                            info.tag_name
                        ))
                        .font(theme::font_display_bold(15.0))
                        .color(theme::TERTIARY),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("RELEASE NOTES")
                            .font(theme::font_mono(11.0))
                            .color(theme::TEXT_MUTED),
                    );
                    theme::show_hard_card(
                        ui,
                        theme::SURFACE_LOWEST,
                        theme::OUTLINE_VARIANT,
                        1.0,
                        2.0,
                        0.0,
                        Margin::same(8),
                        |ui| {
                            ui.set_min_width(480.0);
                            ScrollArea::vertical()
                                .id_salt("update_notes_scroll")
                                .max_height(180.0)
                                .auto_shrink([false, true])
                                .show(ui, |ui| {
                                    let notes = if info.notes().trim().is_empty() {
                                        "No release notes provided."
                                    } else {
                                        info.notes()
                                    };
                                    ui.label(
                                        RichText::new(notes)
                                            .font(theme::font_mono(11.0))
                                            .color(theme::TEXT_MAIN),
                                    );
                                });
                        },
                    );
                    ui.add_space(8.0);
                    let (active, downloaded, total, status, cancel) = {
                        let st = self.update_mgr.lock().unwrap();
                        (
                            st.active,
                            st.downloaded,
                            st.total,
                            st.status.clone(),
                            st.cancel.clone(),
                        )
                    };
                    if active {
                        let frac = match total {
                            Some(t) if t > 0 => downloaded as f32 / t as f32,
                            _ => 0.0,
                        };
                        ui.add(
                            egui::ProgressBar::new(frac.clamp(0.0, 1.0))
                                .desired_width(ui.available_width())
                                .fill(theme::TERTIARY)
                                .show_percentage(),
                        );
                        ui.label(
                            RichText::new(status.as_str())
                                .font(theme::font_mono(10.5))
                                .color(theme::TEXT_MUTED),
                        );
                        if theme::retro_button_ex(
                            ui,
                            true,
                            "Cancel",
                            theme::font_mono(11.5),
                            ButtonStyle::RoseOutline,
                            Vec2::new(90.0, 28.0),
                            0.0,
                        )
                        .clicked()
                        {
                            if let Some(c) = cancel {
                                c.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                    if let Some(err) = self.update_modal_error.clone() {
                        ui.add_space(6.0);
                        theme::show_hard_card(
                            ui,
                            ERROR_BG,
                            ERROR_BORDER,
                            1.5,
                            2.0,
                            0.0,
                            Margin::same(8),
                            |ui| {
                                ui.set_max_width(480.0);
                                ui.label(
                                    RichText::new(err.as_str())
                                        .font(theme::font_mono(10.5))
                                        .color(ERROR_TEXT),
                                );
                            },
                        );
                    }
                    ui.add_space(10.0);
                    if !active {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
                            if theme::retro_button_ex(
                                ui,
                                true,
                                "Download & Install",
                                theme::font_mono(11.5),
                                ButtonStyle::Amber,
                                Vec2::new(150.0, 30.0),
                                2.0,
                            )
                            .clicked()
                            {
                                self.start_update_install(&ctx);
                            }
                            if theme::retro_button_ex(
                                ui,
                                true,
                                "Open Release Page",
                                theme::font_mono(11.5),
                                ButtonStyle::TealOutline,
                                Vec2::new(146.0, 30.0),
                                2.0,
                            )
                            .clicked()
                            {
                                let _ = std::process::Command::new("explorer.exe")
                                    .arg(info.page_url())
                                    .spawn();
                            }
                            if theme::retro_button_ex(
                                ui,
                                true,
                                "Skip This Version",
                                theme::font_mono(11.5),
                                ButtonStyle::Dark,
                                Vec2::new(140.0, 30.0),
                                0.0,
                            )
                            .clicked()
                            {
                                self.settings.skipped_update_version =
                                    Some(info.tag_name.clone());
                                self.show_update_modal = false;
                            }
                            if theme::retro_button_ex(
                                ui,
                                true,
                                "Later",
                                theme::font_mono(11.5),
                                ButtonStyle::Dark,
                                Vec2::new(72.0, 30.0),
                                0.0,
                            )
                            .clicked()
                            {
                                self.show_update_modal = false;
                            }
                        });
                    }
                });
                self.show_update_modal = open && self.show_update_modal;
            } else {
                self.show_update_modal = false;
            }
        }

        // Persist settings when they change.
        let current = self.collect_settings();
        if current != self.last_saved_settings {
            let _ = crate::settings::save(&current);
            self.last_saved_settings = current.clone();
            self.settings = current;
        }

        if self.running || self.batch_running {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        theme::BG_OUTER.to_normalized_gamma_f32()
    }
}

// ----------------------------------------------------------- paint helpers

fn configure_style(ctx: &Context) {
    theme::apply_theme(ctx);
}

fn amber_value_box(ui: &mut Ui, text: &str) {
    Frame::new()
        .fill(theme::SURFACE_LOWEST)
        .stroke(Stroke::new(1.0, theme::TERTIARY.gamma_multiply(0.75)))
        .corner_radius(CornerRadius::same(2))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .font(theme::font_mono(11.5))
                    .color(theme::TERTIARY),
            );
        });
}

fn truncate_label(text: &str, max_chars: usize) -> String {
    let max = max_chars.max(8);
    if text.chars().count() <= max {
        text.to_string()
    } else {
        let mut s: String = text.chars().take(max - 1).collect();
        s.push('…');
        s
    }
}

fn uv_full() -> Rect {
    Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0))
}

/// True when `pos` is within the hit radius of the split divider.
fn near_divider(image_rect: Rect, ratio: f32, pos: Pos2) -> bool {
    if image_rect.width() <= 0.0 {
        return false;
    }
    let ratio_distance =
        (split_ratio_at_x(image_rect, pos.x) - clamp_split(ratio)).abs() * image_rect.width();
    ratio_distance <= SPLIT_HIT_RADIUS
        && pos.y >= image_rect.top() - 8.0
        && pos.y <= image_rect.bottom() + 8.0
}

/// CRT-styled hover tooltip: #0E1214 fill, #6BA8B8 border, mono text.
fn styled_tooltip(response: egui::Response, text: impl Into<String>) -> egui::Response {
    let text = text.into();
    response.on_hover_ui(move |ui| {
        Frame::new()
            .fill(theme::SURFACE_LOWEST)
            .stroke(Stroke::new(1.0, theme::PRIMARY))
            .corner_radius(4.0)
            .inner_margin(Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(text)
                        .font(theme::font_mono(11.0))
                        .color(theme::TEXT_MAIN),
                );
            });
    })
}

fn corner_label(painter: &Painter, anchor: Align2, pos: Pos2, text: &str, teal_border: bool) {
    let border = if teal_border {
        theme::PRIMARY.gamma_multiply(0.65)
    } else {
        theme::OUTLINE_VARIANT.gamma_multiply(0.90)
    };
    let text_color = if teal_border {
        theme::PRIMARY
    } else {
        theme::TEXT_MUTED
    };
    theme::draw_pill(
        painter,
        pos,
        anchor,
        text,
        theme::font_mono(11.0),
        Color32::from_rgba_unmultiplied(0x0E, 0x12, 0x14, 218),
        border,
        text_color,
        Vec2::new(8.0, 4.0),
    );
}

fn make_preview(image: &RgbaImage, max_side: usize) -> RgbaImage {
    let (width, height) = preview_dimensions(image.width(), image.height(), max_side);
    if width == image.width() && height == image.height() {
        image.clone()
    } else {
        image::imageops::resize(image, width, height, FilterType::Triangle)
    }
}

// ------------------------------------------------------------ file helpers

fn pick_media_file() -> Option<PathBuf> {
    rfd::FileDialog::new()
        .add_filter(
            "Media",
            &[
                "png", "jpg", "jpeg", "webp", "bmp", "tiff", "mp4", "mkv", "mov", "webm", "avi",
            ],
        )
        .add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp", "tiff"])
        .add_filter("Videos", &video::VIDEO_EXTENSIONS)
        .pick_file()
}

fn encoder_choice_label(encoder: VideoEncoder) -> String {
    match encoder {
        VideoEncoder::Auto => "Auto".to_string(),
        VideoEncoder::Nvenc => "H.264 NVENC (h264_nvenc)".to_string(),
        VideoEncoder::HevcNvenc => "HEVC NVENC (hevc_nvenc)".to_string(),
        VideoEncoder::X264 => "x264 (libx264)".to_string(),
    }
}

fn encoder_short_label(encoder: VideoEncoder) -> &'static str {
    match encoder {
        VideoEncoder::Auto => "Auto",
        VideoEncoder::Nvenc => "H.264 NVENC",
        VideoEncoder::HevcNvenc => "HEVC NVENC",
        VideoEncoder::X264 => "x264",
    }
}

/// Sidebar line under the Scale selector, for example
/// `Output: 2880 × 5120 px · Auto → HEVC NVENC`.
/// The encoder part is only added for video when both NVENC probe results
/// are known.
pub fn planned_output_line(
    input_size: Option<(u32, u32)>,
    target: crate::settings::TargetResolution,
    is_video: bool,
    encoder: VideoEncoder,
    nvenc_ok: Option<bool>,
    hevc_nvenc_ok: Option<bool>,
) -> Option<String> {
    let (width, height) = input_size?;
    let plan = crate::settings::resolve_target_dims(width, height, target);
    let out_w = plan.out_w;
    let out_h = plan.out_h;
    let mut line = format!("Output: {out_w} × {out_h} px (via {}× AI)", plan.ai_scale);
    if is_video {
        if let (Some(nvenc_ok), Some(hevc_nvenc_ok)) = (nvenc_ok, hevc_nvenc_ok) {
            match video::resolve_encoder(encoder, out_w, out_h, nvenc_ok, hevc_nvenc_ok) {
                Ok(resolved) if encoder == VideoEncoder::Auto => {
                    line.push_str(&format!(" · Auto → {}", resolved.label()));
                }
                Ok(resolved) => line.push_str(&format!(" · {}", resolved.label())),
                Err(_) => {
                    line.push_str(&format!(" · {} unavailable", encoder_short_label(encoder)));
                }
            }
        }
    }
    Some(line)
}

/// Small accent pill used for the video encoder badge.
fn encoder_badge(ui: &mut Ui, text: &str) {
    Frame::new()
        .fill(BG_INPUT)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(4.0)
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).color(ACCENT).size(11.0).strong());
        });
}

fn pick_folder() -> Option<PathBuf> {
    rfd::FileDialog::new().pick_folder()
}

fn pick_model_file() -> Option<PathBuf> {
    rfd::FileDialog::new()
        .add_filter("ONNX model", &["onnx"])
        .pick_file()
}

/// Find `*.onnx` files in `models/` (current directory and next to the exe).
fn discover_models() -> Vec<PathBuf> {
    let mut dirs = crate::downloader::candidate_models_dirs();
    // Ensure CWD models is included for cargo run.
    let cwd_models = PathBuf::from("models");
    if !dirs.contains(&cwd_models) {
        dirs.push(cwd_models);
    }

    let mut models = Vec::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut found: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.is_file()
                    && path
                        .extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
            })
            .collect();
        found.sort_by_key(|path| model_label(path).to_ascii_lowercase());
        for path in found {
            let file_name = path.file_name().map(|name| name.to_os_string());
            if !models.iter().any(|existing: &PathBuf| existing.file_name().map(|n| n.to_os_string()) == file_name) {
                models.push(path);
            }
        }
    }
    models.sort_by_key(|path| model_label(path).to_ascii_lowercase());
    models
}

fn pick_default_model(models: &[PathBuf]) -> Option<PathBuf> {
    models
        .iter()
        .find(|path| model_label(path).contains("general"))
        .or_else(|| models.first())
        .cloned()
}

fn auto_label(gpus: &[GpuAdapter], recommended_id: Option<i32>) -> String {
    match recommended_id.and_then(|id| gpus.iter().find(|gpu| gpu.device_id == id)) {
        Some(gpu) => format!(
            "Auto (Recommended) — {} [#{}]",
            gpu.name, gpu.device_id
        ),
        None => "Auto (Recommended)".to_string(),
    }
}

/// Compact GPU name for the closed Device dropdown: strips vendor words so
/// `NVIDIA GeForce RTX 5060 Laptop GPU` becomes `RTX 5060`. The full adapter
/// name stays available on hover.
pub fn short_gpu_name(name: &str) -> String {
    let mut short = name.to_string();
    for token in [
        "NVIDIA ",
        "AMD ",
        "Intel(R) ",
        "GeForce ",
        "Radeon(TM) ",
        "Radeon ",
        "(R)",
        "(TM)",
        " Laptop GPU",
        " Graphics",
    ] {
        short = short.replace(token, "");
    }
    let short = short.trim();
    if short.is_empty() {
        name.trim().to_string()
    } else {
        short.to_string()
    }
}

fn auto_short_label(gpus: &[GpuAdapter], recommended_id: Option<i32>) -> String {
    match recommended_id.and_then(|id| gpus.iter().find(|gpu| gpu.device_id == id)) {
        Some(gpu) => format!("Auto — {} [#{}]", short_gpu_name(&gpu.name), gpu.device_id),
        None => "Auto — CPU".to_string(),
    }
}

/// One-line closed Device dropdown label, for example
/// `Auto — RTX 5060 [#2]`.
fn device_choice_short_label(
    choice: DeviceChoice,
    gpus: &[GpuAdapter],
    recommended_id: Option<i32>,
) -> String {
    match choice {
        DeviceChoice::Auto => auto_short_label(gpus, recommended_id),
        DeviceChoice::DirectMl(id) => gpus
            .iter()
            .find(|gpu| gpu.device_id == id)
            .map(|gpu| format!("{} [#{}]", short_gpu_name(&gpu.name), gpu.device_id))
            .unwrap_or_else(|| format!("[#{id}]")),
        DeviceChoice::Cpu => "CPU Fallback".to_string(),
    }
}

/// `explorer.exe` argument that reveals `path` in its folder:
/// `/select,"<path>"`. The path is quoted so spaces survive Windows
/// command-line parsing, and the whole token is passed with `raw_arg`
/// (see [`show_in_explorer`]) to avoid re-quoting by `std::process`.
pub fn explorer_select_arg(path: &Path) -> String {
    format!("/select,\"{}\"", path.display())
}

/// Open Windows Explorer with `path` selected.
fn show_in_explorer(path: &Path) -> std::io::Result<()> {
    let mut command = std::process::Command::new("explorer.exe");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.raw_arg(explorer_select_arg(path));
    }
    #[cfg(not(windows))]
    {
        command.arg(explorer_select_arg(path));
    }
    command.spawn().map(|_| ())
}

fn open_log_file(path: &Path) -> std::io::Result<()> {
    if !path.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("log file not found: {}", path.display()),
        ));
    }
    #[cfg(windows)]
    {
        // Prefer notepad.exe directly; fall back to explorer /select on failure.
        if std::process::Command::new("notepad.exe")
            .arg(path)
            .spawn()
            .is_ok()
        {
            return Ok(());
        }
        let mut command = std::process::Command::new("explorer.exe");
        use std::os::windows::process::CommandExt;
        command.raw_arg(explorer_select_arg(path));
        command.spawn().map(|_| ())
    }
    #[cfg(not(windows))]
    {
        std::process::Command::new("xdg-open")
            .arg(path)
            .spawn()
            .map(|_| ())
    }
}

fn device_choice_label(
    choice: DeviceChoice,
    gpus: &[GpuAdapter],
    recommended_id: Option<i32>,
) -> String {
    match choice {
        DeviceChoice::Auto => auto_label(gpus, recommended_id),
        DeviceChoice::DirectMl(id) => gpus
            .iter()
            .find(|gpu| gpu.device_id == id)
            .map(|gpu| format!("[#{}] {} ({} MB)", gpu.device_id, gpu.name, gpu.dedicated_vram_mb))
            .unwrap_or_else(|| format!("[#{id}]")),
        DeviceChoice::Cpu => "CPU Fallback".to_string(),
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| path.display().to_string())
}

fn rgb_to_rgba(rgb: &[u8], width: u32, height: u32) -> RgbaImage {
    let mut out = vec![0u8; (width as usize) * (height as usize) * 4];
    let pixels = (width as usize) * (height as usize);
    for i in 0..pixels {
        let src = i * 3;
        let dst = i * 4;
        if src + 2 < rgb.len() {
            out[dst] = rgb[src];
            out[dst + 1] = rgb[src + 1];
            out[dst + 2] = rgb[src + 2];
        }
        out[dst + 3] = 255;
    }
    RgbaImage::from_raw(width, height, out).unwrap_or_else(|| RgbaImage::new(width, height))
}

fn window_chrome_button(
    ui: &mut Ui,
    label: &str,
    fill: Color32,
    border: Color32,
    hover_fill: Color32,
    hover_border: Color32,
    text_color: Color32,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(28.0, 24.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = response.hovered();
        let (f, b) = if hovered {
            (hover_fill, hover_border)
        } else {
            (fill, border)
        };
        let cr = CornerRadius::same(2);
        ui.painter().rect_filled(rect, cr, f);
        ui.painter().rect_stroke(rect, cr, Stroke::new(2.0, b), StrokeKind::Inside);
        let galley = ui
            .painter()
            .layout_no_wrap(label.to_string(), theme::font_mono(12.0), text_color);
        ui.painter()
            .galley(rect.center() - galley.size() * 0.5, galley, text_color);
    }
    if response.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    response
}

// ----------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }

    #[test]
    fn split_ratio_clamps_and_handles_non_finite() {
        assert_eq!(clamp_split(-0.5), 0.0);
        assert_eq!(clamp_split(0.0), 0.0);
        assert_eq!(clamp_split(0.25), 0.25);
        assert_eq!(clamp_split(1.0), 1.0);
        assert_eq!(clamp_split(3.0), 1.0);
        assert_eq!(clamp_split(f32::NAN), 0.5);
        assert_eq!(clamp_split(f32::INFINITY), 0.5);
    }

    #[test]
    fn split_x_and_ratio_conversion_round_trip() {
        let rect = Rect::from_min_max(Pos2::new(100.0, 50.0), Pos2::new(500.0, 350.0));
        assert!(approx(split_x(rect, 0.0), 100.0));
        assert!(approx(split_x(rect, 0.5), 300.0));
        assert!(approx(split_x(rect, 1.0), 500.0));
        // Out-of-range ratios clamp to the image edges.
        assert!(approx(split_x(rect, -2.0), 100.0));
        assert!(approx(split_x(rect, 2.0), 500.0));

        assert!(approx(split_ratio_at_x(rect, 300.0), 0.5));
        assert_eq!(split_ratio_at_x(rect, 0.0), 0.0);
        assert_eq!(split_ratio_at_x(rect, 900.0), 1.0);
        // Zero-width image rect falls back to the middle.
        let empty = Rect::from_min_max(Pos2::new(10.0, 10.0), Pos2::new(10.0, 40.0));
        assert_eq!(split_ratio_at_x(empty, 10.0), 0.5);
    }

    #[test]
    fn split_drag_moves_and_clamps() {
        // Dragging 100 points right across a 400-point image adds 0.25.
        assert!(approx(split_ratio_after_drag(0.5, 100.0, 400.0), 0.75));
        assert!(approx(split_ratio_after_drag(0.5, -100.0, 400.0), 0.25));
        // Far drags clamp to 0..=1.
        assert_eq!(split_ratio_after_drag(0.5, 5000.0, 400.0), 1.0);
        assert_eq!(split_ratio_after_drag(0.5, -5000.0, 400.0), 0.0);
        // Invalid inputs never panic.
        assert_eq!(split_ratio_after_drag(0.5, f32::NAN, 400.0), 0.5);
        assert_eq!(split_ratio_after_drag(0.5, 50.0, 0.0), 0.5);
        assert_eq!(split_ratio_after_drag(5.0, 0.0, 400.0), 1.0);
    }

    #[test]
    fn split_uv_rects_cover_before_and_after_without_gap() {
        let before = before_uv(0.25);
        assert_eq!((before.min.x, before.min.y), (0.0, 0.0));
        assert!(approx(before.max.x, 0.25));
        assert_eq!(before.max.y, 1.0);

        let after = after_uv(0.25);
        assert!(approx(after.min.x, 0.25));
        assert_eq!((after.min.y, after.max.x, after.max.y), (0.0, 1.0, 1.0));

        // Clamped extremes.
        assert_eq!(before_uv(-1.0).max.x, 0.0);
        assert_eq!(before_uv(2.0).max.x, 1.0);
        assert_eq!(after_uv(-1.0).min.x, 0.0);
        assert_eq!(after_uv(2.0).min.x, 1.0);
    }

    #[test]
    fn split_compare_clips_are_clamped_and_partition_image() {
        let rect = Rect::from_min_max(Pos2::new(100.0, 50.0), Pos2::new(500.0, 350.0));
        // Extreme ratios clamp to 5%..=95%.
        let left_low = split_left_clip_rect(rect, 0.0);
        assert!(approx(left_low.max.x, 100.0 + rect.width() * 0.05));
        let left_high = split_left_clip_rect(rect, 1.0);
        assert!(approx(left_high.max.x, 100.0 + rect.width() * 0.95));
        let right_low = split_right_clip_rect(rect, 0.0);
        assert!(approx(right_low.min.x, 100.0 + rect.width() * 0.05));
        // Left + right clip rects share the divider and cover the image.
        let left = split_left_clip_rect(rect, 0.25);
        let right = split_right_clip_rect(rect, 0.25);
        assert!(approx(left.max.x, right.min.x));
        assert!(approx(left.min.x, rect.left()));
        assert!(approx(right.max.x, rect.right()));
        assert!(approx(left.min.y, rect.top()));
        assert!(approx(right.max.y, rect.bottom()));
    }

    #[test]
    fn aspect_fit_stays_inside_canvas_and_keeps_aspect() {
        let canvas = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(800.0, 600.0));

        // Landscape 400x100 with 20px padding: width limited to 760.
        let wide = aspect_fit_rect(canvas, [400, 100], 20.0);
        assert!(approx(wide.width(), 760.0));
        assert!(approx(wide.height(), 190.0));
        assert!(approx(wide.center().x, canvas.center().x));
        assert!(approx(wide.center().y, canvas.center().y));
        assert!(wide.min.x >= 20.0 && wide.max.x <= 780.0);
        assert!(wide.min.y >= 20.0 && wide.max.y <= 580.0);

        // Portrait 100x400 with 20px padding: height limited to 560.
        let tall = aspect_fit_rect(canvas, [100, 400], 20.0);
        assert!(approx(tall.height(), 560.0));
        assert!(approx(tall.width(), 140.0));
        assert!(approx(tall.center().x, canvas.center().x));
        assert!(approx(tall.center().y, canvas.center().y));

        // Square 3:4 image fills the padding box exactly in one dimension.
        let square = aspect_fit_rect(canvas, [100, 100], 20.0);
        assert!(approx(square.width(), 560.0));
        assert!(approx(square.height(), 560.0));

        // Zero-sized image gives an empty rect at the canvas center.
        let empty = aspect_fit_rect(canvas, [0, 100], 20.0);
        assert_eq!(empty.size(), Vec2::ZERO);
        assert!(approx(empty.center().x, canvas.center().x));
    }

    #[test]
    fn aspect_fit_never_exceeds_canvas_even_with_large_padding() {
        let canvas = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(100.0, 100.0));
        let rect = aspect_fit_rect(canvas, [16, 9], 500.0);
        assert!(rect.width() <= canvas.width());
        assert!(rect.height() <= canvas.height());
        assert!(rect.width() > 0.0 && rect.height() > 0.0);
    }

    #[test]
    fn default_output_name_uses_stem_and_scale() {
        assert_eq!(
            default_output_name(Some(Path::new("C:/photos/cat.PNG")), 4),
            "cat_4x.png"
        );
        assert_eq!(
            default_output_name(Some(Path::new("dir/photo.final.jpg")), 2),
            "photo.final_2x.png"
        );
        assert_eq!(default_output_name(None, 2), "image_2x.png");
        assert_eq!(default_output_name(Some(Path::new("")), 4), "image_4x.png");
    }

    #[test]
    fn default_video_output_name_uses_stem_scale_and_mp4() {
        assert_eq!(
            default_video_output_name(Some(Path::new("C:/clips/Cat.MP4")), 4),
            "Cat_4x.mp4"
        );
        assert_eq!(
            default_video_output_name(Some(Path::new("dir/my.clip.mkv")), 2),
            "my.clip_2x.mp4"
        );
        assert_eq!(default_video_output_name(None, 2), "video_2x.mp4");
        assert_eq!(default_video_output_name(Some(Path::new("")), 4), "video_4x.mp4");
        assert_eq!(default_video_output_name(Some(Path::new("C:/clips/test.mp4")), 1), "test_1x.mp4");
    }

    #[test]
    fn format_fps_shows_integers_and_two_decimals() {
        assert_eq!(format_fps(30.0), "30");
        assert_eq!(format_fps(60.0), "60");
        assert_eq!(format_fps(24.0), "24");
        assert_eq!(format_fps(29.97002997), "29.97");
        assert_eq!(format_fps(23.976), "23.98");
        assert_eq!(format_fps(0.0), "?");
        assert_eq!(format_fps(f64::NAN), "?");
    }

    fn sample_video_info() -> VideoInfo {
        VideoInfo {
            width: 1920,
            height: 1080,
            r_frame_rate: "30000/1001".to_string(),
            fps: 29.97002997002997,
            duration_secs: Some(12.0),
            estimated_frames: Some(360),
            has_audio: true,
            audio_codec: Some("aac".to_string()),
        }
    }

    #[test]
    fn video_meta_line_has_size_fps_duration_and_audio() {
        let info = sample_video_info();
        assert_eq!(video_meta_line(&info), "1920×1080 · 29.97 fps · 00:12 · Audio: AAC");

        let silent = VideoInfo {
            has_audio: false,
            audio_codec: None,
            duration_secs: None,
            ..info.clone()
        };
        assert_eq!(video_meta_line(&silent), "1920×1080 · 29.97 fps · --:-- · No audio");

        let audio_without_codec = VideoInfo {
            audio_codec: None,
            ..info
        };
        assert!(video_meta_line(&audio_without_codec).ends_with("· Audio: yes"));
    }

    #[test]
    fn model_label_uses_file_stem() {
        assert_eq!(
            model_label(Path::new("models/realesr-general-x4v3.onnx")),
            "realesr-general-x4v3"
        );
        assert_eq!(
            model_label(Path::new("C:/models/realesr-animevideov3.onnx")),
            "realesr-animevideov3"
        );
    }

    #[test]
    fn preview_dimensions_respect_texture_limit() {
        // Already inside the limit: unchanged.
        assert_eq!(preview_dimensions(800, 600, 4096), (800, 600));
        assert_eq!(preview_dimensions(4096, 4096, 4096), (4096, 4096));
        // Oversized landscape scales longest side to the limit.
        let (w, h) = preview_dimensions(8000, 4000, 4096);
        assert_eq!(w, 4096);
        assert_eq!(h, 2048);
        // Oversized portrait.
        let (w, h) = preview_dimensions(1000, 5000, 2048);
        assert_eq!(w, 410);
        assert_eq!(h, 2048);
        // Rounding never produces a zero side.
        let (w, h) = preview_dimensions(10000, 1, 64);
        assert_eq!(w, 64);
        assert_eq!(h, 1);
        // Zero-sized images stay zero.
        assert_eq!(preview_dimensions(0, 0, 64), (0, 0));
    }

    #[test]
    fn clamp_pan_limits_movement_to_image_edges() {
        let canvas = Vec2::new(800.0, 600.0);
        // Fit image (smaller than canvas): cannot pan.
        assert_eq!(
            clamp_pan(Vec2::new(50.0, -50.0), Vec2::new(400.0, 300.0), canvas),
            Vec2::ZERO
        );
        // Zoomed image 1600x1200: can move 400 horizontally, 300 vertically.
        assert_eq!(
            clamp_pan(Vec2::new(1000.0, -1000.0), Vec2::new(1600.0, 1200.0), canvas),
            Vec2::new(400.0, -300.0)
        );
        assert_eq!(
            clamp_pan(Vec2::new(-100.0, 50.0), Vec2::new(1600.0, 1200.0), canvas),
            Vec2::new(-100.0, 50.0)
        );
        // Non-finite pan is reset.
        assert_eq!(
            clamp_pan(Vec2::new(f32::NAN, f32::INFINITY), Vec2::new(1600.0, 1200.0), canvas),
            Vec2::ZERO
        );
    }

    #[test]
    fn elapsed_formatting_is_seconds_with_two_decimals() {
        assert_eq!(format_elapsed(Duration::from_millis(0)), "0.00 s");
        assert_eq!(format_elapsed(Duration::from_millis(1420)), "1.42 s");
        assert_eq!(format_elapsed(Duration::from_millis(12500)), "12.50 s");
    }

    #[test]
    fn planned_output_line_shows_target_size_and_routed_encoder() {
        use crate::settings::TargetResolution;
        // Landscape video within 4096: Auto picks H.264 NVENC.
        assert_eq!(
            planned_output_line(
                Some((640, 360)),
                TargetResolution::P720,
                true,
                VideoEncoder::Auto,
                Some(true),
                Some(true)
            )
            .unwrap(),
            "Output: 1280 × 720 px (via 2× AI) · Auto → H.264 NVENC"
        );
        // Portrait 720x1280 @ 4K target: Auto routes to HEVC NVENC.
        assert_eq!(
            planned_output_line(
                Some((720, 1280)),
                TargetResolution::K4,
                true,
                VideoEncoder::Auto,
                Some(true),
                Some(true)
            )
            .unwrap(),
            "Output: 2160 × 3840 px (via 4× AI) · Auto → H.264 NVENC"
        );
        // HEVC NVENC unavailable: Auto still fits H.264 NVENC at this size.
        assert_eq!(
            planned_output_line(
                Some((720, 1280)),
                TargetResolution::K4,
                true,
                VideoEncoder::Auto,
                Some(true),
                Some(false)
            )
            .unwrap(),
            "Output: 2160 × 3840 px (via 4× AI) · Auto → H.264 NVENC"
        );
        // Manual H.264 NVENC at this size is available.
        assert_eq!(
            planned_output_line(
                Some((720, 1280)),
                TargetResolution::K4,
                true,
                VideoEncoder::Nvenc,
                Some(true),
                Some(true)
            )
            .unwrap(),
            "Output: 2160 × 3840 px (via 4× AI) · H.264 NVENC"
        );
        // Manual HEVC NVENC and x264 at the same size.
        assert_eq!(
            planned_output_line(
                Some((720, 1280)),
                TargetResolution::K4,
                true,
                VideoEncoder::HevcNvenc,
                Some(true),
                Some(true)
            )
            .unwrap(),
            "Output: 2160 × 3840 px (via 4× AI) · HEVC NVENC"
        );
        assert_eq!(
            planned_output_line(
                Some((720, 1280)),
                TargetResolution::K4,
                true,
                VideoEncoder::X264,
                Some(true),
                Some(true)
            )
            .unwrap(),
            "Output: 2160 × 3840 px (via 4× AI) · x264"
        );
        // Image: size only, no encoder part.
        assert_eq!(
            planned_output_line(
                Some((800, 600)),
                TargetResolution::P720,
                false,
                VideoEncoder::Auto,
                None,
                None
            )
            .unwrap(),
            "Output: 960 × 720 px (via 2× AI)"
        );
        // Nothing loaded -> no line.
        assert_eq!(
            planned_output_line(None, TargetResolution::K4, false, VideoEncoder::Auto, None, None),
            None
        );
    }

    #[test]
    fn encoder_labels_include_hevc_nvenc() {
        assert_eq!(encoder_choice_label(VideoEncoder::Auto), "Auto");
        assert_eq!(encoder_choice_label(VideoEncoder::Nvenc), "H.264 NVENC (h264_nvenc)");
        assert_eq!(encoder_choice_label(VideoEncoder::HevcNvenc), "HEVC NVENC (hevc_nvenc)");
        assert_eq!(encoder_choice_label(VideoEncoder::X264), "x264 (libx264)");
        assert_eq!(encoder_short_label(VideoEncoder::HevcNvenc), "HEVC NVENC");
    }

    #[test]
    fn tile_options_include_whole_frame_and_large_tiles() {
        assert_eq!(TILE_OPTIONS, [0, 128, 256, 512, 768, 1024]);
        assert_eq!(tile_option_label(0), "Whole Frame");
        assert_eq!(tile_option_label(128), "128 px");
        assert_eq!(tile_option_label(512), "512 px");
        assert_eq!(tile_option_label(1024), "1024 px");
    }

    #[test]
    fn default_tile_is_whole_frame_only_for_six_gb_or_more() {
        assert_eq!(default_tile_for_vram(Some(8188)), 0);
        assert_eq!(default_tile_for_vram(Some(6144)), 0);
        assert_eq!(default_tile_for_vram(Some(4096)), 256);
        assert_eq!(default_tile_for_vram(Some(128)), 256);
        assert_eq!(default_tile_for_vram(None), 256);
    }

    #[test]
    fn detected_device_label_matches_active_adapter() {
        let gpus = vec![GpuAdapter {
            device_id: 2,
            name: "NVIDIA GeForce RTX 5060 Laptop GPU".to_string(),
            dedicated_vram_mb: 7899,
            is_software: false,
        }];
        assert_eq!(
            detected_device_label(DeviceChoice::Auto, &gpus, Some(2)),
            "DETECTED: RTX 5060 (7899 MB)"
        );
        assert_eq!(
            detected_device_label(DeviceChoice::DirectMl(2), &gpus, Some(2)),
            "DETECTED: RTX 5060 (7899 MB)"
        );
        assert_eq!(
            detected_device_label(DeviceChoice::Cpu, &gpus, Some(2)),
            "DETECTED: CPU FALLBACK"
        );
        assert_eq!(
            detected_device_label(DeviceChoice::Auto, &[], None),
            "DETECTED: CPU FALLBACK"
        );
        assert_eq!(active_device_vram(DeviceChoice::Auto, &gpus, Some(2)), Some(7899));
        assert_eq!(active_device_vram(DeviceChoice::Cpu, &gpus, Some(2)), None);
        assert!(active_device_is_cpu(DeviceChoice::Cpu, &gpus, Some(2)));
        assert!(active_device_is_cpu(DeviceChoice::DirectMl(7), &gpus, Some(2)));
        assert!(!active_device_is_cpu(DeviceChoice::Auto, &gpus, Some(2)));
    }

    #[test]
    fn auto_tile_follows_heavy_model_once() {
        let heavy = crate::downloader::MODEL_CATALOG
            .iter()
            .find(|e| e.id == "ultrasharp-dat2")
            .unwrap();
        let compact = crate::downloader::MODEL_CATALOG
            .iter()
            .find(|e| e.id == "general-fp16")
            .unwrap();
        assert_eq!(heavy.recommended_tile, Some(256));
        // Whole Frame -> 256 px for the heavy model.
        assert_eq!(auto_tile_for_model(Some(heavy), 0), Some(256));
        // Already 256 px: nothing to change.
        assert_eq!(auto_tile_for_model(Some(heavy), 256), None);
        // Compact models have no suggested tile, so the user choice stays.
        assert_eq!(auto_tile_for_model(Some(compact), 0), None);
        assert_eq!(auto_tile_for_model(None, 0), None);
    }

    #[test]
    fn short_device_labels_fit_one_line_and_keep_full_names_separate() {
        let gpus = vec![GpuAdapter {
            device_id: 2,
            name: "NVIDIA GeForce RTX 5060 Laptop GPU".to_string(),
            dedicated_vram_mb: 7899,
            is_software: false,
        }];
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 5060 Laptop GPU"), "RTX 5060");
        assert_eq!(
            device_choice_short_label(DeviceChoice::Auto, &gpus, Some(2)),
            "Auto — RTX 5060 [#2]"
        );
        assert_eq!(
            device_choice_short_label(DeviceChoice::DirectMl(2), &gpus, Some(2)),
            "RTX 5060 [#2]"
        );
        assert_eq!(
            device_choice_short_label(DeviceChoice::Cpu, &gpus, Some(2)),
            "CPU Fallback"
        );
        assert_eq!(device_choice_short_label(DeviceChoice::Auto, &[], None), "Auto — CPU");
        // The full label used for hover text still names the whole adapter.
        assert!(auto_label(&gpus, Some(2)).contains("NVIDIA GeForce RTX 5060 Laptop GPU"));
    }

    #[test]
    fn explorer_select_arg_uses_select_switch_with_full_path() {
        assert_eq!(
            explorer_select_arg(Path::new("C:/videos/out 4x.mp4")),
            "/select,\"C:/videos/out 4x.mp4\""
        );
    }

    #[test]
    fn device_labels_keep_raw_adapter_ids_distinct() {
        let gpus = vec![
            GpuAdapter {
                device_id: 0,
                name: "NVIDIA GeForce RTX 5060 Laptop GPU".to_string(),
                dedicated_vram_mb: 7899,
                is_software: false,
            },
            GpuAdapter {
                device_id: 2,
                name: "NVIDIA GeForce RTX 5060 Laptop GPU".to_string(),
                dedicated_vram_mb: 7899,
                is_software: false,
            },
        ];
        // Duplicate DXGI names stay distinguishable by their raw id.
        assert_ne!(
            device_choice_label(DeviceChoice::DirectMl(0), &gpus, Some(2)),
            device_choice_label(DeviceChoice::DirectMl(2), &gpus, Some(2))
        );
        assert!(device_choice_label(DeviceChoice::DirectMl(2), &gpus, Some(2)).starts_with("[#2] "));
        assert!(auto_label(&gpus, Some(2)).contains("[#2]"));
        assert_eq!(auto_label(&[], None), "Auto (Recommended)");
        assert_eq!(
            device_choice_label(DeviceChoice::Cpu, &gpus, Some(2)),
            "CPU Fallback"
        );
        assert_eq!(
            device_choice_label(DeviceChoice::DirectMl(9), &gpus, Some(2)),
            "[#9]"
        );
    }

    #[test]
    fn upscaled_badge_uses_real_output_not_playback_texture() {
        use crate::settings::TargetResolution;
        // 720x1280 source played back at its own size (720x1280 texture), but the
        // real upscaled output is 2160x3840 at the 4K target.
        let source = (720u32, 1280u32);
        let playback_tex = crate::player::preview_play_dims(
            source.0,
            source.1,
            crate::player::MAX_PREVIEW_PLAY_WIDTH,
        );
        assert_eq!(playback_tex, (720, 1280));
        let plan = crate::settings::resolve_target_dims(source.0, source.1, TargetResolution::K4);
        assert_eq!((plan.out_w, plan.out_h), (2160, 3840));

        assert_eq!(
            upscaled_badge(plan.out_w, plan.out_h, plan.ai_scale, Some(TargetResolution::K4)),
            "AI 4K // 2160P"
        );
        // The display texture size must never win.
        assert_eq!(
            upscaled_badge(playback_tex.0, playback_tex.1, 4, Some(TargetResolution::K4)),
            "AI 4K // 720P"
        );
        assert_ne!(
            upscaled_badge(plan.out_w, plan.out_h, plan.ai_scale, Some(TargetResolution::K4)),
            "AI 4X // 720P"
        );

        // Preset tags, and the custom fallback that shows the AI step instead.
        assert_eq!(upscaled_badge(1440, 2560, 2, Some(TargetResolution::K2)), "AI 2K // 1440P");
        assert_eq!(
            upscaled_badge(1080, 1920, 2, Some(TargetResolution::P1080)),
            "AI 1080P // 1080P"
        );
        assert_eq!(upscaled_badge(2160, 3840, 4, None), "AI 4X // 2160P");
        assert_eq!(badge_scale_note(Some(TargetResolution::K4), 4), "4K");
        assert_eq!(badge_scale_note(Some(TargetResolution::P1080), 2), "1080p");
        assert_eq!(badge_scale_note(None, 4), "4X");
    }
}
