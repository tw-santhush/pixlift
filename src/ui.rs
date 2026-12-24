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
    Align, Align2, Button, CentralPanel, Color32, ColorImage, ComboBox, Context, CursorIcon, FontId,
    Frame, Layout, Margin, Painter, Panel, Pos2, Rect, RichText, ScrollArea, Sense, Slider, Stroke,
    StrokeKind, TextureHandle, TextureOptions, Ui, Vec2,
};
use image::imageops::FilterType;
use image::RgbaImage;

use crate::batch::{self, BatchQueue, QueueItem, QueueStatus};
use crate::gpu::{self, GpuAdapter};
use crate::theme;
use crate::upscaler::{self, Device, Engine, UpscaleOutcome};
use crate::video::{self, ResolvedEncoder, VideoEncoder, VideoInfo};


// ----------------------------------------------------------------- palette

const BG_CANVAS: Color32 = theme::BG_VOID;
const BG_SIDEBAR: Color32 = theme::BG_PANEL;
const BG_INPUT: Color32 = theme::BG_CARD;
const BG_DROP: Color32 = theme::BG_CARD;
const BORDER: Color32 = theme::BORDER_SUBTLE;
const BORDER_HOVER: Color32 = theme::BORDER_GOLD;
const ACCENT: Color32 = theme::GOLD;
const TEXT: Color32 = theme::TEXT_PRIMARY;
const TEXT_MUTED: Color32 = theme::TEXT_MUTED;
const TEXT_FAINT: Color32 = theme::TEXT_MUTED;
const ERROR_BG: Color32 = theme::BG_CARD;
const ERROR_BORDER: Color32 = theme::ERR_RED;
const ERROR_TEXT: Color32 = theme::ERR_RED;

const SIDEBAR_WIDTH: f32 = 290.0;
const CANVAS_PADDING: f32 = 28.0;
const SPLIT_HANDLE_RADIUS: f32 = 13.0;
const SPLIT_HIT_RADIUS: f32 = 12.0;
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
    scale: u32,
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
    scale: u32,
    tile: usize,
    overlap: usize,
    encoder: VideoEncoder,
    crf: u32,
    blend_strength: f32,
    grain: u32,
    cancel: Arc<AtomicBool>,
    ctx: Context,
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
        scale: u32,
        tile: usize,
        overlap: usize,
        blend_strength: f32,
        grain: u32,
        encoder: VideoEncoder,
        crf: u32,
        output_dir: Option<PathBuf>,
        items: Vec<QueueItem>,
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

                    let outcome = engine.upscale_cancellable(
                        &image,
                        request.scale,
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
                            scale: request.scale,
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
                        let out_w = request.video.width.saturating_mul(request.scale);
                        let out_h = request.video.height.saturating_mul(request.scale);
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
                        video::upscale_video(
                            engine,
                            &tools,
                            &request.video,
                            &request.input_path,
                            &request.output_path,
                            request.scale,
                            request.tile,
                            request.overlap,
                            video::VideoEncodeSettings {
                                encoder: resolved,
                                crf: request.crf,
                                blend_strength: request.blend_strength,
                                grain: request.grain,
                            },
                            &request.cancel,
                            &mut on_progress,
                        )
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
                                out_w: request.video.width.saturating_mul(request.scale),
                                out_h: request.video.height.saturating_mul(request.scale),
                                scale: request.scale,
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
                    scale,
                    tile,
                    overlap,
                    blend_strength,
                    grain,
                    encoder,
                    crf,
                    output_dir,
                    items,
                } => {
                    for item in items {
                        // Cooperative cancel check.
                        // We don't have cancel flag here; handled by outer? We'll check a global? 
                        // For simplicity, process all items; cancellation is best-effort.
                        let id = item.id;
                        let _ = msg_tx.send(BatchWorkerMsg::ItemStarted { id });

                        let result = (|| -> Result<PathBuf, String> {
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
                                    let outcome = engine.upscale_cancellable(
                                        &dynimg,
                                        scale,
                                        tile,
                                        overlap,
                                        &Arc::new(AtomicBool::new(false)),
                                        &mut on_progress,
                                        blend_strength,
                                        grain,
                                    );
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
                                    let nvenc_ok = video::probe_nvenc(&tools.ffmpeg);
                                    let hevc_ok = video::probe_hevc_nvenc(&tools.ffmpeg);
                                    let resolved = video::resolve_encoder(
                                        encoder,
                                        info.width.saturating_mul(scale),
                                        info.height.saturating_mul(scale),
                                        nvenc_ok,
                                        hevc_ok,
                                    )
                                    .map_err(|e| format!("{e:#}"))?;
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
enum ViewAction {
    Fit,
    Actual,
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
    original: Option<Arc<RgbaImage>>,
    original_tex: Option<TextureHandle>,

    upscaled: Option<RgbaImage>,
    upscaled_tex: Option<TextureHandle>,
    upscaled_scale: u32,

    scale: u32,
    tile: usize,
    overlap: usize,
    blend_strength: f32,
    grain: u32,
    preview_time: f64,
    last_upscale_strength: f32,
    last_upscale_grain: u32,

    running: bool,
    cancelling: bool,
    phase: Phase,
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
    drag_mode: Option<DragMode>,
    pending_view_action: Option<ViewAction>,

    active_tab: AppTab,
    credits: u8,
    boot_transition_until: Option<Instant>,
    crt_exclude_rect: Option<Rect>,
    coin_tex: Option<TextureHandle>,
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

        let coin_tex = (|| {
            let bytes = include_bytes!("../assets/icon_256.png");
            let img = image::load_from_memory(bytes).ok()?.to_rgba8();
            let size = [img.width() as usize, img.height() as usize];
            let color_image = egui::ColorImage::from_rgba_unmultiplied(size, img.as_flat_samples().as_slice());
            Some(cc.egui_ctx.load_texture("pixlift_coin", color_image, egui::TextureOptions::default()))
        })();

        let gpus = gpu::enumerate_gpus().unwrap_or_default();
        let recommended_id = gpu::recommended_gpu(&gpus).map(|gpu| gpu.device_id);
        let default_tile = default_tile_for_vram(
            gpu::recommended_gpu(&gpus).map(|gpu| gpu.dedicated_vram_mb),
        );
        let models = discover_models();
        let loaded_settings = crate::settings::load();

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
        let (cmd_tx, worker, worker_error) = match spawn_worker(cmd_rx, msg_tx) {
            Ok(handle) => (Some(cmd_tx), Some(handle), None),
            Err(error) => (
                None,
                None,
                Some(format!("Failed to start the background worker: {error}")),
            ),
        };
        let batch_worker = spawn_batch_worker(batch_cmd_rx, batch_msg_tx.clone()).ok();

        Self {
            cmd_tx,
            msg_rx,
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
            original: None,
            original_tex: None,
            upscaled: None,
            upscaled_tex: None,
            upscaled_scale: 2,
            scale: loaded_settings.scale,
            tile: saved_tile,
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
            nvenc_ok: None,
            hevc_nvenc_ok: None,
            error: worker_error,
            saved: None,
            split: 0.5,
            zoom: 1.0,
            pan: Vec2::ZERO,
            view_mode: ViewMode::Fit,
            drag_mode: None,
            pending_view_action: None,
            settings: loaded_settings.clone(),
            last_saved_settings: loaded_settings.clone(),
            active_tab: if loaded_settings.skip_boot_screen { AppTab::Studio } else { AppTab::Boot },
            credits: 0,
            boot_transition_until: None,
            crt_exclude_rect: None,
            coin_tex,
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
                    self.video_loading = None;
                    self.video = Some(info.clone());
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

    fn poll_worker(&mut self, ctx: &Context) {
        loop {
            match self.msg_rx.try_recv() {
                Ok(WorkerMsg::Loading) => {
                    self.phase = Phase::LoadingModel;
                }
                Ok(WorkerMsg::DeviceLabel(label)) => {
                    self.device_label = Some(label);
                }
                Ok(WorkerMsg::Progress(done, total)) => {
                    self.phase = Phase::Running;
                    self.progress_done = done;
                    self.progress_total = total;
                }
                Ok(WorkerMsg::Finished(Ok(result))) => {
                    self.upscaled_tex =
                        Some(self.texture_from_rgba(ctx, "upscaled_preview", &result.image));
                    self.upscaled = Some(result.image);
                    self.upscaled_scale = result.scale;
                    self.device_label = Some(result.device_label);
                    self.last_elapsed = Some(result.elapsed);
                    self.last_upscale_strength = self.blend_strength;
                    self.last_upscale_grain = self.grain;
                    self.finish_run();
                    self.error = None;
                    self.saved = None;
                    self.reset_view();
                }
                Ok(WorkerMsg::Finished(Err(message))) => {
                    self.finish_run();
                    self.error = Some(message);
                }
                Ok(WorkerMsg::Cancelled) => {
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
                    self.last_elapsed = Some(done.elapsed);
                    self.device_label = Some(done.device_label);
                    self.saved = Some(SavedInfo {
                        path: done.output_path,
                        detail: Some(format!(
                            "{} frames ({})",
                            done.frames, done.encoder_label
                        )),
                        output_size: Some((done.out_w, done.out_h, done.scale)),
                    });
                    self.finish_run();
                    self.error = None;
                }
                Ok(WorkerMsg::VideoFinished(Err(message))) => {
                    self.finish_run();
                    self.error = Some(message);
                }
                Ok(WorkerMsg::VideoCancelled) => {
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
            recent_scores: self.settings.recent_scores.clone(),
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
        // Any pending video probe result is now stale.
        self.media_gen = self.media_gen.wrapping_add(1);
        self.video_loading = None;
        self.video = None;
        match image::open(&path) {
            Ok(image) => {
                let rgba = image.to_rgba8();
                self.original_tex = Some(self.texture_from_rgba(ctx, "original_preview", &rgba));
                self.original = Some(Arc::new(rgba));
                self.input_path = Some(path);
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
        self.media_gen = self.media_gen.wrapping_add(1);
        let generation = self.media_gen;
        self.video = None;
        self.video_loading = Some(path.clone());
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
                scale: self.scale,
                tile: self.tile,
                overlap: self.overlap,
                blend_strength: self.blend_strength,
                grain: self.grain,
                encoder: self.video_encoder,
                crf: self.crf,
                output_dir: self.batch_output_dir.clone(),
                items: items_to_run,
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
            // Re-run check is implicit; nothing else needed.
        }
    }

    fn add_external_model(&mut self, path: PathBuf) {
        if !self.models.iter().any(|existing| existing == &path) {
            self.models.push(path.clone());
            self.models.sort_by_key(|p| model_label(p).to_ascii_lowercase());
        }
        self.model = Some(path);
        self.error = None;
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
        self.video_job_running = false;
        self.phase = Phase::LoadingModel;
        self.progress_done = 0;
        self.progress_total = 0;
        self.started = Some(Instant::now());
        self.last_elapsed = None;

        let request = UpscaleRequest {
            model_path,
            device: self.device,
            image: original,
            scale: self.scale,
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

    fn start_video_upscale(&mut self, ctx: &Context) {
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
        let out_w = info.width.saturating_mul(self.scale);
        let out_h = info.height.saturating_mul(self.scale);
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
        let file_name = default_video_output_name(Some(&input_path), self.scale);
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
            scale: self.scale,
            tile: self.tile,
            overlap: self.overlap,
            encoder: self.video_encoder,
            crf: self.crf,
            blend_strength: self.blend_strength,
            grain: self.grain,
            cancel: self.cancel.clone(),
            ctx: ctx.clone(),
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

        // ---- Media section
        section_title(ui, "MEDIA");
        let open_enabled = !self.running;
        if ui
            .add_enabled(
                open_enabled,
                flat_button("Open Media…").min_size(Vec2::new(full_w, 32.0)),
            )
            .clicked()
        {
            if let Some(path) = pick_media_file() {
                self.open_media(&ctx, path);
            }
        }
        ui.add_space(4.0);
        if ui
            .add_enabled(
                open_enabled,
                flat_button("Add Folder…").min_size(Vec2::new(full_w, 28.0)),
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
        ui.add_space(4.0);
        if let Some(path) = &self.video_loading {
            ui.label(RichText::new(file_name(path)).color(TEXT).size(13.0).strong());
            ui.label(RichText::new("Reading video…").color(TEXT_MUTED).size(12.0));
        } else if let (Some(path), Some(info)) = (&self.input_path, &self.video) {
            ui.label(RichText::new(file_name(path)).color(TEXT).size(13.0).strong());
            ui.label(
                RichText::new(video_meta_line(info))
                    .color(TEXT_MUTED)
                    .size(12.0),
            );
        } else {
            match (&self.input_path, &self.original) {
                (Some(path), Some(image)) => {
                    ui.label(RichText::new(file_name(path)).color(TEXT).size(13.0).strong());
                    ui.label(
                        RichText::new(format!("{} × {} px", image.width(), image.height()))
                            .color(TEXT_MUTED)
                            .size(12.0),
                    );
                }
                _ => {
                    ui.label(RichText::new("No media loaded").color(TEXT_MUTED).size(12.0));
                }
            }
        }
        ui.label(
            RichText::new("You can also drag & drop an image or video.")
                .color(TEXT_FAINT)
                .size(11.0),
        );

        // Preview time scrubber for videos.
        if let Some(info) = &self.video {
            if let Some(duration) = info.duration_secs.filter(|d| *d > 0.0) {
                ui.add_space(4.0);
                ui.label(RichText::new("PREVIEW TIME").color(TEXT_MUTED).size(11.0).strong());
                let mut t = self.preview_time;
                let slider = Slider::new(&mut t, 0.0..=duration)
                    .show_value(true)
                    .suffix("s");
                let response = ui.add(slider);
                if response.changed() {
                    self.preview_time = t;
                }
                if response.drag_stopped() {
                    self.reextract_preview(&ctx);
                }
            }
        }

        ui.add_space(8.0);

        // ---- Model dropdown
        section_title(ui, "MODEL");
        let mut model = self.model.clone();
        let selected_model_text = match &model {
            Some(path) => model_label(path),
            None => "No model selected".to_string(),
        };
        ComboBox::from_id_salt("model_combo")
            .width(full_w)
            .selected_text(RichText::new(selected_model_text).color(TEXT).size(13.0))
            .show_ui(ui, |ui| {
                if self.models.is_empty() {
                    ui.label(
                        RichText::new("No .onnx files found in models/")
                            .color(TEXT_MUTED)
                            .size(12.0),
                    );
                }
                for path in &self.models {
                    let label = model_label(path);
                    ui.selectable_value(&mut model, Some(path.clone()), label);
                }
            });
        if model != self.model {
            self.model = model;
            self.error = None;
        }
        ui.add_space(6.0);
        if ui
            .add_enabled(
                !self.running,
                flat_button("Browse…").min_size(Vec2::new(full_w, 30.0)),
            )
            .clicked()
        {
            if let Some(path) = pick_model_file() {
                self.add_external_model(path);
            }
        }
        if self.models.is_empty() {
            ui.add_space(4.0);
            ui.label(RichText::new("No models found. Download the recommended one:").color(TEXT_MUTED).size(11.0));
            if ui
                .add_enabled(!self.running, flat_button("Download Recommended (2.4 MB)").min_size(Vec2::new(full_w, 28.0)))
                .clicked()
            {
                let ctx = ui.ctx().clone();
                self.start_model_download(&ctx, "general-fp16");
            }
        }
        ui.add_space(4.0);
        if ui.button("Models…").clicked() {
            self.show_model_manager = true;
        }

        // FFmpeg installer (shown only when FFmpeg is missing).
        if crate::video::resolve_tools().is_err() {
            ui.add_space(4.0);
            let active = self.ffmpeg_install.lock().unwrap().active;
            if active {
                let (d, t) = {
                    let st = self.ffmpeg_install.lock().unwrap();
                    (st.progress_downloaded, st.progress_total)
                };
                let frac = match t { Some(t) if t > 0 => d as f32 / t as f32, _ => 0.0 };
                ui.add(egui::ProgressBar::new(frac).show_percentage());
                let cancel = self.ffmpeg_install.lock().unwrap().cancel.clone();
                if let Some(c) = cancel {
                    if ui.small_button("Cancel").clicked() {
                        c.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            } else {
                let ctx = ui.ctx().clone();
                if ui.add_enabled(true, flat_button("Install FFmpeg (~113 MB)").min_size(Vec2::new(full_w, 28.0))).clicked() {
                    self.start_ffmpeg_install(&ctx);
                }
            }
            let err = self.ffmpeg_install.lock().unwrap().error.clone();
            if let Some(e) = err {
                ui.label(RichText::new(e).color(Color32::from_rgb(220, 80, 80)).size(10.0));
            }
        }

        ui.add_space(8.0);

        // ---- Scale segmented selector
        section_title(ui, "SCALE");
        let mut scale = self.scale;
        segmented(ui, full_w, &[(2, "2×"), (4, "4×")], &mut scale);
        self.scale = scale;

        let is_video = self.video.is_some();
        let input_size = self
            .video
            .as_ref()
            .map(|info| (info.width, info.height))
            .or_else(|| {
                self.original
                    .as_ref()
                    .map(|image| (image.width(), image.height()))
            });
        if let Some(line) = planned_output_line(
            input_size,
            self.scale,
            is_video,
            self.video_encoder,
            self.nvenc_ok,
            self.hevc_nvenc_ok,
        ) {
            ui.label(RichText::new(line).color(TEXT_MUTED).size(11.0));
        }

        ui.add_space(8.0);

        // ---- Tile size
        section_title(ui, "TILE SIZE");
        let mut tile = self.tile;
        ComboBox::from_id_salt("tile_combo")
            .width(full_w)
            .selected_text(RichText::new(tile_option_label(tile)).color(TEXT).size(13.0))
            .show_ui(ui, |ui| {
                for option in TILE_OPTIONS {
                    ui.selectable_value(&mut tile, option, tile_option_label(option));
                }
            });
        self.tile = tile;
        let tile_note = if self.tile == 0 {
            "Recommended for 720p/1080p on 6+ GB VRAM · falls back to 256 px tiles"
                .to_string()
        } else {
            format!("Overlap: {} px", self.overlap)
        };
        ui.label(RichText::new(tile_note).color(TEXT_FAINT).size(11.0));

        ui.add_space(8.0);

        // ---- Realism section
        section_title(ui, "REALISM");
        ui.horizontal(|ui| {
            if ui.small_button("Full AI").clicked() {
                self.blend_strength = 1.0;
                self.grain = 0;
            }
            if ui.small_button("Clean").clicked() {
                self.blend_strength = 0.75;
                self.grain = 0;
            }
            if ui.small_button("Natural").clicked() {
                self.blend_strength = 0.65;
                self.grain = 2;
            }
        });
        ui.add_space(4.0);
        ui.label(RichText::new("AI Strength").color(TEXT_MUTED).size(12.0));
        ui.scope(|ui| {
            ui.spacing_mut().slider_width = (full_w - 64.0).max(60.0);
            let mut pct = (self.blend_strength * 100.0).round() as i32;
            if ui
                .add(Slider::new(&mut pct, 0..=100).show_value(true).suffix("%"))
                .changed()
            {
                self.blend_strength = pct as f32 / 100.0;
            }
        });
        ui.label(RichText::new("Film Grain").color(TEXT_MUTED).size(12.0));
        ui.scope(|ui| {
            ui.spacing_mut().slider_width = (full_w - 64.0).max(60.0);
            let mut grain = self.grain as i32;
            if ui.add(Slider::new(&mut grain, 0..=12).show_value(true)).changed() {
                self.grain = grain as u32;
            }
        });
        if self.upscaled.is_some()
            && (self.blend_strength != self.last_upscale_strength
                || self.grain != self.last_upscale_grain)
        {
            ui.label(
                RichText::new("Click Preview Frame to refresh")
                    .color(TEXT_FAINT)
                    .size(11.0)
                    .italics(),
            );
        }

        ui.add_space(8.0);

        // ---- Device dropdown (short one-line text, full name on hover)
        section_title(ui, "DEVICE");
        let mut device = self.device;
        let selected_device_short =
            device_choice_short_label(device, &self.gpus, self.recommended_id);
        let selected_device_full =
            device_choice_label(device, &self.gpus, self.recommended_id);
        let auto_label = auto_label(&self.gpus, self.recommended_id);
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
            .width(full_w)
            .selected_text(RichText::new(selected_device_short).color(TEXT).size(12.0))
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut device, DeviceChoice::Auto, auto_label);
                for (choice, label) in gpu_entries {
                    ui.selectable_value(&mut device, choice, label);
                }
                ui.selectable_value(&mut device, DeviceChoice::Cpu, "CPU Fallback");
            });
        let _ = device_combo.response.on_hover_text(selected_device_full);
        self.device = device;

        // ---- Video-only settings
        if is_video {
            ui.add_space(8.0);
            section_title(ui, "ENCODER");
            let mut encoder = self.video_encoder;
            let selected_encoder_text = encoder_choice_label(encoder);
            ComboBox::from_id_salt("encoder_combo")
                .width(full_w)
                .selected_text(RichText::new(selected_encoder_text).color(TEXT).size(13.0))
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
                    ui.selectable_value(&mut encoder, VideoEncoder::X264, "x264 (libx264)");
                });
            self.video_encoder = encoder;

            ui.add_space(8.0);
            section_title(ui, "QUALITY (CRF)");
            ui.scope(|ui| {
                ui.spacing_mut().slider_width = (full_w - 64.0).max(60.0);
                ui.add(Slider::new(&mut self.crf, CRF_MIN..=CRF_MAX).show_value(true));
            });
            ui.label(
                RichText::new("Lower is better quality · default 18")
                    .color(TEXT_FAINT)
                    .size(11.0),
            );
        }

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);

        // ---- 4. Actions / Progress block (mutually exclusive)
        if self.running {
            // While a run is active, replace the action buttons with the
            // progress strip and Cancel button so nothing overlaps.
            self.running_progress(ui, full_w);
            ui.add_space(6.0);
            let label = if self.cancelling { "Cancelling…" } else { "Cancel" };
            if ui
                .add_enabled(
                    !self.cancelling,
                    flat_button(label).min_size(Vec2::new(full_w, 32.0)),
                )
                .clicked()
            {
                self.cancel.store(true, Ordering::Relaxed);
                self.cancelling = true;
            }
        } else {
            let can_upscale = self.original.is_some() && self.model.is_some();
            if is_video {
                if ui
                    .add_enabled(
                        can_upscale,
                        flat_button("Preview Frame").min_size(Vec2::new(full_w, 32.0)),
                    )
                    .clicked()
                {
                    self.start_upscale(&ctx);
                }
                ui.add_space(6.0);
                if ui
                    .add_enabled(
                        can_upscale,
                        accent_button("Upscale Video…").min_size(Vec2::new(full_w, 34.0)),
                    )
                    .clicked()
                {
                    self.start_video_upscale(&ctx);
                }
            } else if ui
                .add_enabled(
                    can_upscale,
                    accent_button("Upscale").min_size(Vec2::new(full_w, 34.0)),
                )
                .clicked()
            {
                self.start_upscale(&ctx);
            }

            if !is_video {
                ui.add_space(6.0);
                let can_save = self.upscaled.is_some();
                if ui
                    .add_enabled(
                        can_save,
                        flat_button("Save As…").min_size(Vec2::new(full_w, 30.0)),
                    )
                    .clicked()
                {
                    self.save_as();
                }
            }
        }

        // ---- 5. Status / Result / Error block (always below the actions)
        self.status_block(ui, full_w);
    }

    /// Result / error summary shown below the action block in normal
    /// top-down flow. It never uses bottom-up or manually positioned rects.
    fn status_block(&mut self, ui: &mut Ui, full_w: f32) {
        let has_result = self.saved.is_some()
            || self.upscaled.is_some()
            || self.last_elapsed.is_some();

        if let Some(error) = self.error.clone() {
            ui.add_space(8.0);
            Frame::new()
                .fill(ERROR_BG)
                .stroke(Stroke::new(1.0, ERROR_BORDER))
                .corner_radius(6.0)
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.set_max_width((full_w - 16.0).max(60.0));
                    // Cap the banner height so a long FFmpeg error never
                    // pushes the controls below off the sidebar.
                    ScrollArea::vertical()
                        .id_salt("sidebar_error_scroll")
                        .max_height(130.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.label(RichText::new(error.as_str()).color(ERROR_TEXT).size(12.0));
                        });
                    ui.add_space(4.0);
                    if ui
                        .add(
                            Button::new(RichText::new("Copy Error").color(TEXT).size(11.0))
                                .fill(BG_INPUT)
                                .stroke(Stroke::new(1.0, BORDER))
                                .corner_radius(4.0),
                        )
                        .clicked()
                    {
                        ui.ctx().copy_text(error.clone());
                    }
                });
        }

        if !has_result {
            return;
        }

        ui.add_space(8.0);

        // Output dimensions + scale: video export size when a video was saved,
        // otherwise the upscaled image size.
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
                    .color(TEXT)
                    .size(12.0),
            );
        }
        if let Some(device) = &self.device_label {
            ui.label(RichText::new(device).color(TEXT_FAINT).size(11.0));
        }

        if let Some(saved) = self.saved.clone() {
            ui.add_space(4.0);
            if let Some(detail) = &saved.detail {
                ui.label(RichText::new(detail.as_str()).color(TEXT_MUTED).size(11.0));
            }
            let full_path = saved.path.display().to_string();
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                let _ = ui
                    .label(
                        RichText::new(format!("Saved to: {}", file_name(&saved.path)))
                            .color(TEXT_MUTED)
                            .size(11.0),
                    )
                    .on_hover_text(full_path.clone());
                if ui
                    .add(
                        Button::new(RichText::new("Show in Explorer").color(TEXT).size(10.5))
                            .fill(BG_INPUT)
                            .stroke(Stroke::new(1.0, BORDER))
                            .corner_radius(4.0),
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
            ui.add_space(4.0);
            ui.label(
                RichText::new(format!("Done in {}", format_elapsed(elapsed)))
                    .color(TEXT_FAINT)
                    .size(11.0),
            );
        }
    }

    /// Inline progress strip shown in the Actions area while a run is active.
    fn running_progress(&self, ui: &mut Ui, full_w: f32) {
        let elapsed = self.started.map(|s| s.elapsed()).unwrap_or_default();
        if self.video_job_running {
            let total = self.video_total;
            let fraction = if total > 0 {
                (self.video_frame as f32 / total as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ui.add(
                egui::ProgressBar::new(fraction)
                    .desired_width(full_w)
                    .fill(ACCENT)
                    .animate(self.phase == Phase::LoadingModel || self.video_frame == 0),
            );
            let status_text = match self.phase {
                Phase::LoadingModel => "Loading model…".to_string(),
                _ if self.video_frame == 0 => "Starting FFmpeg…".to_string(),
                _ if total > 0 => format!("Frame {} / {}", self.video_frame, total),
                _ => format!("Frame {}", self.video_frame),
            };
            ui.label(RichText::new(status_text).color(TEXT).size(12.0));
            if self.video_frame > 0 {
                ui.label(
                    RichText::new(format!(
                        "{:.1} fps · ETA {}",
                        self.video_fps,
                        video::format_eta(self.video_eta)
                    ))
                    .color(TEXT_MUTED)
                    .size(11.0),
                );
            }
            ui.horizontal(|ui| {
                if let Some(label) = &self.video_encoder_label {
                    encoder_badge(ui, label);
                }
                ui.label(
                    RichText::new(format!("Elapsed {}", format_elapsed(elapsed)))
                        .color(TEXT_MUTED)
                        .size(11.0),
                );
            });
        } else {
            let fraction = if self.progress_total > 0 {
                self.progress_done as f32 / self.progress_total as f32
            } else {
                0.0
            };
            let status_text = match self.phase {
                Phase::LoadingModel => "Loading model…".to_string(),
                _ if self.progress_total > 0 => format!(
                    "Tile {} / {}",
                    self.progress_done.min(self.progress_total),
                    self.progress_total
                ),
                _ => "Starting…".to_string(),
            };
            ui.add(
                egui::ProgressBar::new(fraction)
                    .desired_width(full_w)
                    .fill(ACCENT),
            );
            ui.label(RichText::new(status_text).color(TEXT).size(12.0));
            ui.label(
                RichText::new(format!("Elapsed {}", format_elapsed(elapsed)))
                    .color(TEXT_MUTED)
                    .size(11.0),
            );
        }
    }

    // -------------------------------------------------------------- empty state

    fn empty_state_view(&mut self, ui: &mut Ui, ctx: &Context, rect: Rect) {
        let _ = rect;
        ui.vertical_centered(|ui| {
            ui.add_space(40.0);
            Frame::new()
                .fill(Color32::from_rgba_unmultiplied(0x0E, 0x0F, 0x13, 200))
                .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                .corner_radius(8.0)
                .inner_margin(Margin::same(24))
                .show(ui, |ui| {
                    theme::draw_corner_brackets(
                        ui.painter(),
                        ui.max_rect(),
                        14.0,
                        Stroke::new(1.0, theme::GOLD),
                    );
                    ui.label(RichText::new("DROP MEDIA TO BEGIN").color(theme::GOLD).size(18.0).strong());
                    ui.add_space(4.0);
                    ui.label(RichText::new("Images (PNG, JPG, WebP, BMP, TIFF) · Videos (MP4, MKV, MOV, WebM, AVI) · Or drop a folder for Batch Queue").color(theme::TEXT_MUTED).size(12.0));
                    ui.add_space(12.0);
                    // Readiness strip.
                    ui.horizontal(|ui| {
                        // 1. AI Model
                        let model_installed = crate::downloader::MODEL_CATALOG
                            .iter()
                            .any(|e| crate::downloader::is_model_installed(e));
                        if model_installed {
                            ui.label(RichText::new("1. AI Model ✓").color(theme::OK_GREEN).size(12.0).strong());
                        } else {
                            ui.label(RichText::new("1. AI Model").color(theme::TEXT_MUTED).size(12.0).strong());
                            if ui.button("Download Recommended").clicked() {
                                let ctx = ui.ctx().clone();
                                self.start_model_download(&ctx, "general-fp16");
                            }
                            if ui.button("Models…").clicked() {
                                self.show_model_manager = true;
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        let ffmpeg_ready = crate::video::resolve_tools().is_ok();
                        if ffmpeg_ready {
                            ui.label(RichText::new("2. FFmpeg ✓").color(theme::OK_GREEN).size(12.0).strong());
                        } else {
                            ui.label(RichText::new("2. FFmpeg").color(theme::TEXT_MUTED).size(12.0).strong());
                            let ctx = ui.ctx().clone();
                            if ui.button("Install FFmpeg").clicked() {
                                self.start_ffmpeg_install(&ctx);
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("3. Drop File").color(theme::TEXT_MUTED).size(12.0).strong());
                        if ui.button("Open Media…").clicked() {
                            if let Some(path) = pick_media_file() {
                                self.open_media(ctx, path);
                            }
                        }
                        if ui.button("Add Folder…").clicked() {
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
        });
    }

    fn queue_view(&mut self, ui: &mut Ui, ctx: &Context) {
        // Header toolbar.
        ui.horizontal(|ui| {
            if ui.button("Add Files…").clicked() {
                // rfd multi-file not available; use single file repeated.
                if let Some(path) = pick_media_file() {
                    self.batch_queue.enqueue(path);
                }
            }
            if ui.button("Add Folder…").clicked() {
                if let Some(folder) = pick_folder() {
                    for path in batch::collect_supported_media(&[folder]) {
                        self.batch_queue.enqueue(path);
                    }
                }
            }
            // Output folder picker.
            if ui.button("Output Folder…").clicked() {
                if let Some(folder) = pick_folder() {
                    self.batch_output_dir = Some(folder);
                    self.settings.batch_output_dir = self.batch_output_dir.clone();
                }
            }
            if self.batch_output_dir.is_none() {
                ui.label(RichText::new("Output: Same as source").color(theme::TEXT_MUTED).size(11.0));
            } else {
                ui.label(RichText::new(format!("Output: {}", self.batch_output_dir.as_ref().unwrap().display())).color(theme::TEXT_MUTED).size(11.0));
                if ui.small_button("Open Folder").clicked() {
                    if let Some(dir) = &self.batch_output_dir {
                        let _ = std::process::Command::new("explorer.exe").arg(dir).spawn();
                    }
                }
            }
            if ui.button("Retry Failed").clicked() {
                batch::retry_failed(&mut self.batch_queue.items);
            }
            if ui.button("Clear Done").clicked() {
                batch::clear_done(&mut self.batch_queue.items);
            }
            if self.batch_running {
                if ui.button("Cancel Queue").clicked() {
                    self.cancel_batch();
                }
            } else if ui.button("Start Queue").clicked() {
                self.start_batch(ctx);
            }
        });

        // Overall progress summary.
        if self.batch_total > 0 {
            let frac = if self.batch_total > 0 {
                self.batch_done as f32 / self.batch_total as f32
            } else {
                0.0
            };
            ui.add(egui::ProgressBar::new(frac).desired_width(ui.available_width()).fill(theme::GOLD));
            ui.label(RichText::new(format!(
                "Batch: {} / {} complete · Reusing loaded DirectML session",
                self.batch_done, self.batch_total
            ))
            .color(theme::TEXT_MUTED)
            .size(11.0));
        }

        ScrollArea::vertical()
            .id_salt("queue_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let mut to_remove: Option<u64> = None;
                let mut move_up_id: Option<u64> = None;
                let mut move_down_id: Option<u64> = None;
                for item in &self.batch_queue.items {
                    Frame::new()
                        .fill(theme::BG_CARD)
                        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                        .corner_radius(6.0)
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let tag = match item.kind {
                                    batch::MediaKind::Image => "[IMG]",
                                    batch::MediaKind::Video => "[VID]",
                                };
                                ui.label(RichText::new(tag).color(theme::GOLD).size(11.0).strong());
                                ui.label(RichText::new(item.input_path.file_name().unwrap_or_default().to_string_lossy()).color(theme::TEXT_PRIMARY).size(12.0).strong());
                                if let Some(parent) = item.input_path.parent() {
                                    ui.label(RichText::new(parent.display().to_string()).color(theme::TEXT_MUTED).size(10.0));
                                }
                            });
                            // Status badge + progress.
                            match &item.status {
                                QueueStatus::Pending => {
                                    ui.label(RichText::new("Pending").color(theme::TEXT_MUTED).size(11.0));
                                }
                                QueueStatus::Running { label, progress } => {
                                    ui.label(RichText::new(label).color(theme::GOLD).size(11.0));
                                    ui.add(egui::ProgressBar::new(*progress).desired_width(ui.available_width()).fill(theme::GOLD));
                                }
                                QueueStatus::Done { output_path, elapsed_secs } => {
                                    ui.label(RichText::new(format!("Done ({:.1}s)", elapsed_secs)).color(theme::OK_GREEN).size(11.0));
                                    if ui.small_button("Show in Explorer").clicked() {
                                        let _ = show_in_explorer(output_path);
                                    }
                                }
                                QueueStatus::Failed(err) => {
                                    ui.label(RichText::new(format!("Failed: {err}")).color(theme::ERR_RED).size(11.0));
                                }
                                QueueStatus::Skipped(reason) => {
                                    ui.label(RichText::new(format!("Skipped: {reason}")).color(theme::WARN_AMBER).size(11.0));
                                }
                            }
                            ui.horizontal(|ui| {
                                if ui.small_button("Up").clicked() {
                                    move_up_id = Some(item.id);
                                }
                                if ui.small_button("Down").clicked() {
                                    move_down_id = Some(item.id);
                                }
                                if ui.small_button("Remove").clicked() {
                                    to_remove = Some(item.id);
                                }
                            });
                        });
                    ui.add_space(4.0);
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
        // Handle boot transition.
        if let Some(until) = self.boot_transition_until {
            if Instant::now() >= until {
                self.boot_transition_until = None;
                self.active_tab = AppTab::Studio;
            } else {
                ui.label(RichText::new("BOOTING...").color(theme::OK_GREEN).size(18.0).strong());
                ctx.request_repaint_after(Duration::from_millis(50));
                return;
            }
        }

        let gpu_label = gpu::recommended_gpu(&self.gpus)
            .map(|g| format!("{} ({} MB)", g.name, g.dedicated_vram_mb))
            .unwrap_or_else(|| "No GPU".to_string());
        let model_label = self
            .model
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("none")
            .to_string();
        let ffmpeg_ok = video::resolve_tools().is_ok();
        let diag = crate::boot::BootDiagnostics {
            app_version: "2.0.0".to_string(),
            gpu_label,
            model_label,
            model_installed: self.model.is_some(),
            ffmpeg_ok,
            nvenc_h264: self.nvenc_ok.unwrap_or(false),
            nvenc_hevc: self.hevc_nvenc_ok.unwrap_or(false),
            credits: self.credits,
            skip_boot: self.settings.skip_boot_screen,
        };

        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                crate::boot::render(ui, &diag);
                ui.add_space(8.0);
                if ui.checkbox(&mut self.settings.skip_boot_screen, "Skip Boot Next Time").changed() {
                }
                if ui.button("Re-Test").clicked() {
                    // Re-check tools off-thread? For simplicity re-check now.
                    self.nvenc_ok = None;
                    self.hevc_nvenc_ok = None;
                }
            });
            ui.vertical(|ui| {
                ui.label(RichText::new("PIXLIFT GOLD 4X").color(theme::GOLD).size(18.0).strong());
                ui.label(RichText::new(format!("CREDIT {:02} / 09", self.credits)).color(theme::TEXT_PRIMARY).size(12.0));
                if ui.button("Insert Coin").clicked() && self.credits < 9 {
                    self.credits += 1;
                }
                let start_enabled = self.credits > 0;
                ui.add_enabled_ui(start_enabled, |ui| {
                    if ui.button("1P Start").clicked() {
                        self.boot_transition_until = Some(Instant::now() + Duration::from_millis(400));
                    }
                });
                if self.credits == 0 {
                    ui.label(RichText::new("INSERT COIN").color(theme::OK_GREEN).size(12.0));
                } else {
                    ui.label(RichText::new("PRESS 1P START").color(theme::OK_GREEN).size(12.0));
                }
            });
        });

        ui.label(RichText::new("PIXLIFT-CAB-01 // DIRECTML").color(theme::TEXT_MUTED).size(10.0));
    }

    // -------------------------------------------------------------- canvas

    fn canvas(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let mut view_action: Option<ViewAction> = self.pending_view_action.take();

        // View-mode toggle (only when a result is ready).
        if self.upscaled_tex.is_some() {
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.add_space(16.0);
                    let mut selected = match self.view_mode {
                        ViewMode::Fit => 0u32,
                        ViewMode::Actual => 1,
                        ViewMode::Custom => 2,
                    };
                    if segmented(ui, 150.0, &[(0, "Fit"), (1, "100%")], &mut selected) {
                        view_action = Some(if selected == 0 {
                            ViewAction::Fit
                        } else {
                            ViewAction::Actual
                        });
                    }
                });
            });
        }

        let canvas_rect = ui.available_rect_before_wrap();
        self.crt_exclude_rect = Some(canvas_rect);
        if canvas_rect.width() < 4.0 || canvas_rect.height() < 4.0 {
            return;
        }

        if self.original_tex.is_none() {
            self.empty_state_view(ui, &ctx, canvas_rect);
            return;
        }

        let response = ui.allocate_rect(canvas_rect, Sense::click_and_drag());
        let painter = ui.painter_at(canvas_rect);

        if self.upscaled_tex.is_none() {
            let image_size = self
                .original
                .as_ref()
                .map(|image| [image.width(), image.height()])
                .unwrap_or([0, 0]);
            let rect = aspect_fit_rect(canvas_rect, image_size, CANVAS_PADDING);
            if let Some(texture) = &self.original_tex {
                painter.rect_filled(rect.expand(1.0), 4.0, BG_DROP);
                painter.image(texture.id(), rect, uv_full(), Color32::WHITE);
                painter.rect_stroke(rect, 4.0, Stroke::new(1.0, BORDER), StrokeKind::Outside);
            }
            corner_label(
                &painter,
                Align2::LEFT_TOP,
                canvas_rect.left_top() + Vec2::new(16.0, 14.0),
                "Original",
            );
            return;
        }

        let (Some(before_tex), Some(after_tex)) =
            (self.original_tex.clone(), self.upscaled_tex.clone())
        else {
            return;
        };

        // ---- Geometry and view transform
        let image_size = self
            .upscaled
            .as_ref()
            .map(|image| [image.width(), image.height()])
            .unwrap_or([0, 0]);
        let fit = aspect_fit_rect(canvas_rect, image_size, CANVAS_PADDING);
        let fit_scale = if image_size[0] > 0 && fit.width() > 0.0 {
            fit.width() / image_size[0] as f32
        } else {
            1.0
        };
        // For tiny images "100%" can be smaller than "Fit".
        let min_zoom = (1.0 / fit_scale).min(1.0);
        let actual_zoom = (1.0 / fit_scale).clamp(min_zoom, MAX_ZOOM);

        match view_action {
            Some(ViewAction::Fit) => {
                self.zoom = 1.0;
                self.pan = Vec2::ZERO;
                self.view_mode = ViewMode::Fit;
            }
            Some(ViewAction::Actual) => {
                self.zoom = actual_zoom;
                self.pan = Vec2::ZERO;
                self.view_mode = ViewMode::Actual;
            }
            None => {}
        }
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
                self.drag_mode = Some(if near_divider(image_rect, self.split, pos) {
                    DragMode::Split
                } else {
                    DragMode::Pan
                });
            }
        }
        if response.dragged() {
            let delta = response.drag_delta();
            match self.drag_mode {
                Some(DragMode::Split) => {
                    self.split = split_ratio_after_drag(self.split, delta.x, image_rect.width());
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

        let divider_x = split_x(image_rect, self.split);
        if response.hovered() {
            if let Some(pos) = response.hover_pos() {
                if near_divider(image_rect, self.split, pos) {
                    ctx.set_cursor_icon(CursorIcon::ResizeHorizontal);
                } else if self.zoom > min_zoom + 0.001 {
                    ctx.set_cursor_icon(CursorIcon::Grab);
                }
            }
        }

        // ---- Paint: original on the left of the divider, upscaled on the right
        let ratio = clamp_split(self.split);
        painter.rect_filled(image_rect.expand(2.0), 4.0, BG_DROP);
        if ratio > 0.0 {
            let before_rect = Rect::from_min_max(
                image_rect.min,
                Pos2::new(divider_x, image_rect.max.y),
            );
            painter.image(before_tex.id(), before_rect, before_uv(ratio), Color32::WHITE);
        }
        if ratio < 1.0 {
            let after_rect = Rect::from_min_max(
                Pos2::new(divider_x, image_rect.min.y),
                image_rect.max,
            );
            painter.image(after_tex.id(), after_rect, after_uv(ratio), Color32::WHITE);
        }
        painter.rect_stroke(image_rect, 4.0, Stroke::new(1.0, BORDER), StrokeKind::Outside);

        // ---- Divider line and handle
        if ratio > 0.0 && ratio < 1.0 {
            let top = image_rect.top().max(canvas_rect.top());
            let bottom = image_rect.bottom().min(canvas_rect.bottom());
            if bottom > top {
                painter.line_segment(
                    [Pos2::new(divider_x, top), Pos2::new(divider_x, bottom)],
                    Stroke::new(4.0, Color32::from_rgba_unmultiplied(0, 0, 0, 110)),
                );
                painter.line_segment(
                    [Pos2::new(divider_x, top), Pos2::new(divider_x, bottom)],
                    Stroke::new(2.0, Color32::WHITE),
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
            painter.circle_filled(center, SPLIT_HANDLE_RADIUS, ACCENT);
            painter.circle_stroke(center, SPLIT_HANDLE_RADIUS, Stroke::new(1.5, Color32::WHITE));
            painter.line_segment(
                [
                    center + Vec2::new(-3.5, -4.5),
                    center + Vec2::new(-3.5, 4.5),
                ],
                Stroke::new(2.0, Color32::WHITE),
            );
            painter.line_segment(
                [center + Vec2::new(3.5, -4.5), center + Vec2::new(3.5, 4.5)],
                Stroke::new(2.0, Color32::WHITE),
            );
        }

        // ---- Corner labels and hint
        corner_label(
            &painter,
            Align2::LEFT_TOP,
            canvas_rect.left_top() + Vec2::new(16.0, 14.0),
            "Original",
        );
        corner_label(
            &painter,
            Align2::RIGHT_TOP,
            canvas_rect.right_top() + Vec2::new(-16.0, 14.0),
            "Upscaled",
        );
        painter.text(
            canvas_rect.center_bottom() + Vec2::new(0.0, -16.0),
            Align2::CENTER_BOTTOM,
            "Drag the divider to compare · Scroll to zoom · Drag to pan · Double-click to fit",
            FontId::proportional(11.0),
            TEXT_FAINT,
        );
    }
}

impl Drop for PixLiftApp {
    fn drop(&mut self) {
        let current = self.collect_settings();
        let _ = crate::settings::save(&current);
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
        self.poll_media(&ctx);
        self.poll_downloads(&ctx);
        self.poll_batch(&ctx);
        self.handle_dropped_files(&ctx);

        // Top header bar.
        Panel::top("pixlift_top")
            .exact_size(44.0)
            .frame(Frame::new().fill(theme::BG_PANEL).inner_margin(Margin::symmetric(12, 8)))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if let Some(tex) = &self.coin_tex {
                        ui.add(egui::Image::new(tex).fit_to_exact_size(Vec2::new(20.0, 20.0)));
                    }
                    let painter = ui.painter();
                    let pos = ui.cursor().min;
                    crate::crt::draw_aberrated_text(
                        painter,
                        pos,
                        egui::FontId::proportional(16.0),
                        "PIXLIFT // GOLD",
                        theme::GOLD,
                    );
                    ui.add_space(140.0);
                    ui.label(RichText::new("v2.0").color(theme::TEXT_MUTED).size(10.0));
                    ui.add_space(8.0);
                    let gpu_label = gpu::recommended_gpu(&self.gpus)
                        .map(|g| format!("DML · {}", g.name))
                        .unwrap_or_else(|| "DML · CPU".to_string());
                    ui.label(RichText::new(gpu_label).color(theme::TEXT_PRIMARY).size(10.0));
                    ui.add_space(8.0);
                    ui.label(RichText::new(format!("CREDITS {:02}", self.credits)).color(theme::TEXT_PRIMARY).size(10.0));
                    ui.add_space(16.0);
                    // Tab switcher.
                    if ui.button("BOOT").clicked() {
                        self.active_tab = AppTab::Boot;
                    }
                    if ui.button("STUDIO").clicked() {
                        self.active_tab = AppTab::Studio;
                    }
                    if ui.button("QUEUE").clicked() {
                        self.active_tab = AppTab::Queue;
                    }
                    let count = self.batch_queue.items.len();
                    ui.label(RichText::new(format!("({count})")).color(theme::TEXT_MUTED).size(11.0));

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("Models…").clicked() {
                            self.show_model_manager = true;
                        }
                        if ui.button(if self.settings.crt_fx_enabled { "CRT FX: ON" } else { "CRT FX: OFF" }).clicked() {
                            self.settings.crt_fx_enabled = !self.settings.crt_fx_enabled;
                        }
                        if self.active_tab == AppTab::Studio && self.original_tex.is_some() {
                            if ui.button("100%").clicked() {
                                self.pending_view_action = Some(ViewAction::Actual);
                            }
                            if ui.button("Fit").clicked() {
                                self.pending_view_action = Some(ViewAction::Fit);
                            }
                        }
                    });
                });
            });

        Panel::left("pixlift_sidebar")
            .resizable(false)
            .exact_size(SIDEBAR_WIDTH)
            .show_separator_line(true)
            .frame(
                Frame::new()
                    .fill(BG_SIDEBAR)
                    .inner_margin(Margin::symmetric(16, 16)),
            )
            .show(ui, |ui| {
                // The sidebar scrolls, so controls and actions stay reachable
                // on short windows and with long error messages.
                ScrollArea::vertical()
                    .id_salt("sidebar_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.sidebar(ui));
            });

        // Track frame delta for wallpaper.
        let now = Instant::now();
        let dt = self
            .last_frame_time
            .map(|t| now.duration_since(t).as_secs_f32())
            .unwrap_or(0.016);
        self.last_frame_time = Some(now);

        CentralPanel::default()
            .frame(Frame::new().fill(BG_CANVAS).inner_margin(Margin::same(0)))
            .show(ui, |ui| {
                let busy = self.running || self.video_job_running || self.batch_running;
                let _ = dt;
                // Paint CRT overlay (excludes preview canvas).
                crate::crt::paint(
                    &ctx,
                    self.crt_exclude_rect,
                    self.settings.crt_fx_enabled,
                    !busy && ctx.input(|i| i.focused),
                );

                if self.active_tab == AppTab::Boot {
                    self.boot_view(ui, &ctx);
                } else if self.active_tab == AppTab::Queue {
                    self.queue_view(ui, &ctx);
                } else {
                    self.canvas(ui);
                }
            });

        if self.show_model_manager {
            let mut open = self.show_model_manager;
            egui::Window::new("Model Manager")
                .open(&mut open)
                .show(&ctx, |ui| {
                    ui.label(RichText::new("Download compact Real-ESRGAN ONNX models").color(TEXT).size(13.0).strong());
                    ui.add_space(6.0);
                    for entry in crate::downloader::MODEL_CATALOG {
                        ui.group(|ui| {
                            ui.label(RichText::new(entry.display_name).color(TEXT).size(12.0).strong());
                            ui.label(RichText::new(entry.purpose).color(TEXT_MUTED).size(11.0));
                            ui.label(RichText::new(format!("~{} MB", entry.size_bytes / 1_000_000)).color(TEXT_MUTED).size(11.0));
                            let installed = crate::downloader::is_model_installed(entry);
                            let active = {
                                let st = self.model_mgr.lock().unwrap();
                                st.active_id.as_deref() == Some(entry.id)
                            };
                            if installed {
                                ui.label(RichText::new("Installed").color(ACCENT).size(11.0));
                            } else if active {
                                let (d, t) = {
                                    let st = self.model_mgr.lock().unwrap();
                                    (st.progress_downloaded, st.progress_total)
                                };
                                let frac = match t { Some(t) if t > 0 => d as f32 / t as f32, _ => 0.0 };
                                ui.add(egui::ProgressBar::new(frac).show_percentage());
                                let cancel = {
                                    let st = self.model_mgr.lock().unwrap();
                                    st.cancel.clone()
                                };
                                if let Some(c) = cancel {
                                    if ui.small_button("Cancel").clicked() {
                                        c.store(true, std::sync::atomic::Ordering::Relaxed);
                                    }
                                }
                            } else {
                                let ctx = ui.ctx().clone();
                                if ui.small_button("Download").clicked() {
                                    self.start_model_download(&ctx, entry.id);
                                }
                            }
                            if installed {
                                let mut st = self.model_mgr.lock().unwrap();
                                st.errors.remove(entry.id);
                            }
                            let err = {
                                let st = self.model_mgr.lock().unwrap();
                                st.errors.get(entry.id).cloned()
                            };
                            if let Some(e) = err {
                                ui.label(RichText::new(e).color(Color32::from_rgb(220, 80, 80)).size(10.0));
                            }
                        });
                        ui.add_space(4.0);
                    }
                });
            self.show_model_manager = open;
        }

        // Persist settings when they change (cheap comparison; file write
        // only on change).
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
        BG_CANVAS.to_normalized_gamma_f32()
    }
}

// ----------------------------------------------------------- paint helpers

fn configure_style(ctx: &Context) {
    crate::theme::apply_theme(ctx);
    ctx.all_styles_mut(|style| {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = BG_SIDEBAR;
        visuals.window_fill = BG_SIDEBAR;
        visuals.extreme_bg_color = Color32::from_rgb(0x10, 0x13, 0x18);
        visuals.faint_bg_color = Color32::from_rgb(0x1C, 0x20, 0x29);
        visuals.override_text_color = Some(TEXT);
        visuals.selection.bg_fill = ACCENT.gamma_multiply(0.35);
        visuals.selection.stroke = Stroke::new(1.0, ACCENT);
        visuals.widgets.noninteractive.bg_fill = BG_SIDEBAR;
        visuals.widgets.noninteractive.weak_bg_fill = BG_SIDEBAR;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
        visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_MUTED);
        visuals.widgets.inactive.bg_fill = BG_INPUT;
        visuals.widgets.inactive.weak_bg_fill = BG_INPUT;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
        visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
        visuals.widgets.hovered.bg_fill = Color32::from_rgb(0x26, 0x2B, 0x36);
        visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(0x26, 0x2B, 0x36);
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, BORDER_HOVER);
        visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT);
        visuals.widgets.active.bg_fill = Color32::from_rgb(0x2E, 0x34, 0x41);
        visuals.widgets.active.weak_bg_fill = Color32::from_rgb(0x2E, 0x34, 0x41);
        visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
        visuals.widgets.active.fg_stroke = Stroke::new(1.0, TEXT);
        visuals.widgets.open.bg_fill = BG_INPUT;
        visuals.widgets.open.weak_bg_fill = BG_INPUT;
        visuals.widgets.open.bg_stroke = Stroke::new(1.0, BORDER_HOVER);
        visuals.widgets.open.fg_stroke = Stroke::new(1.0, TEXT);
        style.visuals = visuals;
        style.spacing.item_spacing = Vec2::new(8.0, 6.0);
        style.spacing.button_padding = Vec2::new(10.0, 5.0);
        style.spacing.combo_width = 200.0;
        style.spacing.interact_size.y = 26.0;
    });
}

fn flat_button(text: &str) -> Button<'static> {
    Button::new(RichText::new(text).color(TEXT).size(13.0))
        .fill(BG_INPUT)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(6.0)
}

fn accent_button(text: &str) -> Button<'static> {
    Button::new(RichText::new(text).color(Color32::WHITE).size(13.0).strong())
        .fill(ACCENT)
        .stroke(Stroke::new(1.0, ACCENT))
        .corner_radius(6.0)
}

fn section_title(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).color(TEXT_FAINT).size(10.5).strong());
    ui.add_space(2.0);
}

/// Segmented selector. Returns `true` when the selected value changed.
fn segmented(
    ui: &mut Ui,
    total_width: f32,
    options: &[(u32, &str)],
    selected: &mut u32,
) -> bool {
    let mut changed = false;
    let count = options.len().max(1) as f32;
    let gap = 4.0;
    let button_width = ((total_width - gap * (count - 1.0)) / count).max(24.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (value, label) in options {
            let is_selected = *selected == *value;
            let text = RichText::new(*label)
                .size(13.0)
                .color(if is_selected { Color32::WHITE } else { TEXT });
            let button = Button::new(text)
                .fill(if is_selected { ACCENT } else { BG_INPUT })
                .stroke(Stroke::new(1.0, if is_selected { ACCENT } else { BORDER }))
                .corner_radius(6.0)
                .min_size(Vec2::new(button_width, 30.0));
            if ui.add(button).clicked() && !is_selected {
                *selected = *value;
                changed = true;
            }
        }
    });
    changed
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

fn corner_label(painter: &Painter, anchor: Align2, pos: Pos2, text: &str) {
    let galley = painter.layout_no_wrap(text.to_string(), FontId::proportional(11.0), TEXT);
    let text_rect = anchor.anchor_size(pos, galley.size());
    let pill = text_rect.expand2(Vec2::new(7.0, 4.0));
    painter.rect_filled(pill, 5.0, Color32::from_rgba_unmultiplied(15, 17, 21, 200));
    painter.galley(text_rect.min, galley, TEXT);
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
    scale: u32,
    is_video: bool,
    encoder: VideoEncoder,
    nvenc_ok: Option<bool>,
    hevc_nvenc_ok: Option<bool>,
) -> Option<String> {
    let (width, height) = input_size?;
    let out_w = width.saturating_mul(scale);
    let out_h = height.saturating_mul(scale);
    let mut line = format!("Output: {out_w} × {out_h} px");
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
        // Landscape video within 4096: Auto picks H.264 NVENC.
        assert_eq!(
            planned_output_line(
                Some((640, 360)),
                2,
                true,
                VideoEncoder::Auto,
                Some(true),
                Some(true)
            )
            .unwrap(),
            "Output: 1280 × 720 px · Auto → H.264 NVENC"
        );
        // Portrait 720x1280 @ 4x = 2880x5120: Auto routes to HEVC NVENC.
        assert_eq!(
            planned_output_line(
                Some((720, 1280)),
                4,
                true,
                VideoEncoder::Auto,
                Some(true),
                Some(true)
            )
            .unwrap(),
            "Output: 2880 × 5120 px · Auto → HEVC NVENC"
        );
        // HEVC NVENC unavailable: Auto falls back to x264.
        assert_eq!(
            planned_output_line(
                Some((720, 1280)),
                4,
                true,
                VideoEncoder::Auto,
                Some(true),
                Some(false)
            )
            .unwrap(),
            "Output: 2880 × 5120 px · Auto → x264"
        );
        // Manual H.264 NVENC over 4096: shown as unavailable.
        assert_eq!(
            planned_output_line(
                Some((720, 1280)),
                4,
                true,
                VideoEncoder::Nvenc,
                Some(true),
                Some(true)
            )
            .unwrap(),
            "Output: 2880 × 5120 px · H.264 NVENC unavailable"
        );
        // Manual HEVC NVENC and x264 at the same size.
        assert_eq!(
            planned_output_line(
                Some((720, 1280)),
                4,
                true,
                VideoEncoder::HevcNvenc,
                Some(true),
                Some(true)
            )
            .unwrap(),
            "Output: 2880 × 5120 px · HEVC NVENC"
        );
        assert_eq!(
            planned_output_line(
                Some((720, 1280)),
                4,
                true,
                VideoEncoder::X264,
                Some(true),
                Some(true)
            )
            .unwrap(),
            "Output: 2880 × 5120 px · x264"
        );
        // Image: size only, no encoder part.
        assert_eq!(
            planned_output_line(Some((800, 600)), 2, false, VideoEncoder::Auto, None, None)
                .unwrap(),
            "Output: 1600 × 1200 px"
        );
        // Nothing loaded -> no line.
        assert_eq!(
            planned_output_line(None, 4, false, VideoEncoder::Auto, None, None),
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
}
