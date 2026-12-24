//! Zero-temp-file FFmpeg video pipeline for PixLift.
//!
//! Decoded frames come out of `ffmpeg`'s `stdout` as raw `rgb24`, go through
//! the RGB-only upscale path ([`Engine::upscale_rgb_model_scale_into`]), and
//! are written straight into the encoder's `stdin`. No temporary PNG frames
//! touch the disk. Decode, inference, and encode run on separate threads with
//! bounded queues that recycle frame buffers.
//!
//! * Binary discovery: system `PATH` first (for both `ffmpeg` and `ffprobe`),
//!   then the sidecar location next to the executable (`ffmpeg-sidecar` 2.7
//!   path helpers). Nothing is ever downloaded automatically.
//! * Windows: every child process is created with `CREATE_NO_WINDOW`
//!   (`0x08000000`) so console windows never flash in GUI mode.
//! * Output safety: the encoder writes to a sibling `<stem>.pixlift_tmp.<ext>`
//!   file, which is renamed to the final output path only after both FFmpeg
//!   processes exit with status `0`.

use std::collections::VecDeque;
use std::ffi::OsStr;
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use image::RgbaImage;
use serde_json::Value;

use crate::upscaler::{Engine, FrameTimings, MODEL_SCALE};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

/// Win32 `CREATE_NO_WINDOW` creation flag. Prevents console windows from
/// flashing when FFmpeg is launched from the GUI build.
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// How many bytes of FFmpeg `stderr` to keep per process (ring/tail buffer).
const STDERR_TAIL_LIMIT: usize = 8 * 1024;
/// First complete `stderr` lines kept for error reports.
const STDERR_HEAD_LINES: usize = 12;
/// Maximum character budget for the first-line section.
const STDERR_HEAD_CHARS: usize = 900;
/// Maximum number of keyword-matched `stderr` lines kept.
const STDERR_KEY_LINES: usize = 8;
/// Maximum character budget for the keyword-matched section.
const STDERR_KEY_CHARS: usize = 500;
/// Maximum characters kept from the tail of `stderr`.
const STDERR_TAIL_CHARS: usize = 700;
/// Keywords that usually mark the root cause of an FFmpeg failure
/// (compared case-insensitively).
const STDERR_KEY_WORDS: [&str; 6] = ["exceeds", "error", "invalid", "could not", "failed", "nvenc"];

/// Hardware dimension limit of `h264_nvenc` in pixels per side.
pub const H264_NVENC_MAX_DIM: u32 = 4096;
/// Hardware dimension limit of `hevc_nvenc` in pixels per side.
pub const HEVC_NVENC_MAX_DIM: u32 = 8192;

/// Video file extensions recognized as input media.
pub const VIDEO_EXTENSIONS: [&str; 5] = ["mp4", "mkv", "mov", "webm", "avi"];

// ------------------------------------------------------------ process helper

/// Build a `std::process::Command` that never opens a console window on
/// Windows.
pub fn hidden_command<S: AsRef<OsStr>>(program: S) -> Command {
    let mut command = Command::new(program);
    #[cfg(windows)]
    {
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

// --------------------------------------------------------- binary discovery

/// Resolved FFmpeg executables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfmpegTools {
    /// Path to `ffmpeg.exe` (or `ffmpeg` on other platforms).
    pub ffmpeg: PathBuf,
    /// Path to `ffprobe.exe` (or `ffprobe` on other platforms).
    pub ffprobe: PathBuf,
}

/// Result of [`check_ffmpeg`]: resolved paths, versions, and the NVENC
/// self-test.
#[derive(Debug, Clone)]
pub struct FfmpegReport {
    pub tools: FfmpegTools,
    pub ffmpeg_version: String,
    pub ffprobe_version: String,
    pub nvenc_ok: bool,
    pub hevc_nvenc_ok: bool,
}

fn executable_names(base: &str) -> Vec<String> {
    if cfg!(windows) {
        vec![
            format!("{base}.exe"),
            format!("{base}.com"),
            format!("{base}.cmd"),
            format!("{base}.bat"),
        ]
    } else {
        vec![base.to_string()]
    }
}

/// Find `base` in the system `PATH`, in directory order.
fn find_on_path(base: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        for name in executable_names(base) {
            let candidate = dir.join(&name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn missing_tool_error(name: &str) -> anyhow::Error {
    let hint = if name == "ffprobe" {
        "`ffprobe.exe` ships with FFmpeg. Install a full FFmpeg build (for example `winget install Gyan.FFmpeg`) and add its `bin` folder to PATH."
    } else {
        "Install FFmpeg (for example `winget install Gyan.FFmpeg`) and add its `bin` folder to PATH."
    };
    let download = match ffmpeg_sidecar::download::ffmpeg_download_url() {
        Ok(url) => format!(" Direct download: {url}"),
        Err(_) => String::new(),
    };
    anyhow!("FFmpeg tool `{name}` was not found. {hint}{download}")
}

/// Pure helper: pick the `ffprobe` path with sibling-first priority.
///
/// The sibling of the resolved `ffmpeg` wins first (so `ffmpeg 8.1.2`
/// pairs with its matching `ffprobe.exe` instead of an older `ffprobe.exe`
/// that happens to sit earlier on `PATH`, for example inside
/// `Python314\Scripts`). Only when no sibling `ffprobe` exists do we fall
/// back to a `PATH` hit, and finally to the exe-adjacent sidecar path.
pub fn select_ffprobe_candidate(
    sibling: Option<PathBuf>,
    on_path: Option<PathBuf>,
    sidecar: Option<PathBuf>,
) -> Option<PathBuf> {
    sibling.or(on_path).or(sidecar)
}

/// Resolve `ffmpeg` and `ffprobe`. `ffmpeg` comes from `PATH` first, then
/// the sidecar location next to the executable. `ffprobe` prefers the
/// sibling next to the resolved `ffmpeg` (matching version), then `PATH`,
/// then the sidecar location.
pub fn resolve_tools() -> Result<FfmpegTools> {
    let mut ffmpeg_candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            ffmpeg_candidates.push(dir.join("ffmpeg.exe"));
            ffmpeg_candidates.push(dir.join("ffmpeg"));
        }
    }
    if let Some(base) = crate::downloader::local_app_data() {
        let dir = base.join("PixLift").join("bin");
        ffmpeg_candidates.push(dir.join("ffmpeg.exe"));
        ffmpeg_candidates.push(dir.join("ffmpeg"));
    }
    if let Some(path) = find_on_path("ffmpeg") {
        ffmpeg_candidates.push(path);
    }
    if let Some(path) = ffmpeg_sidecar::paths::sidecar_path().ok().filter(|p| p.is_file()) {
        ffmpeg_candidates.push(path);
    }
    let ffmpeg = ffmpeg_candidates
        .into_iter()
        .find(|path| path.is_file())
        .ok_or_else(|| missing_tool_error("ffmpeg"))?;
    let sibling = ffmpeg.parent().and_then(|dir| {
        executable_names("ffprobe")
            .into_iter()
            .map(|name| dir.join(name))
            .find(|path| path.is_file())
    });
    let on_path = find_on_path("ffprobe");
    let sidecar = ffmpeg_sidecar::ffprobe::ffprobe_sidecar_path()
        .ok()
        .filter(|path| path.is_file());
    let ffprobe = select_ffprobe_candidate(sibling, on_path, sidecar)
        .ok_or_else(|| missing_tool_error("ffprobe"))?;
    Ok(FfmpegTools { ffmpeg, ffprobe })
}

/// First line of `<tool> -version`, for example
/// `"ffmpeg version 8.1.2-full_build-www.gyan.dev ..."`.
pub fn tool_version_line(tool: &Path) -> Result<String> {
    let output = hidden_command(tool)
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .with_context(|| format!("Failed to run '{}'", tool.display()))?;
    if !output.status.success() {
        bail!("'{} -version' exited with {}", tool.display(), output.status);
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let line = text.lines().next().unwrap_or("").trim();
    if line.is_empty() {
        bail!("'{} -version' printed nothing", tool.display());
    }
    Ok(line.to_string())
}

/// Run a tiny synthetic null encode with `codec` to check that the encoder
/// really works on this GPU and driver. Do not trust `ffmpeg -encoders`
/// alone: listings include encoders that fail at run time.
fn probe_encoder(ffmpeg: &Path, codec: &str) -> bool {
    let spawned = hidden_command(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=256x256:d=0.1",
            "-c:v",
            codec,
            "-f",
            "null",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    let Ok(mut child) = spawned else {
        return false;
    };
    matches!(child.wait(), Ok(status) if status.success())
}

/// True when a tiny synthetic `h264_nvenc` encode succeeds on this GPU and
/// driver.
pub fn probe_nvenc(ffmpeg: &Path) -> bool {
    probe_encoder(ffmpeg, "h264_nvenc")
}

/// True when a tiny synthetic `hevc_nvenc` encode succeeds on this GPU and
/// driver.
pub fn probe_hevc_nvenc(ffmpeg: &Path) -> bool {
    probe_encoder(ffmpeg, "hevc_nvenc")
}

/// Resolve the binaries, read their versions, and run both NVENC self-tests.
pub fn check_ffmpeg() -> Result<FfmpegReport> {
    let tools = resolve_tools()?;
    let ffmpeg_version = tool_version_line(&tools.ffmpeg)?;
    let ffprobe_version = tool_version_line(&tools.ffprobe)?;
    let nvenc_ok = probe_nvenc(&tools.ffmpeg);
    let hevc_nvenc_ok = probe_hevc_nvenc(&tools.ffmpeg);
    Ok(FfmpegReport {
        tools,
        ffmpeg_version,
        ffprobe_version,
        nvenc_ok,
        hevc_nvenc_ok,
    })
}

// ------------------------------------------------------------ probe & model

/// Metadata extracted from `ffprobe`.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoInfo {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Exact frame-rate fraction string, for example `"30000/1001"`.
    pub r_frame_rate: String,
    /// Frame rate as a number, for example `29.97002997`.
    pub fps: f64,
    /// Container duration in seconds, when known.
    pub duration_secs: Option<f64>,
    /// Frame count estimate: `nb_frames` when numeric, otherwise
    /// `(duration * fps).round()`.
    pub estimated_frames: Option<u64>,
    /// True when the file has at least one audio stream.
    pub has_audio: bool,
    /// Codec name of the first audio stream, for example `"aac"`.
    pub audio_codec: Option<String>,
}

/// Parse an FFmpeg frame-rate string. Fractions like `"30000/1001"` keep their
/// full precision; plain numbers like `"24"` are accepted too. Returns `None`
/// for zero, negative, non-finite, or malformed input.
pub fn parse_fps_fraction(text: &str) -> Option<f64> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let (num, den) = match text.split_once('/') {
        Some((num, den)) => (num.trim().parse::<f64>().ok()?, den.trim().parse::<f64>().ok()?),
        None => (text.parse::<f64>().ok()?, 1.0),
    };
    if !num.is_finite() || !den.is_finite() || num <= 0.0 || den <= 0.0 {
        return None;
    }
    let fps = num / den;
    if fps.is_finite() && fps > 0.0 {
        Some(fps)
    } else {
        None
    }
}

/// Frame count estimate. Uses `nb_frames` when it is numeric and positive;
/// otherwise falls back to `(duration * fps).round()`.
pub fn estimate_frames(nb_frames: Option<u64>, duration_secs: Option<f64>, fps: f64) -> Option<u64> {
    if let Some(frames) = nb_frames {
        if frames > 0 {
            return Some(frames);
        }
    }
    let duration = duration_secs.filter(|d| d.is_finite() && *d > 0.0)?;
    if !fps.is_finite() || fps <= 0.0 {
        return None;
    }
    let estimated = (duration * fps).round();
    if estimated.is_finite() && estimated >= 1.0 {
        Some(estimated as u64)
    } else {
        None
    }
}

/// Seconds left for the remaining frames, or `None` when unknown.
pub fn compute_eta(frames_done: u64, total_frames: Option<u64>, elapsed: Duration) -> Option<f64> {
    let total = total_frames?;
    if frames_done == 0 || total == 0 {
        return None;
    }
    if total <= frames_done {
        return Some(0.0);
    }
    let secs = elapsed.as_secs_f64();
    if !secs.is_finite() || secs <= 0.0 {
        return None;
    }
    Some(secs / frames_done as f64 * (total - frames_done) as f64)
}

/// Format seconds as `"00:12"`, `"02:05"`, or `"1:04:10"`. Unknown, negative,
/// and non-finite values become `"--:--"`.
pub fn format_eta(seconds: Option<f64>) -> String {
    let Some(seconds) = seconds else {
        return "--:--".to_string();
    };
    if !seconds.is_finite() || seconds < 0.0 {
        return "--:--".to_string();
    }
    let total = seconds.round() as u64;
    let hours = total / 3600;
    let minutes = (total % 3600) / 60;
    let secs = total % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{secs:02}")
    } else {
        format!("{minutes:02}:{secs:02}")
    }
}

fn parse_positive_f64(value: Option<&str>) -> Option<f64> {
    let parsed = value?.trim().parse::<f64>().ok()?;
    if parsed.is_finite() && parsed > 0.0 {
        Some(parsed)
    } else {
        None
    }
}

/// Parse `ffprobe -print_format json -show_format -show_streams` output.
pub fn parse_probe_json(json: &str) -> Result<VideoInfo> {
    let root: Value = serde_json::from_str(json).context("ffprobe returned invalid JSON")?;
    let mut video: Option<&Value> = None;
    let mut has_audio = false;
    let mut audio_codec: Option<String> = None;

    if let Some(streams) = root.get("streams").and_then(Value::as_array) {
        for stream in streams {
            match stream.get("codec_type").and_then(Value::as_str).unwrap_or("") {
                "video" => {
                    let attached_pic = stream
                        .pointer("/disposition/attached_pic")
                        .and_then(Value::as_i64)
                        .unwrap_or(0)
                        == 1;
                    if !attached_pic && video.is_none() {
                        video = Some(stream);
                    }
                }
                "audio" => {
                    has_audio = true;
                    if audio_codec.is_none() {
                        audio_codec = stream
                            .get("codec_name")
                            .and_then(Value::as_str)
                            .filter(|codec| !codec.is_empty())
                            .map(str::to_string);
                    }
                }
                _ => {}
            }
        }
    }

    let video = video.ok_or_else(|| anyhow!("No video stream found in the input file"))?;
    let width = video.get("width").and_then(Value::as_u64).unwrap_or(0);
    let height = video.get("height").and_then(Value::as_u64).unwrap_or(0);
    if width == 0 || height == 0 {
        bail!("The video stream has no width or height");
    }

    let r_frame_rate = video
        .get("r_frame_rate")
        .and_then(Value::as_str)
        .filter(|rate| parse_fps_fraction(rate).is_some())
        .or_else(|| {
            video
                .get("avg_frame_rate")
                .and_then(Value::as_str)
                .filter(|rate| parse_fps_fraction(rate).is_some())
        })
        .map(str::to_string)
        .ok_or_else(|| anyhow!("Could not read a valid frame rate from the video stream"))?;
    let fps = parse_fps_fraction(&r_frame_rate)
        .ok_or_else(|| anyhow!("Invalid frame rate '{r_frame_rate}'"))?;

    let duration_secs = parse_positive_f64(
        root.pointer("/format/duration").and_then(Value::as_str),
    )
    .or_else(|| parse_positive_f64(video.get("duration").and_then(Value::as_str)));

    let nb_frames = video
        .get("nb_frames")
        .and_then(Value::as_str)
        .map(str::trim)
        .and_then(|frames| frames.parse::<u64>().ok());
    let estimated_frames = estimate_frames(nb_frames, duration_secs, fps);

    Ok(VideoInfo {
        width: width as u32,
        height: height as u32,
        r_frame_rate,
        fps,
        duration_secs,
        estimated_frames,
        has_audio,
        audio_codec,
    })
}

/// Probe a video file with `ffprobe`.
pub fn probe_video(tools: &FfmpegTools, input: &Path) -> Result<VideoInfo> {
    if !input.is_file() {
        bail!("Input video not found: {}", input.display());
    }
    let output = hidden_command(&tools.ffprobe)
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(input)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("Failed to run ffprobe '{}'", tools.ffprobe.display()))?;
    if !output.status.success() {
        bail!(
            "ffprobe failed for '{}': {}",
            input.display(),
            stderr_text(&output.stderr)
        );
    }
    parse_probe_json(&String::from_utf8_lossy(&output.stdout))
        .with_context(|| format!("Failed to read video info for '{}'", input.display()))
}

// ----------------------------------------------------- containers & encoder

/// Video formats recognized by their file extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoContainer {
    Mp4,
    Mkv,
    Mov,
    Webm,
    Avi,
}

/// Containers PixLift can write H.264 video into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputContainer {
    Mp4,
    Mkv,
    Mov,
}

/// Classify a file extension (case-insensitive, without the dot).
pub fn classify_extension(extension: &str) -> Option<VideoContainer> {
    match extension.trim_start_matches('.').to_ascii_lowercase().as_str() {
        "mp4" => Some(VideoContainer::Mp4),
        "mkv" => Some(VideoContainer::Mkv),
        "mov" => Some(VideoContainer::Mov),
        "webm" => Some(VideoContainer::Webm),
        "avi" => Some(VideoContainer::Avi),
        _ => None,
    }
}

/// Classify a video path by its extension.
pub fn video_container(path: &Path) -> Option<VideoContainer> {
    path.extension()
        .and_then(|ext| ext.to_str())
        .and_then(classify_extension)
}

/// True when the path has a recognized video extension.
pub fn is_video_path(path: &Path) -> bool {
    video_container(path).is_some()
}

/// Output container for an export path. Only `.mp4`, `.mkv`, and `.mov` can
/// hold the H.264 output that PixLift writes.
pub fn output_container(output: &Path) -> Result<OutputContainer> {
    let extension = output
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match extension.as_str() {
        "mp4" => Ok(OutputContainer::Mp4),
        "mkv" => Ok(OutputContainer::Mkv),
        "mov" => Ok(OutputContainer::Mov),
        "webm" | "avi" => bail!(
            "Unsupported output format '.{extension}' for '{}'. Use .mp4, .mkv, or .mov.",
            output.display()
        ),
        other if other.is_empty() => bail!(
            "Output path '{}' needs a file extension (.mp4, .mkv, or .mov).",
            output.display()
        ),
        other => bail!(
            "Unsupported output format '.{other}' for '{}'. Use .mp4, .mkv, or .mov.",
            output.display()
        ),
    }
}

/// Temporary sibling path used while encoding: `<stem>.pixlift_tmp.<ext>`.
/// The final output path is only written by an atomic rename after FFmpeg
/// succeeds.
pub fn temp_output_path(output: &Path) -> Result<PathBuf> {
    let extension = output
        .extension()
        .and_then(|ext| ext.to_str())
        .filter(|ext| !ext.is_empty())
        .ok_or_else(|| {
            anyhow!(
                "Output path '{}' needs a file extension (.mp4, .mkv, or .mov)",
                output.display()
            )
        })?;
    let mut file_name = output.file_stem().map(|stem| stem.to_os_string()).unwrap_or_default();
    if file_name.is_empty() {
        bail!("Output path '{}' needs a file name", output.display());
    }
    file_name.push(".pixlift_tmp.");
    file_name.push(extension);
    Ok(output.with_file_name(file_name))
}

/// Encoder choice requested by the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoEncoder {
    /// NVENC when the self-test passes, otherwise x264. Outputs over
    /// `4096x4096` route to `hevc_nvenc` when available.
    Auto,
    /// Force `h264_nvenc`; fails clearly when the self-test fails or the
    /// output exceeds 4096 px on a side.
    Nvenc,
    /// Force `hevc_nvenc`; fails clearly when the self-test fails or the
    /// output exceeds 8192 px on a side.
    HevcNvenc,
    /// Force `libx264`.
    X264,
}

/// Encoder that will actually be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedEncoder {
    Nvenc,
    HevcNvenc,
    X264,
}

impl ResolvedEncoder {
    /// Short badge / status label: `"H.264 NVENC"`, `"HEVC NVENC"`,
    /// or `"x264"`.
    pub fn label(self) -> &'static str {
        match self {
            Self::Nvenc => "H.264 NVENC",
            Self::HevcNvenc => "HEVC NVENC",
            Self::X264 => "x264",
        }
    }

    /// FFmpeg encoder name: `"h264_nvenc"`, `"hevc_nvenc"`, or
    /// `"libx264"`.
    pub fn codec_name(self) -> &'static str {
        match self {
            Self::Nvenc => "h264_nvenc",
            Self::HevcNvenc => "hevc_nvenc",
            Self::X264 => "libx264",
        }
    }
}

/// Fail fast when an encoder cannot encode `out_w`x`out_h` because of its
/// hardware dimension limit.
pub fn check_encoder_dimensions(encoder: ResolvedEncoder, out_w: u32, out_h: u32) -> Result<()> {
    match encoder {
        ResolvedEncoder::Nvenc
            if out_w > H264_NVENC_MAX_DIM || out_h > H264_NVENC_MAX_DIM =>
        {
            bail!(
                "h264_nvenc supports max {H264_NVENC_MAX_DIM}x{H264_NVENC_MAX_DIM} (requested {out_w}x{out_h}). Switch Encoder to Auto, HEVC NVENC, or x264."
            )
        }
        ResolvedEncoder::HevcNvenc
            if out_w > HEVC_NVENC_MAX_DIM || out_h > HEVC_NVENC_MAX_DIM =>
        {
            bail!(
                "hevc_nvenc supports max {HEVC_NVENC_MAX_DIM}x{HEVC_NVENC_MAX_DIM} (requested {out_w}x{out_h}). Switch Encoder to x264."
            )
        }
        _ => Ok(()),
    }
}

/// Pick the encoder that will run. `nvenc_ok` and `hevc_nvenc_ok` come from
/// [`probe_nvenc`] / [`probe_hevc_nvenc`], not from an encoder listing.
/// Outputs that exceed the `h264_nvenc` limit of 4096 px per side route to
/// `hevc_nvenc` (limit 8192 px) in `Auto` mode, and fall back to `libx264`.
pub fn resolve_encoder(
    choice: VideoEncoder,
    out_w: u32,
    out_h: u32,
    nvenc_ok: bool,
    hevc_nvenc_ok: bool,
) -> Result<ResolvedEncoder> {
    Ok(match choice {
        VideoEncoder::Auto => {
            if out_w <= H264_NVENC_MAX_DIM && out_h <= H264_NVENC_MAX_DIM {
                if nvenc_ok {
                    ResolvedEncoder::Nvenc
                } else {
                    ResolvedEncoder::X264
                }
            } else if out_w <= HEVC_NVENC_MAX_DIM
                && out_h <= HEVC_NVENC_MAX_DIM
                && hevc_nvenc_ok
            {
                ResolvedEncoder::HevcNvenc
            } else {
                ResolvedEncoder::X264
            }
        }
        VideoEncoder::Nvenc => {
            check_encoder_dimensions(ResolvedEncoder::Nvenc, out_w, out_h)?;
            if nvenc_ok {
                ResolvedEncoder::Nvenc
            } else {
                bail!(
                    "H.264 NVENC self-test failed on this GPU/driver. Choose Auto, HEVC NVENC, or x264."
                );
            }
        }
        VideoEncoder::HevcNvenc => {
            check_encoder_dimensions(ResolvedEncoder::HevcNvenc, out_w, out_h)?;
            if hevc_nvenc_ok {
                ResolvedEncoder::HevcNvenc
            } else {
                bail!("HEVC NVENC self-test failed on this GPU/driver. Choose Auto or x264.");
            }
        }
        VideoEncoder::X264 => ResolvedEncoder::X264,
    })
}

/// Encoding settings for the video pipeline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoEncodeSettings {
    pub encoder: ResolvedEncoder,
    pub crf: u32,
    pub blend_strength: f32,
    pub grain: u32,
}

impl Default for VideoEncodeSettings {
    fn default() -> Self {
        Self {
            encoder: ResolvedEncoder::X264,
            crf: 18,
            blend_strength: 1.0,
            grain: 0,
        }
    }
}

/// Audio output arguments. Stream copy is used when the codec fits the output
/// container (always for `.mkv`; `aac`, `mp3`, `ac3`, `eac3`, `alac`, `flac`
/// for `.mp4` / `.mov`). Other codecs (Opus, Vorbis, PCM, ...) are re-encoded
/// to AAC 192k so MP4/MOV exports do not fail.
pub fn audio_args(container: OutputContainer, audio_codec: Option<&str>) -> Vec<String> {
    let Some(codec) = audio_codec else {
        return Vec::new();
    };
    let codec = codec.to_ascii_lowercase();
    let can_copy = match container {
        OutputContainer::Mkv => true,
        OutputContainer::Mp4 | OutputContainer::Mov => matches!(
            codec.as_str(),
            "aac" | "mp3" | "ac3" | "eac3" | "alac" | "flac"
        ),
    };
    if can_copy {
        vec!["-c:a".to_string(), "copy".to_string()]
    } else {
        vec![
            "-c:a".to_string(),
            "aac".to_string(),
            "-b:a".to_string(),
            "192k".to_string(),
        ]
    }
}

/// Decoder arguments: read the first video stream as raw `rgb24` on `stdout`.
pub fn decoder_args(input: &Path) -> Vec<String> {
    vec![
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-nostdin".to_string(),
        "-i".to_string(),
        input.to_string_lossy().into_owned(),
        "-map".to_string(),
        "0:v:0".to_string(),
        "-an".to_string(),
        "-sn".to_string(),
        "-dn".to_string(),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "rgb24".to_string(),
        "pipe:1".to_string(),
    ]
}

/// FFmpeg `scale` filter used when the pipe carries the model's native 4x
/// frame but the output is smaller (2x). Returns `None` when the pipe size
/// already matches the output size.
pub fn scale_filter(
    pipe_width: u32,
    pipe_height: u32,
    out_width: u32,
    out_height: u32,
) -> Option<String> {
    if pipe_width == out_width && pipe_height == out_height {
        None
    } else {
        Some(format!("scale={out_width}:{out_height}:flags=lanczos"))
    }
}

/// Encoder arguments (without the program name). Input 0 is the upscaled raw
/// `rgb24` pipe at `pipe_width` x `pipe_height` (always the model's 4x
/// size); input 1 is the original file, used only for optional audio. When
/// the pipe size differs from the final `out_width` x `out_height`, FFmpeg
/// downsizes with `-vf scale=...:flags=lanczos` inside its own process.
#[allow(clippy::too_many_arguments)]
pub fn encoder_args(
    input: &Path,
    pipe_width: u32,
    pipe_height: u32,
    out_width: u32,
    out_height: u32,
    frame_rate: &str,
    settings: VideoEncodeSettings,
    container: OutputContainer,
    audio_codec: Option<&str>,
    output: &Path,
) -> Vec<String> {
    let crf = settings.crf.to_string();
    let mut args: Vec<String> = vec![
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-y".to_string(),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "rgb24".to_string(),
        "-s".to_string(),
        format!("{pipe_width}x{pipe_height}"),
        "-r".to_string(),
        frame_rate.to_string(),
        "-i".to_string(),
        "pipe:0".to_string(),
        "-i".to_string(),
        input.to_string_lossy().into_owned(),
    ];
    // Realism blending. When blend_strength < 0.999 we blend the AI frame
    // (raw pipe, input 0) with the original input video (input 1) using
    // FFmpeg's native blend filter. Both are converted to gbrp to avoid YUV
    // color shifts. Otherwise we keep the fast single-input -vf path (with an
    // optional film-grain noise filter).
    let blend = settings.blend_strength.clamp(0.0, 1.0);
    let use_blend = blend < 0.999;
    if use_blend {
        let s = format!("{blend:.3}");
        let out_w = out_width;
        let out_h = out_height;
        let mut filter = format!(
            "[0:v]setpts=PTS-STARTPTS,scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=gbrp[ai];\
             [1:v]setpts=PTS-STARTPTS,scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=gbrp[orig];\
             [ai][orig]blend=all_mode=normal:all_opacity={s}:shortest=1"
        );
        if settings.grain > 0 {
            filter.push_str(&format!(",noise=alls={}:allf=t+u", settings.grain));
        }
        filter.push_str(",format=yuv420p[vout]");
        args.push("-filter_complex".to_string());
        args.push(filter);
        args.push("-map".to_string());
        args.push("[vout]".to_string());
    } else {
        args.push("-map".to_string());
        args.push("0:v:0".to_string());
        // Fast single-input path: keep the existing -vf scale filter and
        // optionally append film grain.
        let mut vf_parts: Vec<String> = Vec::new();
        if let Some(filter) = scale_filter(pipe_width, pipe_height, out_width, out_height) {
            vf_parts.push(filter);
        }
        if settings.grain > 0 {
            vf_parts.push(format!("noise=alls={}:allf=t+u", settings.grain));
        }
        if !vf_parts.is_empty() {
            args.push("-vf".to_string());
            args.push(vf_parts.join(","));
        }
    }
    args.push("-map".to_string());
    args.push("1:a?".to_string());
    match settings.encoder {
        ResolvedEncoder::Nvenc => args.extend(
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p5",
                "-rc",
                "vbr",
                "-cq",
                crf.as_str(),
                "-b:v",
                "0",
                "-pix_fmt",
                "yuv420p",
            ]
            .map(String::from),
        ),
        ResolvedEncoder::X264 => args.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                crf.as_str(),
                "-pix_fmt",
                "yuv420p",
            ]
            .map(String::from),
        ),
        ResolvedEncoder::HevcNvenc => {
            args.extend(
                [
                    "-c:v",
                    "hevc_nvenc",
                    "-preset",
                    "p5",
                    "-rc",
                    "vbr",
                    "-cq",
                    crf.as_str(),
                    "-b:v",
                    "0",
                    "-pix_fmt",
                    "yuv420p",
                ]
                .map(String::from),
            );
            // MP4/MOV need the `hvc1` tag so Windows and QuickTime players
            // recognize the HEVC stream cleanly.
            if matches!(container, OutputContainer::Mp4 | OutputContainer::Mov) {
                args.extend(["-tag:v", "hvc1"].map(String::from));
            }
        }
    }
    if matches!(container, OutputContainer::Mp4 | OutputContainer::Mov) {
        args.extend(["-movflags", "+faststart"].map(String::from));
    }
    args.extend(audio_args(container, audio_codec));
    args.push(output.to_string_lossy().into_owned());
    args
}

// --------------------------------------------------------------- progress

/// Progress snapshot sent after each upscaled frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoProgress {
    /// Frames finished so far.
    pub frame: u64,
    /// Total frames, when known (`nb_frames` or `duration * fps`).
    pub total_frames: Option<u64>,
    /// Processing speed in frames per second.
    pub fps: f64,
    /// Seconds remaining, when known.
    pub eta_secs: Option<f64>,
}

/// Final result of a completed video upscale.
#[derive(Debug, Clone)]
pub struct VideoResult {
    pub output_path: PathBuf,
    pub frames: u64,
    pub elapsed: Duration,
}

/// Result of [`upscale_video`].
pub enum VideoOutcome {
    Completed(VideoResult),
    Cancelled,
}

// -------------------------------------------------------------- preview frame

/// Convert interleaved `rgb24` bytes to RGBA with full opacity.
pub fn rgb_to_rgba(rgb: &[u8], pixels: usize) -> Vec<u8> {
    let count = pixels.min(rgb.len() / 3);
    let mut out = Vec::with_capacity(count * 4);
    for pixel in rgb.chunks_exact(3).take(count) {
        out.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
    }
    out
}

/// Clamp a requested preview timestamp to `[0.0, duration - 0.1]`. Returns
/// `0.0` when the duration is unknown or the clamped range is empty.
pub fn clamp_preview_timestamp(duration_secs: Option<f64>, timestamp_secs: f64) -> f64 {
    let Some(duration) = duration_secs.filter(|d| d.is_finite() && *d > 0.0) else {
        return timestamp_secs.max(0.0);
    };
    let upper = (duration - 0.1).max(0.0);
    timestamp_secs.clamp(0.0, upper)
}

/// Alias kept for callers/tests that use the shorter name.
#[allow(dead_code)]
pub fn clamp_timestamp(duration_secs: Option<f64>, timestamp_secs: f64) -> f64 {
    clamp_preview_timestamp(duration_secs, timestamp_secs)
}

/// Extract one `rgb24` frame as an [`RgbaImage`] in memory (no temp file).
/// `timestamp_secs` is clamped to `[0.0, duration - 0.1]`; if seeking yields
/// no frame, retries at `0.0` seconds.
pub fn extract_preview_frame(
    tools: &FfmpegTools,
    input: &Path,
    info: &VideoInfo,
    timestamp_secs: f64,
) -> Result<RgbaImage> {
    if info.width == 0 || info.height == 0 {
        bail!("Video has zero width or height");
    }
    let pixels = info.width as usize * info.height as usize;
    let frame_bytes = pixels
        .checked_mul(3)
        .ok_or_else(|| anyhow!("Video frame is too large"))?;
    let seek = clamp_preview_timestamp(info.duration_secs, timestamp_secs);
    let mut attempts = vec![seek];
    if seek > 0.0 {
        attempts.push(0.0);
    }

    let mut last_error: Option<String> = None;
    for timestamp in attempts {
        match preview_frame_at(&tools.ffmpeg, input, timestamp, frame_bytes) {
            Ok(Some(rgb)) => {
                let rgba = rgb_to_rgba(&rgb, pixels);
                return RgbaImage::from_raw(info.width, info.height, rgba).ok_or_else(|| {
                    anyhow!("Failed to build preview frame image ({}x{})", info.width, info.height)
                });
            }
            Ok(None) => {}
            Err(error) => last_error = Some(format!("{error:#}")),
        }
    }
    match last_error {
        Some(message) => Err(anyhow!("Failed to extract a preview frame: {message}")),
        None => Err(anyhow!(
            "FFmpeg returned no preview frame for '{}'",
            input.display()
        )),
    }
}

fn preview_frame_at(
    ffmpeg: &Path,
    input: &Path,
    timestamp: f64,
    frame_bytes: usize,
) -> Result<Option<Vec<u8>>> {
    let output = hidden_command(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-ss"])
        .arg(format!("{timestamp:.3}"))
        .arg("-i")
        .arg(input)
        .args([
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("Failed to run FFmpeg '{}'", ffmpeg.display()))?;
    if !output.status.success() {
        bail!(
            "FFmpeg failed while extracting a preview frame: {}",
            stderr_text(&output.stderr)
        );
    }
    if output.stdout.len() < frame_bytes {
        return Ok(None);
    }
    Ok(Some(output.stdout[..frame_bytes].to_vec()))
}

// ------------------------------------------------------------- video pipe

/// Bounded collector for one FFmpeg `stderr` stream. It keeps the FIRST
/// complete lines (where root-cause messages like dimension-limit errors
/// appear), keyword-matched lines, and the LAST bytes (shutdown output).
struct StderrCapture {
    head: Vec<String>,
    key_lines: Vec<String>,
    tail: VecDeque<u8>,
    partial: Vec<u8>,
}

impl StderrCapture {
    fn new() -> Self {
        Self {
            head: Vec::new(),
            key_lines: Vec::new(),
            tail: VecDeque::with_capacity(STDERR_TAIL_LIMIT),
            partial: Vec::new(),
        }
    }

    fn feed(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            if self.tail.len() == STDERR_TAIL_LIMIT {
                self.tail.pop_front();
            }
            self.tail.push_back(byte);
            if byte == b'\n' {
                let line_bytes = std::mem::take(&mut self.partial);
                self.push_line(&line_bytes);
            } else {
                self.partial.push(byte);
            }
        }
    }

    fn push_line(&mut self, bytes: &[u8]) {
        let line = String::from_utf8_lossy(bytes).trim().to_string();
        if line.is_empty() {
            return;
        }
        let lower = line.to_ascii_lowercase();
        let is_key = STDERR_KEY_WORDS.iter().any(|word| lower.contains(word));
        if self.head.len() < STDERR_HEAD_LINES {
            self.head.push(line.clone());
        }
        if is_key
            && self.key_lines.len() < STDERR_KEY_LINES
            && !self.head.contains(&line)
            && !self.key_lines.contains(&line)
        {
            self.key_lines.push(line);
        }
    }

    fn finish(mut self) -> String {
        if !self.partial.is_empty() {
            let bytes = std::mem::take(&mut self.partial);
            self.push_line(&bytes);
        }
        let head = cap_lines(&self.head, STDERR_HEAD_CHARS);
        let key = cap_lines(&self.key_lines, STDERR_KEY_CHARS);
        let tail_bytes: Vec<u8> = self.tail.into_iter().collect();
        let tail_full = String::from_utf8_lossy(&tail_bytes);
        let tail = tail_chars(&tail_full, STDERR_TAIL_CHARS);

        let head_text = head.join("\n");
        let key_text = key.join("\n");
        let mut sections: Vec<String> = Vec::new();
        if !head_text.is_empty() {
            sections.push(head_text.clone());
        }
        if !key_text.is_empty() {
            sections.push(key_text.clone());
        }
        // Only add the tail when it is not already shown above.
        if !tail.is_empty() && !head_text.contains(&tail) && !key_text.contains(&tail) {
            sections.push(tail);
        }
        sections.join("\n...\n")
    }
}

/// Keep whole lines until `max_chars` is reached.
fn cap_lines(lines: &[String], max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut used = 0usize;
    for line in lines {
        let len = line.chars().count() + 1;
        if used + len > max_chars {
            if out.is_empty() {
                out.push(tail_chars(line, max_chars));
            }
            break;
        }
        used += len;
        out.push(line.clone());
    }
    out
}

/// Drain a child process `stderr` on a dedicated thread into a bounded
/// capture. This prevents FFmpeg from blocking on a full pipe buffer on
/// Windows. The thread must be joined before the captured text is used.
fn spawn_log_drain<R: Read + Send + 'static>(
    mut reader: R,
    name: &str,
) -> std::thread::JoinHandle<String> {
    let spawned = std::thread::Builder::new().name(name.to_string()).spawn(move || {
        let mut capture = StderrCapture::new();
        let mut chunk = [0u8; 4096];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(read) => capture.feed(&chunk[..read]),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        capture.finish()
    });
    match spawned {
        Ok(handle) => handle,
        Err(_) => std::thread::spawn(String::new),
    }
}

fn stderr_text(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        "(no stderr output)".to_string()
    } else {
        tail_chars(trimmed, 1200)
    }
}

fn tail_chars(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        trimmed.to_string()
    } else {
        trimmed.chars().skip(count - max_chars).collect()
    }
}

/// Summary line that names the encoder and the output size when encoding
/// fails, for example `Encoder h264_nvenc failed for 2880x5120`.
fn encoder_failure_summary(encoder: ResolvedEncoder, out_w: u32, out_h: u32) -> String {
    format!("Encoder {} failed for {out_w}x{out_h}", encoder.codec_name())
}

/// Append the captured decoder and encoder `stderr` sections to `error`.
fn with_ffmpeg_outputs(
    error: anyhow::Error,
    decoder_output: &str,
    encoder_output: &str,
) -> anyhow::Error {
    let mut message = format!("{error:#}");
    if !decoder_output.trim().is_empty() {
        message.push_str(&format!("\nFFmpeg decoder output:\n{decoder_output}"));
    }
    if !encoder_output.trim().is_empty() {
        message.push_str(&format!("\nFFmpeg encoder output:\n{encoder_output}"));
    }
    anyhow!(message)
}

fn kill_child(child: &mut Child) {
    let _ = child.kill();
}

/// Read exactly one raw frame into `buffer`. Returns `Ok(false)` on a clean
/// end of stream, and an error for a partial trailing frame.
fn read_frame<R: Read>(reader: &mut R, buffer: &mut [u8]) -> std::io::Result<bool> {
    let mut filled = 0;
    while filled < buffer.len() {
        match reader.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(read) => filled += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    if filled == 0 {
        return Ok(false);
    }
    if filled < buffer.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "decoder returned a partial frame ({filled} of {} bytes)",
                buffer.len()
            ),
        ));
    }
    Ok(true)
}

/// Stream a video through the loaded [`Engine`] and encode the result.
///
/// The same `Engine` session is reused for every frame. Frames flow
/// `ffmpeg stdout -> rgb24 -> Engine::upscale_rgb_model_scale_into -> rgb24 ->
/// ffmpeg stdin` with no temporary image files. Frames are piped at the
/// model's 4x size; at 2x FFmpeg's `scale` filter downsizes, so Rust never
/// runs Lanczos. The encoder writes to a
/// `.pixlift_tmp` sibling file that is renamed to `output` only when both
/// FFmpeg processes exit with status `0`.
#[allow(clippy::too_many_arguments)]
pub fn upscale_video(
    engine: &mut Engine,
    tools: &FfmpegTools,
    info: &VideoInfo,
    input: &Path,
    output: &Path,
    scale: u32,
    tile_size: usize,
    overlap: usize,
    settings: VideoEncodeSettings,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(VideoProgress),
) -> Result<VideoOutcome> {
    upscale_video_inner(
        engine,
        tools,
        info,
        input,
        output,
        scale,
        tile_size,
        overlap,
        settings,
        None,
        cancel,
        on_progress,
    )
}

/// Upscale a short time-bounded clip (`start_secs..start_secs+duration_secs`,
/// silent / no audio track) for instant looping split-screen video preview.
#[allow(clippy::too_many_arguments)]
pub fn upscale_video_clip(
    engine: &mut Engine,
    tools: &FfmpegTools,
    info: &VideoInfo,
    input: &Path,
    output: &Path,
    scale: u32,
    tile_size: usize,
    overlap: usize,
    settings: VideoEncodeSettings,
    start_secs: f64,
    duration_secs: f64,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(VideoProgress),
) -> Result<VideoOutcome> {
    upscale_video_inner(
        engine,
        tools,
        info,
        input,
        output,
        scale,
        tile_size,
        overlap,
        settings,
        Some((start_secs.max(0.0), duration_secs.max(0.1))),
        cancel,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
fn upscale_video_inner(
    engine: &mut Engine,
    tools: &FfmpegTools,
    info: &VideoInfo,
    input: &Path,
    output: &Path,
    scale: u32,
    tile_size: usize,
    overlap: usize,
    settings: VideoEncodeSettings,
    clip_range: Option<(f64, f64)>,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(VideoProgress),
) -> Result<VideoOutcome> {
    if scale != 2 && scale != 4 {
        bail!("Scale must be 2 or 4 (got {scale})");
    }
    if !input.is_file() {
        bail!("Input video not found: {}", input.display());
    }
    if info.width == 0 || info.height == 0 {
        bail!("Video has zero width or height");
    }
    let out_w = info
        .width
        .checked_mul(scale)
        .ok_or_else(|| anyhow!("Output width is too large"))?;
    let out_h = info
        .height
        .checked_mul(scale)
        .ok_or_else(|| anyhow!("Output height is too large"))?;
    // Frames sent to FFmpeg are always at the model's native 4x size. For 2x
    // output FFmpeg's `scale` filter downsizes, so Rust never runs Lanczos on
    // the inference thread.
    let pipe_w = info
        .width
        .checked_mul(MODEL_SCALE as u32)
        .ok_or_else(|| anyhow!("Model output width is too large"))?;
    let pipe_h = info
        .height
        .checked_mul(MODEL_SCALE as u32)
        .ok_or_else(|| anyhow!("Model output height is too large"))?;
    if out_w % 2 != 0 || out_h % 2 != 0 {
        bail!("Output dimensions {out_w}x{out_h} must be even for yuv420p encoding");
    }
    // Safety net: fail before any FFmpeg process starts when the chosen
    // encoder cannot handle this output size.
    check_encoder_dimensions(settings.encoder, out_w, out_h)?;
    if input == output {
        bail!("The output path cannot be the same as the input path");
    }
    let container = output_container(output)?;
    let temp_path = temp_output_path(output)?;
    let in_frame_bytes = (info.width as usize)
        .checked_mul(info.height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| anyhow!("Input frame is too large"))?;
    let pipe_frame_bytes = (pipe_w as usize)
        .checked_mul(pipe_h as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| anyhow!("Model output frame is too large"))?;

    if cancel.load(Ordering::Relaxed) {
        return Ok(VideoOutcome::Cancelled);
    }

    // Remove a stale temp file from an earlier interrupted run.
    let _ = std::fs::remove_file(&temp_path);

    let started = Instant::now();
    let mut dec_args = decoder_args(input);
    if let Some((start, dur)) = clip_range {
        if let Some(pos) = dec_args.iter().position(|a| a == "-i") {
            let mut range_args = Vec::with_capacity(4);
            if start > 0.001 {
                range_args.push("-ss".to_string());
                range_args.push(format!("{start:.3}"));
            }
            range_args.push("-t".to_string());
            range_args.push(format!("{dur:.3}"));
            dec_args.splice(pos..pos, range_args);
        }
    }
    let mut decoder = hidden_command(&tools.ffmpeg)
        .args(&dec_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("Failed to start FFmpeg decoder '{}'", tools.ffmpeg.display()))?;

    let mut enc_args = encoder_args(
        input,
        pipe_w,
        pipe_h,
        out_w,
        out_h,
        &info.r_frame_rate,
        settings,
        container,
        if clip_range.is_some() {
            None
        } else {
            info.audio_codec.as_deref()
        },
        &temp_path,
    );
    if let Some((start, dur)) = clip_range {
        // Strip audio mapping for silent preview clips.
        if let Some(map_idx) = enc_args
            .windows(2)
            .position(|w| w[0] == "-map" && w[1] == "1:a?")
        {
            enc_args.drain(map_idx..map_idx + 2);
        }
        // Seek the second `-i <input>` used by realism blending so it stays
        // aligned with the clipped raw pipe.
        let mut i_seen = 0;
        if let Some(pos) = enc_args.iter().position(|a| {
            if a == "-i" {
                i_seen += 1;
                i_seen == 2
            } else {
                false
            }
        }) {
            let mut range_args = Vec::with_capacity(4);
            if start > 0.001 {
                range_args.push("-ss".to_string());
                range_args.push(format!("{start:.3}"));
            }
            range_args.push("-t".to_string());
            range_args.push(format!("{dur:.3}"));
            enc_args.splice(pos..pos, range_args);
        }
        let out_pos = enc_args.len().saturating_sub(1);
        enc_args.insert(out_pos, "-an".to_string());
    }
    let mut encoder = match hidden_command(&tools.ffmpeg)
        .args(&enc_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(error) => {
            kill_child(&mut decoder);
            let _ = decoder.wait();
            let _ = std::fs::remove_file(&temp_path);
            return Err(anyhow!(
                "Failed to start FFmpeg encoder '{}': {error}",
                tools.ffmpeg.display()
            ));
        }
    };

    let pipes = (
        decoder.stdout.take(),
        encoder.stdin.take(),
        decoder.stderr.take(),
        encoder.stderr.take(),
    );
    let (Some(dec_out), Some(enc_in), Some(dec_err), Some(enc_err)) = pipes else {
        kill_child(&mut decoder);
        kill_child(&mut encoder);
        let _ = decoder.wait();
        let _ = encoder.wait();
        let _ = std::fs::remove_file(&temp_path);
        return Err(anyhow!("Failed to open the FFmpeg pipes"));
    };

    // Drain stderr from both processes so neither can deadlock on a full pipe.
    let dec_log = spawn_log_drain(dec_err, "pixlift-ffmpeg-dec");
    let enc_log = spawn_log_drain(enc_err, "pixlift-ffmpeg-enc");

    let total_frames = match clip_range {
        Some((_, dur)) => Some((dur * info.fps.max(1.0)).round().max(1.0) as u64),
        None => info.estimated_frames,
    };

    // Pipeline with three stages on separate threads and bounded queues:
    //   1. decoder thread: FFmpeg stdout -> raw rgb24 frames (recycled buffers)
    //   2. worker (this thread): DirectML inference, one session owner
    //   3. encoder thread: upscaled frames -> FFmpeg stdin (recycled buffers)
    // Queue depth 2 keeps RAM flat while decode, inference, and encode overlap.
    const QUEUE_DEPTH: usize = 2;
    let (decode_tx, decode_rx) = mpsc::sync_channel::<Vec<u8>>(QUEUE_DEPTH);
    let (enc_tx, enc_rx) = mpsc::sync_channel::<Vec<u8>>(QUEUE_DEPTH);
    let (in_free_tx, in_free_rx) = mpsc::sync_channel::<Vec<u8>>(QUEUE_DEPTH * 2);
    let (out_free_tx, out_free_rx) = mpsc::sync_channel::<Vec<u8>>(QUEUE_DEPTH * 2);
    let (err_tx, err_rx) = mpsc::channel::<String>();
    let abort = AtomicBool::new(false);

    let (frames, mut fatal, cancelled) = std::thread::scope(|scope| {
        // ---- Decoder thread
        let dec_err_tx = err_tx.clone();
        let dec_abort = &abort;
        scope.spawn(move || {
            let mut reader = BufReader::new(dec_out);
            loop {
                if cancel.load(Ordering::Relaxed) || dec_abort.load(Ordering::Relaxed) {
                    break;
                }
                let mut frame = match in_free_rx.try_recv() {
                    Ok(mut recycled) => {
                        recycled.resize(in_frame_bytes, 0);
                        recycled
                    }
                    Err(_) => vec![0u8; in_frame_bytes],
                };
                match read_frame(&mut reader, &mut frame) {
                    Ok(true) => {
                        if decode_tx.send(frame).is_err() {
                            break;
                        }
                    }
                    Ok(false) => break,
                    Err(error) => {
                        let _ = dec_err_tx.send(format!(
                            "Failed to read a decoded frame from FFmpeg: {error}"
                        ));
                        dec_abort.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }
            // Dropping `reader` closes the decoder stdout pipe.
        });

        // ---- Encoder writer thread
        let enc_err_tx = err_tx.clone();
        let enc_cancel_abort = &abort;
        scope.spawn(move || {
            let mut writer = enc_in;
            while let Ok(frame) = enc_rx.recv() {
                if cancel.load(Ordering::Relaxed) || enc_cancel_abort.load(Ordering::Relaxed) {
                    break;
                }
                if let Err(error) = writer.write_all(&frame) {
                    let _ = enc_err_tx.send(format!(
                        "{} while writing an upscaled frame: {error}",
                        encoder_failure_summary(settings.encoder, out_w, out_h)
                    ));
                    enc_cancel_abort.store(true, Ordering::Relaxed);
                    break;
                }
                // Recycle the buffer for the next upscaled frame.
                let _ = out_free_tx.try_send(frame);
            }
            // Dropping `writer` closes the encoder stdin pipe.
        });

        // ---- Worker (DirectML owner, runs on this thread)
        let mut frames: u64 = 0;
        let mut cancelled = false;
        let mut fatal: Option<anyhow::Error> = None;
        let mut out_buf: Vec<u8> = Vec::new();
        loop {
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            if abort.load(Ordering::Relaxed) {
                fatal = Some(anyhow!("Video encoding stopped because the encoder failed."));
                break;
            }
            let in_buf = match decode_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(frame) => frame,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            if let Ok(recycled) = out_free_rx.try_recv() {
                out_buf = recycled;
            }
            let completed = match engine.upscale_rgb_model_scale_into(
                &in_buf,
                info.width,
                info.height,
                tile_size,
                overlap,
                cancel,
                &mut out_buf,
                None,
            ) {
                Ok(completed) => completed,
                Err(error) => {
                    let _ = in_free_tx.try_send(in_buf);
                    fatal = Some(error.context("Failed to upscale a video frame"));
                    break;
                }
            };
            let _ = in_free_tx.try_send(in_buf);
            if !completed {
                cancelled = true;
                break;
            }
            if out_buf.len() != pipe_frame_bytes {
                fatal = Some(anyhow!(
                    "Upscaled frame has {} bytes, expected {pipe_frame_bytes} for {pipe_w}x{pipe_h} rgb24",
                    out_buf.len()
                ));
                break;
            }
            let frame_to_send = std::mem::take(&mut out_buf);
            if enc_tx.send(frame_to_send).is_err() {
                fatal = Some(anyhow!("Video encoding stopped because the encoder failed."));
                break;
            }
            frames += 1;
            let elapsed = started.elapsed();
            let elapsed_secs = elapsed.as_secs_f64();
            let fps = if elapsed_secs > 0.0 {
                frames as f64 / elapsed_secs
            } else {
                0.0
            };
            let eta_secs = compute_eta(frames, total_frames, elapsed);
            on_progress(VideoProgress {
                frame: frames,
                total_frames,
                fps,
                eta_secs,
            });
        }

        // Close our ends of the queues so the helper threads see EOF.
        drop(decode_rx);
        drop(enc_tx);
        drop(in_free_tx);
        drop(out_free_rx);
        drop(err_tx);
        // On cancel or error, kill both children so a thread blocked on a pipe
        // read or write returns immediately. The scope joins both threads
        // before this function continues.
        if cancelled || fatal.is_some() {
            kill_child(&mut decoder);
            kill_child(&mut encoder);
        }
        (frames, fatal, cancelled)
    });

    // Prefer a concrete thread error (decoder read or encoder write failure).
    if let Some(message) = err_rx.try_iter().next() {
        fatal = Some(anyhow!(message));
    }

    if cancelled {
        let _ = decoder.wait();
        let _ = encoder.wait();
        let _ = dec_log.join();
        let _ = enc_log.join();
        let _ = std::fs::remove_file(&temp_path);
        return Ok(VideoOutcome::Cancelled);
    }

    if let Some(error) = fatal {
        let _ = decoder.wait();
        let _ = encoder.wait();
        // Join both stderr readers BEFORE building the error so the root
        // cause line is present when a pipe write fails with a broken pipe.
        let dec_tail = dec_log.join().unwrap_or_default();
        let enc_tail = enc_log.join().unwrap_or_default();
        let _ = std::fs::remove_file(&temp_path);
        return Err(with_ffmpeg_outputs(error, &dec_tail, &enc_tail));
    }

    let encoder_status = encoder.wait();
    let decoder_status = decoder.wait();
    let dec_tail = dec_log.join().unwrap_or_default();
    let enc_tail = enc_log.join().unwrap_or_default();

    let decoder_ok = matches!(&decoder_status, Ok(status) if status.success());
    let encoder_ok = matches!(&encoder_status, Ok(status) if status.success());

    let failure: Option<anyhow::Error> = if !decoder_ok {
        Some(match decoder_status {
            Ok(status) => with_ffmpeg_outputs(
                anyhow!(
                    "FFmpeg decoder exited with {status} while decoding {}x{} for {out_w}x{out_h} output",
                    info.width,
                    info.height
                ),
                &dec_tail,
                &enc_tail,
            ),
            Err(error) => anyhow!("Failed to wait for the FFmpeg decoder: {error}"),
        })
    } else if !encoder_ok {
        Some(match encoder_status {
            Ok(status) => with_ffmpeg_outputs(
                anyhow!(
                    "{} ({status}).",
                    encoder_failure_summary(settings.encoder, out_w, out_h)
                ),
                &dec_tail,
                &enc_tail,
            ),
            Err(error) => anyhow!("Failed to wait for the FFmpeg encoder: {error}"),
        })
    } else if frames == 0 {
        Some(with_ffmpeg_outputs(
            anyhow!(
                "FFmpeg decoded no video frames from '{}' for {out_w}x{out_h} output.",
                input.display()
            ),
            &dec_tail,
            &enc_tail,
        ))
    } else {
        None
    };
    if let Some(error) = failure {
        let _ = std::fs::remove_file(&temp_path);
        return Err(error);
    }

    if let Err(error) = std::fs::rename(&temp_path, output) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(anyhow!(
            "Failed to move the finished video to '{}': {error}",
            output.display()
        ));
    }
    Ok(VideoOutcome::Completed(VideoResult {
        output_path: output.to_path_buf(),
        frames,
        elapsed: started.elapsed(),
    }))
}

// ------------------------------------------------------------------ benchmark

/// Per-stage timing report from [`bench_video`]. Stage values are average
/// milliseconds per frame; `total_ms` uses wall-clock time per frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BenchReport {
    pub frames: u64,
    pub decode_ms: f64,
    pub pack_ms: f64,
    pub infer_ms: f64,
    pub unpack_ms: f64,
    pub resize_ms: f64,
    pub write_ms: f64,
    pub total_ms: f64,
    pub effective_fps: f64,
}

fn millis_since(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

/// Decode up to `max_frames` frames from `input`, upscale each one with
/// `engine`, and return per-stage timings. Nothing is encoded: the `write`
/// stage writes the finished frame (at the model's 4x size) to a null sink,
/// so encoding and FFmpeg's own 2x downscale are excluded. `resize_ms` stays
/// 0 because video frames are never resized in Rust.
#[allow(clippy::too_many_arguments)]
pub fn bench_video(
    engine: &mut Engine,
    tools: &FfmpegTools,
    info: &VideoInfo,
    input: &Path,
    scale: u32,
    tile_size: usize,
    overlap: usize,
    max_frames: u64,
) -> Result<BenchReport> {
    if scale != 2 && scale != 4 {
        bail!("Scale must be 2 or 4 (got {scale})");
    }
    if max_frames == 0 {
        bail!("--frames must be at least 1");
    }
    if !input.is_file() {
        bail!("Input video not found: {}", input.display());
    }
    if info.width == 0 || info.height == 0 {
        bail!("Video has zero width or height");
    }
    let in_frame_bytes = (info.width as usize)
        .checked_mul(info.height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| anyhow!("Input frame is too large"))?;

    let mut decoder = hidden_command(&tools.ffmpeg)
        .args(decoder_args(input))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("Failed to start FFmpeg decoder '{}'", tools.ffmpeg.display()))?;
    let (Some(dec_out), Some(dec_err)) = (decoder.stdout.take(), decoder.stderr.take()) else {
        kill_child(&mut decoder);
        let _ = decoder.wait();
        bail!("Failed to open the FFmpeg decoder pipes");
    };
    let dec_log = spawn_log_drain(dec_err, "pixlift-bench-dec");
    let mut reader = BufReader::new(dec_out);
    let mut in_buf = vec![0u8; in_frame_bytes];
    let mut out4: Vec<u8> = Vec::new();
    let mut sink = std::io::sink();
    let never_cancel = AtomicBool::new(false);
    let mut frames: u64 = 0;
    let (mut decode_ms, mut pack_ms, mut infer_ms, mut unpack_ms, mut write_ms) =
        (0.0, 0.0, 0.0, 0.0, 0.0);
    let wall_started = Instant::now();
    let mut read_error: Option<anyhow::Error> = None;

    while frames < max_frames {
        let started = Instant::now();
        match read_frame(&mut reader, &mut in_buf) {
            Ok(true) => {}
            Ok(false) => break,
            Err(error) => {
                read_error = Some(anyhow!(
                    "Failed to read a decoded frame from FFmpeg: {error}"
                ));
                break;
            }
        }
        decode_ms += millis_since(started);

        let mut timings = FrameTimings::default();
        let completed = engine.upscale_rgb_model_scale_into(
            &in_buf,
            info.width,
            info.height,
            tile_size,
            overlap,
            &never_cancel,
            &mut out4,
            Some(&mut timings),
        )?;
        if !completed {
            bail!("Benchmark was cancelled");
        }
        pack_ms += timings.pack_ms;
        infer_ms += timings.infer_ms;
        unpack_ms += timings.unpack_ms;

        let started = Instant::now();
        sink.write_all(&out4)
            .map_err(|error| anyhow!("Failed to write benchmark frame: {error}"))?;
        write_ms += millis_since(started);
        frames += 1;
    }

    drop(reader);
    if let Some(error) = read_error {
        kill_child(&mut decoder);
        let _ = decoder.wait();
        let dec_tail = dec_log.join().unwrap_or_default();
        return Err(with_ffmpeg_outputs(error, &dec_tail, ""));
    }
    let status = decoder.wait();
    let dec_tail = dec_log.join().unwrap_or_default();
    if !matches!(&status, Ok(status) if status.success()) {
        return Err(with_ffmpeg_outputs(
            anyhow!("FFmpeg decoder failed while benchmarking '{}'", input.display()),
            &dec_tail,
            "",
        ));
    }
    if frames == 0 {
        return Err(with_ffmpeg_outputs(
            anyhow!("FFmpeg decoded no frames from '{}'", input.display()),
            &dec_tail,
            "",
        ));
    }

    let wall_ms = millis_since(wall_started);
    let count = frames as f64;
    Ok(BenchReport {
        frames,
        decode_ms: decode_ms / count,
        pack_ms: pack_ms / count,
        infer_ms: infer_ms / count,
        unpack_ms: unpack_ms / count,
        resize_ms: 0.0,
        write_ms: write_ms / count,
        total_ms: wall_ms / count,
        effective_fps: if wall_ms > 0.0 {
            count / (wall_ms / 1000.0)
        } else {
            0.0
        },
    })
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffprobe_sibling_takes_priority_over_path_and_sidecar() {
        let sibling = Some(std::path::PathBuf::from("C:/ffmpeg/bin/ffprobe.exe"));
        let on_path = Some(std::path::PathBuf::from("C:/Python314/Scripts/ffprobe.exe"));
        let sidecar = Some(std::path::PathBuf::from("C:/app/ffprobe.exe"));
        assert_eq!(
            select_ffprobe_candidate(sibling, on_path, sidecar),
            Some(std::path::PathBuf::from("C:/ffmpeg/bin/ffprobe.exe"))
        );
    }

    #[test]
    fn ffprobe_falls_back_to_path_then_sidecar() {
        let on_path = Some(std::path::PathBuf::from("C:/Python314/Scripts/ffprobe.exe"));
        let sidecar = Some(std::path::PathBuf::from("C:/app/ffprobe.exe"));
        assert_eq!(
            select_ffprobe_candidate(None, on_path.clone(), sidecar.clone()),
            on_path
        );
        assert_eq!(select_ffprobe_candidate(None, None, sidecar.clone()), sidecar);
        assert_eq!(select_ffprobe_candidate(None, None, None), None);
    }

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    // ---- FPS fraction parsing

    #[test]
    fn fps_fraction_parses_ntsc_rates_exactly() {
        let fps = parse_fps_fraction("30000/1001").unwrap();
        assert!(approx(fps, 29.97002997002997));
        assert!(approx(parse_fps_fraction("24000/1001").unwrap(), 23.976023976023978));
        assert!(approx(parse_fps_fraction("60000/1001").unwrap(), 59.94005994005994));
    }

    #[test]
    fn fps_fraction_parses_integers_and_decimals() {
        assert!(approx(parse_fps_fraction("60/1").unwrap(), 60.0));
        assert!(approx(parse_fps_fraction("24").unwrap(), 24.0));
        assert!(approx(parse_fps_fraction("25/1").unwrap(), 25.0));
        assert!(approx(parse_fps_fraction("29.97").unwrap(), 29.97));
        assert!(approx(parse_fps_fraction(" 30 / 1 ").unwrap(), 30.0));
    }

    #[test]
    fn fps_fraction_rejects_invalid_input() {
        for bad in [
            "", "   ", "abc", "0/0", "1/0", "0/1", "-30/1", "30/-1", "30/abc", "/", "30000/1001/2",
            "N/A", "0", "-24",
        ] {
            assert!(
                parse_fps_fraction(bad).is_none(),
                "expected None for {bad:?}"
            );
        }
    }

    // ---- Estimated frame count

    #[test]
    fn estimate_frames_prefers_numeric_nb_frames() {
        assert_eq!(estimate_frames(Some(120), Some(10.0), 30.0), Some(120));
        // nb_frames wins even when duration * fps would give another value.
        assert_eq!(estimate_frames(Some(29), Some(1.0), 30.0), Some(29));
    }

    #[test]
    fn estimate_frames_falls_back_to_duration_times_fps() {
        // Missing nb_frames.
        assert_eq!(estimate_frames(None, Some(10.0), 30.0), Some(300));
        // Zero nb_frames is treated as missing.
        assert_eq!(estimate_frames(Some(0), Some(10.0), 30.0), Some(300));
        // Rounds to the nearest frame.
        assert_eq!(estimate_frames(None, Some(1.0), 29.97), Some(30));
        assert_eq!(
            estimate_frames(None, Some(0.967633), 29.97002997002997),
            Some(29)
        );
    }

    #[test]
    fn estimate_frames_returns_none_when_unknown_or_invalid() {
        assert_eq!(estimate_frames(None, None, 30.0), None);
        assert_eq!(estimate_frames(None, Some(10.0), 0.0), None);
        assert_eq!(estimate_frames(None, Some(10.0), f64::NAN), None);
        assert_eq!(estimate_frames(None, Some(0.0), 30.0), None);
        assert_eq!(estimate_frames(None, Some(-5.0), 30.0), None);
        // Rounds down to zero frames.
        assert_eq!(estimate_frames(None, Some(0.01), 24.0), None);
    }

    // ---- ETA formatting

    #[test]
    fn eta_formats_minutes_and_seconds() {
        assert_eq!(format_eta(Some(0.0)), "00:00");
        assert_eq!(format_eta(Some(12.0)), "00:12");
        assert_eq!(format_eta(Some(12.4)), "00:12");
        assert_eq!(format_eta(Some(125.0)), "02:05");
        assert_eq!(format_eta(Some(3599.0)), "59:59");
    }

    #[test]
    fn eta_formats_hours() {
        assert_eq!(format_eta(Some(3850.0)), "1:04:10");
        assert_eq!(format_eta(Some(3600.0)), "1:00:00");
        assert_eq!(format_eta(Some(36000.0)), "10:00:00");
    }

    #[test]
    fn eta_unknown_values_show_placeholder() {
        assert_eq!(format_eta(None), "--:--");
        assert_eq!(format_eta(Some(-1.0)), "--:--");
        assert_eq!(format_eta(Some(f64::NAN)), "--:--");
        assert_eq!(format_eta(Some(f64::INFINITY)), "--:--");
    }

    #[test]
    fn compute_eta_uses_average_frame_time() {
        // 30 of 90 frames in 10 seconds -> 2 seconds left.
        let eta = compute_eta(30, Some(90), Duration::from_secs(10)).unwrap();
        assert!(approx(eta, 20.0));
        assert_eq!(compute_eta(90, Some(90), Duration::from_secs(10)), Some(0.0));
        assert_eq!(compute_eta(100, Some(90), Duration::from_secs(10)), Some(0.0));
    }

    #[test]
    fn compute_eta_is_unknown_without_progress_totals_or_elapsed() {
        assert_eq!(compute_eta(0, Some(90), Duration::from_secs(10)), None);
        assert_eq!(compute_eta(10, None, Duration::from_secs(10)), None);
        assert_eq!(compute_eta(10, Some(0), Duration::from_secs(10)), None);
        assert_eq!(compute_eta(10, Some(90), Duration::ZERO), None);
    }

    // ---- Audio codec compatibility

    #[test]
    fn audio_is_copied_for_mp4_and_mov_compatible_codecs() {
        for codec in ["aac", "mp3", "ac3", "eac3", "alac", "flac", "AAC", "Mp3"] {
            for container in [OutputContainer::Mp4, OutputContainer::Mov] {
                assert_eq!(
                    audio_args(container, Some(codec)),
                    vec!["-c:a".to_string(), "copy".to_string()],
                    "expected copy for {codec} in {container:?}"
                );
            }
        }
    }

    #[test]
    fn audio_falls_back_to_aac_for_mp4_and_mov_incompatible_codecs() {
        for codec in ["opus", "vorbis", "pcm_s16le", "pcm_s24le", "wmav2", "dts"] {
            for container in [OutputContainer::Mp4, OutputContainer::Mov] {
                assert_eq!(
                    audio_args(container, Some(codec)),
                    vec![
                        "-c:a".to_string(),
                        "aac".to_string(),
                        "-b:a".to_string(),
                        "192k".to_string()
                    ],
                    "expected AAC fallback for {codec} in {container:?}"
                );
            }
        }
    }

    #[test]
    fn audio_is_always_copied_in_mkv() {
        for codec in ["aac", "opus", "vorbis", "flac", "pcm_s16le", "thd"] {
            assert_eq!(
                audio_args(OutputContainer::Mkv, Some(codec)),
                vec!["-c:a".to_string(), "copy".to_string()]
            );
        }
    }

    #[test]
    fn audio_args_are_empty_without_audio() {
        for container in [OutputContainer::Mp4, OutputContainer::Mkv, OutputContainer::Mov] {
            assert!(audio_args(container, None).is_empty());
        }
    }

    // ---- Encoder CLI arguments

    /// Call `encoder_args` with pipe size equal to output size (no scale).
    fn encoder_args_same_size(
        input: &Path,
        width: u32,
        height: u32,
        frame_rate: &str,
        settings: VideoEncodeSettings,
        container: OutputContainer,
        audio_codec: Option<&str>,
        output: &Path,
    ) -> Vec<String> {
        encoder_args(
            input,
            width,
            height,
            width,
            height,
            frame_rate,
            settings,
            container,
            audio_codec,
            output,
        )
    }

    fn seq(args: &[String]) -> Vec<&str> {
        args.iter().map(String::as_str).collect()
    }

    fn contains_seq(haystack: &[String], needle: &[&str]) -> bool {
        haystack
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .windows(needle.len())
            .any(|window| window == needle)
    }

    fn settings(encoder: ResolvedEncoder, crf: u32) -> VideoEncodeSettings {
        VideoEncodeSettings {
            encoder,
            crf,
            blend_strength: 1.0,
            grain: 0,
        }
    }

    #[test]
    fn nvenc_args_match_the_required_recipe() {
        let args = encoder_args_same_size(
            Path::new("input.mp4"),
            320,
            180,
            "30000/1001",
            settings(ResolvedEncoder::Nvenc, 18),
            OutputContainer::Mp4,
            Some("aac"),
            Path::new("out.mp4"),
        );
        assert_eq!(seq(&args)[0..3], ["-hide_banner", "-loglevel", "error"]);
        // Raw rgb24 pipe input with exact frame-rate fraction.
        assert!(contains_seq(
            &args,
            &["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x180", "-r", "30000/1001", "-i", "pipe:0"]
        ));
        // Original file is the second input, used only for audio.
        assert!(contains_seq(&args, &["-i", "input.mp4", "-map", "0:v:0", "-map", "1:a?"]));
        assert!(contains_seq(
            &args,
            &[
                "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "18", "-b:v", "0",
                "-pix_fmt", "yuv420p"
            ]
        ));
        assert!(contains_seq(&args, &["-movflags", "+faststart"]));
        assert!(contains_seq(&args, &["-c:a", "copy"]));
        assert_eq!(args.last().unwrap(), "out.mp4");
    }

    #[test]
    fn x264_args_match_the_required_recipe() {
        let args = encoder_args_same_size(
            Path::new("clip.mkv"),
            640,
            360,
            "60/1",
            settings(ResolvedEncoder::X264, 20),
            OutputContainer::Mkv,
            Some("opus"),
            Path::new("clip.pixlift_tmp.mkv"),
        );
        assert!(contains_seq(
            &args,
            &[
                "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"
            ]
        ));
        // MKV has no faststart and always copies audio.
        assert!(!args.iter().any(|arg| arg == "-movflags"));
        assert!(contains_seq(&args, &["-c:a", "copy"]));
        assert_eq!(args.last().unwrap(), "clip.pixlift_tmp.mkv");
    }

    #[test]
    fn faststart_is_added_only_for_mp4_and_mov() {
        for (container, expected) in [
            (OutputContainer::Mp4, true),
            (OutputContainer::Mov, true),
            (OutputContainer::Mkv, false),
        ] {
            let args = encoder_args_same_size(
                Path::new("in.mp4"),
                320,
                180,
                "30/1",
                settings(ResolvedEncoder::X264, 18),
                container,
                None,
                Path::new("out.tmp"),
            );
            assert_eq!(
                contains_seq(&args, &["-movflags", "+faststart"]),
                expected,
                "faststart mismatch for {container:?}"
            );
        }
    }

    #[test]
    fn encoder_args_use_aac_fallback_for_mp4_opus_and_omit_audio_args_when_silent() {
        let with_opus = encoder_args_same_size(
            Path::new("in.mkv"),
            320,
            180,
            "30/1",
            settings(ResolvedEncoder::X264, 18),
            OutputContainer::Mp4,
            Some("opus"),
            Path::new("out.mp4"),
        );
        assert!(contains_seq(&with_opus, &["-c:a", "aac", "-b:a", "192k"]));
        assert!(!contains_seq(&with_opus, &["-c:a", "copy"]));

        let silent = encoder_args_same_size(
            Path::new("in.mp4"),
            320,
            180,
            "30/1",
            settings(ResolvedEncoder::Nvenc, 18),
            OutputContainer::Mp4,
            None,
            Path::new("out.mp4"),
        );
        assert!(!silent.iter().any(|arg| arg == "-c:a"));
        // `-map 1:a?` stays optional, so a silent input still encodes.
        assert!(contains_seq(&silent, &["-map", "1:a?"]));
    }

    #[test]
    fn scale_filter_downscales_2x_outputs_with_lanczos() {
        assert_eq!(
            scale_filter(2880, 5120, 1440, 2560).as_deref(),
            Some("scale=1440:2560:flags=lanczos")
        );
        assert_eq!(scale_filter(2880, 5120, 2880, 5120), None);
    }

    #[test]
    fn encoder_args_pipe_carries_4x_frames_and_scales_for_2x_output() {
        let args = encoder_args(
            Path::new("in.mp4"),
            2880,
            5120,
            1440,
            2560,
            "30/1",
            settings(ResolvedEncoder::HevcNvenc, 18),
            OutputContainer::Mp4,
            Some("aac"),
            Path::new("out.mp4"),
        );
        assert!(contains_seq(
            &args,
            &["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "2880x5120", "-r", "30/1", "-i", "pipe:0"]
        ));
        assert!(contains_seq(&args, &["-vf", "scale=1440:2560:flags=lanczos"]));
        // A 4x output matches the pipe size, so no filter is added.
        let no_filter = encoder_args(
            Path::new("in.mp4"),
            1440,
            2560,
            1440,
            2560,
            "30/1",
            settings(ResolvedEncoder::Nvenc, 18),
            OutputContainer::Mp4,
            None,
            Path::new("out.mp4"),
        );
        assert!(!no_filter.iter().any(|arg| arg == "-vf"));
    }

    #[test]
    fn decoder_args_read_rgb24_frames_from_stdout() {
        let args = decoder_args(Path::new("in.webm"));
        assert!(contains_seq(&args, &["-i", "in.webm", "-map", "0:v:0"]));
        assert!(contains_seq(&args, &["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]));
        assert!(args.iter().any(|arg| arg == "-an"));
    }

    // ---- Temp filename & extension classification

    #[test]
    fn temp_output_path_is_a_sibling_with_pixlift_tmp_marker() {
        assert_eq!(
            temp_output_path(Path::new("C:/vids/cat.mp4")).unwrap(),
            PathBuf::from("C:/vids/cat.pixlift_tmp.mp4")
        );
        assert_eq!(
            temp_output_path(Path::new("dir/clip.final.mkv")).unwrap(),
            PathBuf::from("dir/clip.final.pixlift_tmp.mkv")
        );
        assert_eq!(
            temp_output_path(Path::new("clip.MOV")).unwrap(),
            PathBuf::from("clip.pixlift_tmp.MOV")
        );
        // Different extension than the final output, and in the same folder.
        let output = Path::new("C:/out/video.mp4");
        let temp = temp_output_path(output).unwrap();
        assert_eq!(temp.parent(), output.parent());
        assert_ne!(temp, output);
    }

    #[test]
    fn temp_output_path_rejects_missing_extension_or_name() {
        assert!(temp_output_path(Path::new("C:/vids/noext")).is_err());
        assert!(temp_output_path(Path::new("C:/vids/")).is_err());
        assert!(temp_output_path(Path::new("")).is_err());
    }

    #[test]
    fn extension_classification_covers_common_video_formats() {
        assert_eq!(classify_extension("mp4"), Some(VideoContainer::Mp4));
        assert_eq!(classify_extension("MP4"), Some(VideoContainer::Mp4));
        assert_eq!(classify_extension("mkv"), Some(VideoContainer::Mkv));
        assert_eq!(classify_extension("mov"), Some(VideoContainer::Mov));
        assert_eq!(classify_extension("webm"), Some(VideoContainer::Webm));
        assert_eq!(classify_extension("avi"), Some(VideoContainer::Avi));
        assert_eq!(classify_extension(".mkv"), Some(VideoContainer::Mkv));
        for other in ["png", "jpg", "onnx", "", "mp5", "mkvv"] {
            assert_eq!(classify_extension(other), None, "expected None for {other:?}");
        }
        assert_eq!(video_container(Path::new("C:/clips/Cat.MOV")), Some(VideoContainer::Mov));
        assert!(!is_video_path(Path::new("C:/pics/cat.png")));
        assert!(is_video_path(Path::new("C:/clips/cat.avi")));
    }

    #[test]
    fn output_container_only_accepts_h264_friendly_containers() {
        assert_eq!(output_container(Path::new("a.mp4")).unwrap(), OutputContainer::Mp4);
        assert_eq!(output_container(Path::new("a.MKV")).unwrap(), OutputContainer::Mkv);
        assert_eq!(output_container(Path::new("a.mov")).unwrap(), OutputContainer::Mov);
        for bad in ["a.webm", "a.avi", "a.png", "a", ""] {
            assert!(output_container(Path::new(bad)).is_err(), "expected Err for {bad:?}");
        }
    }

    // ---- Encoder selection

    #[test]
    fn encoder_resolution_follows_auto_and_nvenc_probe_rules() {
        // Landscape 1440x2560 with Auto: within 4096 -> h264_nvenc.
        assert_eq!(
            resolve_encoder(VideoEncoder::Auto, 1440, 2560, true, true).unwrap(),
            ResolvedEncoder::Nvenc
        );
        assert_eq!(
            resolve_encoder(VideoEncoder::Auto, 1440, 2560, true, false).unwrap(),
            ResolvedEncoder::Nvenc
        );
        assert_eq!(
            resolve_encoder(VideoEncoder::Auto, 1440, 2560, false, true).unwrap(),
            ResolvedEncoder::X264
        );
        assert_eq!(
            resolve_encoder(VideoEncoder::Nvenc, 1440, 2560, true, true).unwrap(),
            ResolvedEncoder::Nvenc
        );
        assert!(resolve_encoder(VideoEncoder::Nvenc, 1440, 2560, false, true).is_err());
        assert_eq!(
            resolve_encoder(VideoEncoder::HevcNvenc, 1440, 2560, false, true).unwrap(),
            ResolvedEncoder::HevcNvenc
        );
        assert!(resolve_encoder(VideoEncoder::HevcNvenc, 1440, 2560, true, false).is_err());
        assert_eq!(
            resolve_encoder(VideoEncoder::X264, 1440, 2560, true, true).unwrap(),
            ResolvedEncoder::X264
        );
        assert_eq!(
            resolve_encoder(VideoEncoder::X264, 1440, 2560, false, false).unwrap(),
            ResolvedEncoder::X264
        );
    }

    #[test]
    fn auto_routes_over_4096_outputs_to_hevc_nvenc_or_x264() {
        // Reproduced bug: 720x1280 @ 4x = 2880x5120 exceeds h264_nvenc 4096.
        assert_eq!(
            resolve_encoder(VideoEncoder::Auto, 2880, 5120, true, true).unwrap(),
            ResolvedEncoder::HevcNvenc
        );
        // HEVC NVENC unavailable: Auto falls back to libx264.
        assert_eq!(
            resolve_encoder(VideoEncoder::Auto, 2880, 5120, true, false).unwrap(),
            ResolvedEncoder::X264
        );
        // Exactly 4096 still fits h264_nvenc; 4097 routes to HEVC.
        assert_eq!(
            resolve_encoder(VideoEncoder::Auto, 4096, 4096, true, true).unwrap(),
            ResolvedEncoder::Nvenc
        );
        assert_eq!(
            resolve_encoder(VideoEncoder::Auto, 4097, 100, true, true).unwrap(),
            ResolvedEncoder::HevcNvenc
        );
        // Over 8192: neither NVENC encoder fits, so x264 runs.
        assert_eq!(
            resolve_encoder(VideoEncoder::Auto, 8193, 100, true, true).unwrap(),
            ResolvedEncoder::X264
        );
    }

    #[test]
    fn manual_nvenc_fails_fast_over_4096_with_clear_message() {
        let error = resolve_encoder(VideoEncoder::Nvenc, 2880, 5120, true, true)
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "h264_nvenc supports max 4096x4096 (requested 2880x5120). Switch Encoder to Auto, HEVC NVENC, or x264."
        );
        assert!(resolve_encoder(VideoEncoder::Nvenc, 4097, 100, true, true).is_err());
        assert!(resolve_encoder(VideoEncoder::Nvenc, 100, 4097, true, true).is_err());
        // Exactly 4096 is allowed.
        assert!(resolve_encoder(VideoEncoder::Nvenc, 4096, 4096, true, true).is_ok());
    }

    #[test]
    fn manual_hevc_nvenc_fails_fast_over_8192_with_clear_message() {
        assert_eq!(
            resolve_encoder(VideoEncoder::HevcNvenc, 2880, 5120, true, true).unwrap(),
            ResolvedEncoder::HevcNvenc
        );
        assert!(resolve_encoder(VideoEncoder::HevcNvenc, 8192, 8192, true, true).is_ok());
        let error = resolve_encoder(VideoEncoder::HevcNvenc, 9000, 100, true, true)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("8192x8192") && error.contains("9000x100") && error.contains("x264"),
            "unexpected message: {error}"
        );
        assert!(resolve_encoder(VideoEncoder::HevcNvenc, 100, 8193, true, true).is_err());
    }

    #[test]
    fn encoder_labels_and_codec_names_match_ffmpeg_names() {
        assert_eq!(ResolvedEncoder::Nvenc.label(), "H.264 NVENC");
        assert_eq!(ResolvedEncoder::Nvenc.codec_name(), "h264_nvenc");
        assert_eq!(ResolvedEncoder::HevcNvenc.label(), "HEVC NVENC");
        assert_eq!(ResolvedEncoder::HevcNvenc.codec_name(), "hevc_nvenc");
        assert_eq!(ResolvedEncoder::X264.label(), "x264");
        assert_eq!(ResolvedEncoder::X264.codec_name(), "libx264");
    }

    #[test]
    fn check_encoder_dimensions_enforces_hardware_limits() {
        assert!(check_encoder_dimensions(ResolvedEncoder::Nvenc, 4096, 4096).is_ok());
        assert!(check_encoder_dimensions(ResolvedEncoder::Nvenc, 4097, 4096).is_err());
        assert!(check_encoder_dimensions(ResolvedEncoder::HevcNvenc, 8192, 8192).is_ok());
        assert!(check_encoder_dimensions(ResolvedEncoder::HevcNvenc, 8192, 8193).is_err());
        // x264 has no such limit.
        assert!(check_encoder_dimensions(ResolvedEncoder::X264, 16384, 16384).is_ok());
    }

    #[test]
    fn hevc_nvenc_args_use_required_recipe_and_hvc1_tag_for_mp4_and_mov() {
        for (container, expect_tag) in [
            (OutputContainer::Mp4, true),
            (OutputContainer::Mov, true),
            (OutputContainer::Mkv, false),
        ] {
            let args = encoder_args_same_size(
                Path::new("input.mp4"),
                2880,
                5120,
                "30/1",
                settings(ResolvedEncoder::HevcNvenc, 18),
                container,
                Some("aac"),
                Path::new("out.tmp"),
            );
            assert!(contains_seq(
                &args,
                &[
                    "-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "18", "-b:v",
                    "0", "-pix_fmt", "yuv420p"
                ]
            ));
            assert_eq!(
                contains_seq(&args, &["-tag:v", "hvc1"]),
                expect_tag,
                "hvc1 tag mismatch for {container:?}"
            );
        }
        // H.264 output never carries the hvc1 tag.
        let h264 = encoder_args_same_size(
            Path::new("input.mp4"),
            640,
            360,
            "30/1",
            settings(ResolvedEncoder::Nvenc, 18),
            OutputContainer::Mp4,
            None,
            Path::new("out.tmp"),
        );
        assert!(!contains_seq(&h264, &["-tag:v", "hvc1"]));
    }

    // ---- FFmpeg stderr capture

    #[test]
    fn stderr_capture_keeps_first_lines_key_lines_and_tail() {
        let mut capture = StderrCapture::new();
        capture.feed(b"[h264_nvenc @ 0001] InitializeEncoder failed: invalid param (1)\n");
        capture.feed(b"[h264_nvenc @ 0001] Width 2880 exceeds maximum 4096\n");
        for index in 0..40 {
            let line = format!("shutdown line {index} padding padding padding\n");
            capture.feed(line.as_bytes());
        }
        capture.feed(b"[h264_nvenc @ 0001] Failed to set dimensions\n");
        let output = capture.finish();
        // First lines are kept, even far away from the tail.
        assert!(output.contains("InitializeEncoder failed: invalid param"));
        assert!(output.contains("Width 2880 exceeds maximum 4096"));
        // Keyword line from the middle is kept.
        assert!(output.contains("Failed to set dimensions"));
        // Tail is kept too.
        assert!(output.contains("shutdown line 39"));
        // Output stays bounded.
        assert!(output.chars().count() < 2600);
    }

    #[test]
    fn stderr_capture_handles_short_split_and_empty_output() {
        // Short output: head covers everything, no duplicated sections.
        let mut capture = StderrCapture::new();
        capture.feed(b"Error opening input\nNo such file\n");
        let output = capture.finish();
        assert!(output.contains("Error opening input"));
        assert!(output.contains("No such file"));
        assert!(!output.contains("..."));

        // Chunk split inside a line still yields the complete line.
        let mut capture = StderrCapture::new();
        capture.feed(b"[hevc_nv");
        capture.feed(b"enc] Failed to init\n");
        assert!(capture.finish().contains("[hevc_nvenc] Failed to init"));

        // Empty stderr yields an empty string.
        assert_eq!(StderrCapture::new().finish(), "");
    }

    // ---- ffprobe JSON parsing

    const SAMPLE_PROBE: &str = r#"{
        "streams": [
            {
                "index": 0,
                "codec_name": "mjpeg",
                "codec_type": "video",
                "width": 600,
                "height": 600,
                "r_frame_rate": "90000/1",
                "disposition": { "attached_pic": 1 }
            },
            {
                "index": 1,
                "codec_name": "h264",
                "codec_type": "video",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "30000/1001",
                "avg_frame_rate": "30000/1001",
                "duration": "12.345000",
                "nb_frames": "370",
                "disposition": { "attached_pic": 0 }
            },
            {
                "index": 2,
                "codec_name": "aac",
                "codec_type": "audio",
                "r_frame_rate": "0/0"
            }
        ],
        "format": { "duration": "12.345000" }
    }"#;

    #[test]
    fn probe_json_extracts_video_audio_and_exact_rate() {
        let info = parse_probe_json(SAMPLE_PROBE).unwrap();
        assert_eq!(info.width, 1920);
        assert_eq!(info.height, 1080);
        assert_eq!(info.r_frame_rate, "30000/1001");
        assert!(approx(info.fps, 29.97002997002997));
        assert_eq!(info.duration_secs, Some(12.345));
        assert_eq!(info.estimated_frames, Some(370));
        assert!(info.has_audio);
        assert_eq!(info.audio_codec.as_deref(), Some("aac"));
    }

    #[test]
    fn probe_json_falls_back_to_duration_times_fps_without_nb_frames() {
        let json = r#"{
            "streams": [
                {
                    "codec_type": "video",
                    "width": 640,
                    "height": 360,
                    "r_frame_rate": "60/1",
                    "nb_frames": "N/A"
                }
            ],
            "format": { "duration": "10.000000" }
        }"#;
        let info = parse_probe_json(json).unwrap();
        assert_eq!(info.r_frame_rate, "60/1");
        assert_eq!(info.fps, 60.0);
        assert_eq!(info.estimated_frames, Some(600));
        assert!(!info.has_audio);
        assert_eq!(info.audio_codec, None);
    }

    #[test]
    fn probe_json_uses_avg_frame_rate_when_r_frame_rate_is_unusable() {
        let json = r#"{
            "streams": [
                {
                    "codec_type": "video",
                    "width": 320,
                    "height": 240,
                    "r_frame_rate": "0/0",
                    "avg_frame_rate": "24/1"
                }
            ]
        }"#;
        let info = parse_probe_json(json).unwrap();
        assert_eq!(info.r_frame_rate, "24/1");
        assert_eq!(info.fps, 24.0);
        assert_eq!(info.duration_secs, None);
        assert_eq!(info.estimated_frames, None);
    }

    #[test]
    fn probe_json_reports_invalid_input() {
        assert!(parse_probe_json("not json").is_err());
        assert!(parse_probe_json("{}").is_err());
        assert!(parse_probe_json(r#"{"streams": []}"#).is_err());
        assert!(parse_probe_json(
            r#"{"streams": [{"codec_type": "video", "width": 0, "height": 0, "r_frame_rate": "30/1"}]}"#
        )
        .is_err());
        assert!(parse_probe_json(
            r#"{"streams": [{"codec_type": "video", "width": 10, "height": 10, "r_frame_rate": "0/0"}]}"#
        )
        .is_err());
    }

    // ---- RGB preview helpers

    #[test]
    fn rgb_to_rgba_adds_full_alpha() {
        let rgb = [10u8, 20, 30, 40, 50, 60];
        let rgba = rgb_to_rgba(&rgb, 2);
        assert_eq!(rgba, vec![10, 20, 30, 255, 40, 50, 60, 255]);
        assert_eq!(rgb_to_rgba(&[], 0), Vec::<u8>::new());
    }

    fn realism_settings(encoder: ResolvedEncoder, blend: f32, grain: u32) -> VideoEncodeSettings {
        VideoEncodeSettings {
            encoder,
            crf: 18,
            blend_strength: blend,
            grain,
        }
    }

    #[test]
    fn filter_builder_fast_path_100_no_grain_uses_vf_scale() {
        let args = encoder_args(
            Path::new("in.mp4"),
            2880,
            5120,
            1440,
            2560,
            "30/1",
            realism_settings(ResolvedEncoder::HevcNvenc, 1.0, 0),
            OutputContainer::Mp4,
            Some("aac"),
            Path::new("out.mp4"),
        );
        assert!(contains_seq(&args, &["-vf", "scale=1440:2560:flags=lanczos"]));
        assert!(!args.iter().any(|a| a == "-filter_complex"));
        assert!(!args.iter().any(|a| a.contains("noise=")));
        assert!(contains_seq(&args, &["-map", "0:v:0"]));
    }

    #[test]
    fn filter_builder_fast_path_100_grain2_appends_noise() {
        let args = encoder_args(
            Path::new("in.mp4"),
            1440,
            2560,
            1440,
            2560,
            "30/1",
            realism_settings(ResolvedEncoder::Nvenc, 1.0, 2),
            OutputContainer::Mp4,
            None,
            Path::new("out.mp4"),
        );
        assert!(contains_seq(&args, &["-vf", "noise=alls=2:allf=t+u"]));
        assert!(!args.iter().any(|a| a == "-filter_complex"));
    }

    #[test]
    fn filter_builder_blend_65_grain2_uses_filter_complex() {
        let args = encoder_args(
            Path::new("in.mp4"),
            2880,
            5120,
            1440,
            2560,
            "30/1",
            realism_settings(ResolvedEncoder::HevcNvenc, 0.65, 2),
            OutputContainer::Mp4,
            Some("aac"),
            Path::new("out.mp4"),
        );
        // find the filter_complex argument value
        let fc_idx = args.iter().position(|a| a == "-filter_complex").unwrap();
        let filter = &args[fc_idx + 1];
        assert!(filter.contains("setsar=1"));
        assert!(filter.contains("[ai][orig]blend=all_mode=normal:all_opacity=0.650"));
        assert!(filter.contains("all_opacity=0.650"));
        assert!(filter.contains("shortest=1"));
        assert!(filter.contains("noise=alls=2:allf=t+u"));
        assert!(filter.contains("format=yuv420p[vout]"));
        assert!(contains_seq(&args, &["-map", "[vout]"]));
        assert!(contains_seq(&args, &["-map", "1:a?"]));
    }

    #[test]
    fn filter_builder_blend_65_grain0_no_noise() {
        let args = encoder_args(
            Path::new("in.mp4"),
            1440,
            2560,
            1440,
            2560,
            "30/1",
            realism_settings(ResolvedEncoder::Nvenc, 0.65, 0),
            OutputContainer::Mp4,
            None,
            Path::new("out.mp4"),
        );
        let fc_idx = args.iter().position(|a| a == "-filter_complex").unwrap();
        let filter = &args[fc_idx + 1];
        assert!(filter.contains("setsar=1"));
        assert!(filter.contains("[ai][orig]blend=all_mode=normal:all_opacity=0.650"));
        assert!(filter.contains("all_opacity=0.650"));
        assert!(!filter.contains("noise="));
    }

    #[test]
    fn clamp_preview_timestamp_clamps_to_duration_minus_epsilon() {
        assert_eq!(clamp_preview_timestamp(Some(10.0), 5.0), 5.0);
        assert_eq!(clamp_preview_timestamp(Some(10.0), 9.99), 9.9);
        assert_eq!(clamp_preview_timestamp(Some(10.0), -1.0), 0.0);
        assert_eq!(clamp_preview_timestamp(Some(10.0), 100.0), 9.9);
        assert_eq!(clamp_preview_timestamp(None, 5.0), 5.0);
    }
}
