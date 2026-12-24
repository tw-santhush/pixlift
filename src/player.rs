//! Synchronized split-screen video player backed by two raw `rgb24` FFmpeg pipes.
//!
//! Decodes the original video and the upscaled video (either a full export or
//! a temporary 2-second preview clip) in parallel at a modest preview resolution
//! (capped to [`MAX_PREVIEW_PLAY_WIDTH`], even dimensions) and sends paired
//! frames over a bounded `sync_channel(2)` so RAM stays flat.
//!
//! Both child `ffmpeg.exe` processes are guaranteed killed and waited when
//! paused/stopped, on EOF loop reset, on error, and on [`Drop`].

use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use egui::Context;

use crate::video;

/// Maximum width of decoded preview playback frames so CPU & RAM stay tiny.
pub const MAX_PREVIEW_PLAY_WIDTH: u32 = 960;
/// Duration of the on-demand preview clip rendered before full export.
pub const PREVIEW_CLIP_SECS: f64 = 2.0;

/// Compute even preview playback dimensions capped at `max_width`, preserving
/// aspect ratio. Never returns zero or odd dimensions.
pub fn preview_play_dims(src_w: u32, src_h: u32, max_width: u32) -> (u32, u32) {
    if src_w == 0 || src_h == 0 {
        return (2, 2);
    }
    let cap = max_width.max(2);
    let scale = if src_w > cap {
        cap as f64 / src_w as f64
    } else {
        1.0
    };
    let mut w = (src_w as f64 * scale).round().max(2.0) as u32;
    let mut h = (src_h as f64 * scale).round().max(2.0) as u32;
    // Make even for consistent video scaling & alignment.
    if w % 2 != 0 {
        w = w.saturating_sub(1).max(2);
    }
    if h % 2 != 0 {
        h = h.saturating_sub(1).max(2);
    }
    (w, h)
}

/// Clamp a preview clip range `(start_secs, duration_secs)` safely inside a
/// video's duration. If the requested start is near the end, pulls `start`
/// back so the clip still spans up to `clip_secs`. For videos shorter than
/// `clip_secs`, returns `(0.0, total_duration)`.
pub fn preview_clip_range(duration_secs: Option<f64>, start_secs: f64, clip_secs: f64) -> (f64, f64) {
    let wanted_dur = if clip_secs.is_finite() && clip_secs > 0.0 {
        clip_secs
    } else {
        PREVIEW_CLIP_SECS
    };
    let clean_start = if start_secs.is_finite() && start_secs > 0.0 {
        start_secs
    } else {
        0.0
    };
    match duration_secs {
        Some(total) if total.is_finite() && total > 0.0 => {
            if total <= wanted_dur {
                (0.0, total)
            } else {
                let start = clean_start.min((total - wanted_dur).max(0.0));
                (start, wanted_dur)
            }
        }
        _ => (clean_start, wanted_dur),
    }
}

/// One synchronized pair of original + upscaled frames ready for texture upload.
pub struct FramePair {
    pub orig_rgb: Vec<u8>,
    pub up_rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub frame_idx: u64,
    pub pts_secs: f64,
}

/// Parameters to launch a synchronized [`SplitPlayer`].
pub struct SplitPlayerConfig {
    pub ffmpeg: PathBuf,
    pub orig_path: PathBuf,
    pub up_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub start_secs: f64,
    pub clip_duration_secs: Option<f64>,
    pub is_temp_clip: bool,
}

/// Owns the background decoding thread and guarantees clean teardown on `Drop`.
pub struct SplitPlayer {
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    pub rx: Receiver<FramePair>,
    pub err_rx: Receiver<String>,
    handle: Option<JoinHandle<()>>,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub start_secs: f64,
    pub clip_duration_secs: Option<f64>,
    pub is_temp_clip: bool,
    pub up_path: PathBuf,
}

impl SplitPlayer {
    pub fn start(cfg: SplitPlayerConfig, ctx: Context) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<FramePair>(2);
        let (err_tx, err_rx) = mpsc::channel::<String>();

        let w = cfg.width.max(2);
        let h = cfg.height.max(2);
        let fps = if cfg.fps.is_finite() && cfg.fps > 0.0 {
            cfg.fps
        } else {
            30.0
        };
        let frame_interval = Duration::from_secs_f64((1.0 / fps).clamp(0.004, 0.25));
        let frame_bytes = (w as usize) * (h as usize) * 3;

        let stop_t = stop.clone();
        let paused_t = paused.clone();
        let ffmpeg = cfg.ffmpeg;
        let orig_path = cfg.orig_path;
        let up_path = cfg.up_path.clone();
        let start_secs = cfg.start_secs.max(0.0);
        let clip_dur = cfg.clip_duration_secs.filter(|d| d.is_finite() && *d > 0.0);
        let is_temp_clip = cfg.is_temp_clip;

        let handle = thread::Builder::new()
            .name("pixlift-split-player".to_string())
            .spawn(move || {
                while !stop_t.load(Ordering::Relaxed) {
                    let orig_start = start_secs;
                    let up_start = if is_temp_clip { 0.0 } else { start_secs };

                    let mut child_orig = match spawn_scaled_pipe(
                        &ffmpeg,
                        &orig_path,
                        w,
                        h,
                        orig_start,
                        clip_dur,
                    ) {
                        Ok(c) => c,
                        Err(e) => {
                            let _ = err_tx.send(format!("Preview decoder A failed: {e}"));
                            break;
                        }
                    };
                    let mut child_up = match spawn_scaled_pipe(
                        &ffmpeg,
                        &up_path,
                        w,
                        h,
                        up_start,
                        clip_dur,
                    ) {
                        Ok(c) => c,
                        Err(e) => {
                            kill_and_wait(&mut child_orig);
                            let _ = err_tx.send(format!("Preview decoder B failed: {e}"));
                            break;
                        }
                    };

                    let (Some(out_a), Some(out_b)) =
                        (child_orig.stdout.take(), child_up.stdout.take())
                    else {
                        kill_and_wait(&mut child_orig);
                        kill_and_wait(&mut child_up);
                        let _ = err_tx.send("Failed to capture FFmpeg preview pipes.".to_string());
                        break;
                    };

                    let mut reader_a = BufReader::new(out_a);
                    let mut reader_b = BufReader::new(out_b);
                    let mut frame_idx: u64 = 0;
                    let mut next_deadline = Instant::now();
                    let mut decoded_any = false;

                    loop {
                        if stop_t.load(Ordering::Relaxed) {
                            break;
                        }
                        while paused_t.load(Ordering::Relaxed) {
                            if stop_t.load(Ordering::Relaxed) {
                                break;
                            }
                            thread::sleep(Duration::from_millis(20));
                            next_deadline = Instant::now();
                        }
                        if stop_t.load(Ordering::Relaxed) {
                            break;
                        }

                        let mut buf_a = vec![0u8; frame_bytes];
                        let mut buf_b = vec![0u8; frame_bytes];
                        let ok_a = read_exact_or_eof(&mut reader_a, &mut buf_a);
                        let ok_b = read_exact_or_eof(&mut reader_b, &mut buf_b);
                        if !ok_a || !ok_b {
                            break;
                        }
                        decoded_any = true;

                        let pts_secs = start_secs + frame_idx as f64 / fps;
                        let pair = FramePair {
                            orig_rgb: buf_a,
                            up_rgb: buf_b,
                            width: w,
                            height: h,
                            frame_idx,
                            pts_secs,
                        };
                        frame_idx += 1;

                        // Wait until frame deadline in small slices so Stop is instant.
                        let now = Instant::now();
                        if next_deadline > now {
                            let mut remaining = next_deadline - now;
                            while remaining > Duration::ZERO && !stop_t.load(Ordering::Relaxed) {
                                let step = remaining.min(Duration::from_millis(15));
                                thread::sleep(step);
                                remaining = remaining.saturating_sub(step);
                            }
                        }
                        next_deadline = Instant::now() + frame_interval;

                        if stop_t.load(Ordering::Relaxed) {
                            break;
                        }
                        if tx.send(pair).is_err() {
                            stop_t.store(true, Ordering::Relaxed);
                            break;
                        }
                        ctx.request_repaint();
                    }

                    drop(reader_a);
                    drop(reader_b);
                    kill_and_wait(&mut child_orig);
                    kill_and_wait(&mut child_up);

                    if !decoded_any {
                        let _ = err_tx.send(
                            "Split preview player could not decode frames from the video files."
                                .to_string(),
                        );
                        break;
                    }
                    // Loop seamlessly unless stop was requested.
                }
            })
            .ok();

        Self {
            stop,
            paused,
            rx,
            err_rx,
            handle,
            width: w,
            height: h,
            fps,
            start_secs,
            clip_duration_secs: clip_dur,
            is_temp_clip,
            up_path: cfg.up_path,
        }
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for SplitPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn spawn_scaled_pipe(
    ffmpeg: &Path,
    input: &Path,
    w: u32,
    h: u32,
    start_secs: f64,
    clip_duration_secs: Option<f64>,
) -> std::io::Result<Child> {
    let mut cmd = video::hidden_command(ffmpeg);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if start_secs > 0.001 {
        cmd.args(["-ss", &format!("{start_secs:.3}")]);
    }
    if let Some(dur) = clip_duration_secs {
        cmd.args(["-t", &format!("{dur:.3}")]);
    }
    cmd.args(["-i"])
        .arg(input)
        .args([
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            &format!("scale={w}:{h}:flags=bilinear"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
}

fn read_exact_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> bool {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => return false,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
    true
}

fn kill_and_wait(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// Deterministic temp preview clip path for a given video input & start time.
pub fn temp_preview_clip_path(input: &Path, start_secs: f64, scale: u32) -> PathBuf {
    // Simple FNV-1a 64-bit hash to avoid adding a hashing crate.
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in input.to_string_lossy().as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    for b in format!("{start_secs:.2}:{scale}").as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    std::env::temp_dir().join(format!("pixlift_preview_{hash:016x}.mp4"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_play_dims_caps_width_keeps_aspect_and_even() {
        // 1920x1080 capped to 960 -> 960x540 (exact even)
        assert_eq!(preview_play_dims(1920, 1080, 960), (960, 540));
        // Smaller than cap stays original (rounded down to even if odd)
        assert_eq!(preview_play_dims(640, 360, 960), (640, 360));
        assert_eq!(preview_play_dims(641, 361, 960), (640, 360));
        // Portrait video capped by width
        let (w, h) = preview_play_dims(1080, 1920, 960);
        assert_eq!(w, 960);
        assert_eq!(h % 2, 0);
        assert!((h as f32 - 1706.0).abs() <= 2.0);
        // Zero dims safely return minimum even pair
        assert_eq!(preview_play_dims(0, 0, 960), (2, 2));
    }

    #[test]
    fn preview_clip_range_clamps_inside_short_and_long_videos() {
        // Normal clip inside long video
        assert_eq!(preview_clip_range(Some(20.0), 5.0, 2.0), (5.0, 2.0));
        // Start near the end pulls back to keep a full 2s clip
        assert_eq!(preview_clip_range(Some(10.0), 9.5, 2.0), (8.0, 2.0));
        // Short video shorter than 2s returns full video from 0
        assert_eq!(preview_clip_range(Some(1.2), 0.5, 2.0), (0.0, 1.2));
        // Negative / NaN start clamps to 0
        assert_eq!(preview_clip_range(Some(10.0), -3.0, 2.0), (0.0, 2.0));
        assert_eq!(preview_clip_range(Some(10.0), f64::NAN, 2.0), (0.0, 2.0));
        // Unknown duration keeps requested start and clip duration
        assert_eq!(preview_clip_range(None, 3.0, 2.0), (3.0, 2.0));
    }
}
