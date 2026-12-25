//! Persistent user settings for PixLift.
//!
//! Stored as JSON in `%LOCALAPPDATA%\\PixLift\\settings.json`. Missing, corrupt,
//! or unwritable files never panic; [`load`] falls back to [`Settings::default`]
//! and [`save`] returns an error the caller can ignore.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct BenchmarkScore {
    pub output_name: String,
    pub resolution: String,
    pub scale: u32,
    pub elapsed_secs: f32,
    pub model_short: String,
}

/// GPU choice persisted by the GUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GpuChoice {
    #[default]
    Auto,
    DeviceId(i32),
    Cpu,
}

/// Target output resolution preset for the GUI (short-side based).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TargetResolution {
    P720,
    #[default]
    P1080,
    K2,
    K4,
}

impl TargetResolution {
    /// Short-side target in pixels.
    pub fn short_side(self) -> u32 {
        match self {
            Self::P720 => 720,
            Self::P1080 => 1080,
            Self::K2 => 1440,
            Self::K4 => 2160,
        }
    }

    /// Small badge tag, e.g. `4K` or `1080P`.
    pub fn tag(self) -> &'static str {
        match self {
            Self::P720 => "720P",
            Self::P1080 => "1080P",
            Self::K2 => "2K",
            Self::K4 => "4K",
        }
    }

    /// Button and header label, e.g. `4K` or `1080p`.
    pub fn label(self) -> &'static str {
        match self {
            Self::P720 => "720p",
            Self::P1080 => "1080p",
            Self::K2 => "2K",
            Self::K4 => "4K",
        }
    }
}

/// Plan produced by [`resolve_target_dims`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetPlan {
    pub out_w: u32,
    pub out_h: u32,
    pub ai_scale: u32,
    pub needs_resize: bool,
}

/// Resolve output dimensions for a target preset, preserving aspect ratio
/// based on the shorter side. Rounds `out_w`/`out_h` to the nearest even
/// integer. `ai_scale` is 2 when `min(in_w, in_h) * 2 >= target_short`,
/// otherwise 4. `needs_resize` is true when the AI pass size differs from
/// the target size.
pub fn resolve_target_dims(in_w: u32, in_h: u32, target: TargetResolution) -> TargetPlan {
    if in_w == 0 || in_h == 0 {
        return TargetPlan {
            out_w: 0,
            out_h: 0,
            ai_scale: 4,
            needs_resize: true,
        };
    }
    let target_short = target.short_side();
    let (short, long, portrait) = if in_w <= in_h {
        (in_w, in_h, true)
    } else {
        (in_h, in_w, false)
    };
    let ratio = long as f64 / short as f64;
    let out_short = target_short;
    let out_long_raw = target_short as f64 * ratio;
    let round_even = |v: f64| -> u32 {
        let r = v.round() as u32;
        if r % 2 == 0 {
            r
        } else {
            r + 1
        }
    };
    let out_short_e = round_even(out_short as f64);
    let out_long_e = round_even(out_long_raw);
    let (out_w, out_h) = if portrait {
        (out_short_e, out_long_e)
    } else {
        (out_long_e, out_short_e)
    };
    let min_in = in_w.min(in_h);
    let ai_scale = if min_in.saturating_mul(2) >= target_short {
        2
    } else {
        4
    };
    let needs_resize = in_w.saturating_mul(ai_scale) != out_w || in_h.saturating_mul(ai_scale) != out_h;
    TargetPlan {
        out_w,
        out_h,
        ai_scale,
        needs_resize,
    }
}

/// Video encoder choice persisted by the GUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EncoderChoice {
    #[default]
    Auto,
    H264Nvenc,
    HevcNvenc,
    X264,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EngineMode {
    Fast,
    HqRealistic,
}

impl Default for EngineMode {
    fn default() -> Self {
        EngineMode::Fast
    }
}


/// Persistent PixLift settings.

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    pub last_model_path: Option<PathBuf>,
    pub scale: u32,
    pub tile_size: usize,
    pub gpu_choice: GpuChoice,
    pub encoder: EncoderChoice,
    pub crf: u32,
    pub blend_strength: f32,
    pub grain: u32,
    #[serde(default = "default_target_resolution")]
    pub target_resolution: TargetResolution,
    #[serde(default = "default_true")]
    pub live_wallpaper: bool,
    #[serde(default)]
    pub batch_output_dir: Option<PathBuf>,
    #[serde(default)]
    pub skip_boot_screen: bool,
    #[serde(default = "default_true")]
    pub crt_fx_enabled: bool,
    #[serde(default = "default_true")]
    pub sfx_enabled: bool,
    #[serde(default = "default_sfx_volume")]
    pub sfx_volume: f32,
    #[serde(default)]
    pub last_update_check_unix: Option<u64>,
    #[serde(default)]
    pub skipped_update_version: Option<String>,
    #[serde(default)]
    pub recent_scores: Vec<BenchmarkScore>,
    /// Engine mode: Fast (ONNX/DirectML) or HQ Realistic (SeedVR2 subprocess).
    #[serde(default)]
    pub engine_mode: EngineMode,
    /// HQ model variant.
    #[serde(default)]
    pub hq_model: crate::hq_engine::HqModel,
    /// Optional custom HQ engine install directory.
    #[serde(default)]
    pub hq_dir: Option<PathBuf>,
}

fn default_true() -> bool {
    true
}

fn default_sfx_volume() -> f32 {
    0.30
}

fn default_target_resolution() -> TargetResolution {
    TargetResolution::K4
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            last_model_path: None,
            scale: 4,
            tile_size: 256,
            gpu_choice: GpuChoice::Auto,
            encoder: EncoderChoice::Auto,
            crf: 18,
            blend_strength: 1.0,
            grain: 0,
            target_resolution: TargetResolution::K4,
            live_wallpaper: true,
            batch_output_dir: None,
            skip_boot_screen: false,
            crt_fx_enabled: true,
            sfx_enabled: true,
            sfx_volume: 0.30,
            last_update_check_unix: None,
            skipped_update_version: None,
            recent_scores: Vec::new(),
            engine_mode: EngineMode::Fast,
            hq_model: crate::hq_engine::HqModel::Q8,
            hq_dir: None,
        }
    }
}

impl Settings {
    /// Clamp ranges and validate enum-ish fields. Idempotent.
    pub fn sanitize(&mut self) {
        if self.scale != 2 && self.scale != 4 {
            self.scale = 4;
        }
        // Tile sizes accepted by the GUI; anything else falls back to 256.
        const TILE_OPTIONS: [usize; 6] = [0, 128, 256, 512, 768, 1024];
        if !TILE_OPTIONS.contains(&self.tile_size) {
            self.tile_size = 256;
        }
        if self.crf < 14 {
            self.crf = 14;
        } else if self.crf > 28 {
            self.crf = 28;
        }
        if !self.blend_strength.is_finite() {
            self.blend_strength = 1.0;
        } else {
            self.blend_strength = self.blend_strength.clamp(0.0, 1.0);
        }
        if self.grain > 12 {
            self.grain = 12;
        }
        if !self.sfx_volume.is_finite() {
            self.sfx_volume = 0.30;
        } else {
            self.sfx_volume = self.sfx_volume.clamp(0.0, 1.0);
        }
    }

    /// Parse JSON, sanitizing on success and falling back to default on
    /// any error.
    pub fn from_json(text: &str) -> Self {
        match serde_json::from_str::<Settings>(text) {
            Ok(mut settings) => {
                settings.sanitize();
                settings
            }
            Err(_) => Self::default(),
        }
    }

    /// Serialize to pretty JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }
}

/// Path to `%LOCALAPPDATA%\\PixLift\\settings.json`, or `None` when
/// `LOCALAPPDATA` is unset/empty.
pub fn settings_path() -> Option<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")?;
    if base.is_empty() {
        return None;
    }
    Some(Path::new(&base).join("PixLift").join("settings.json"))
}

/// Load settings from disk, sanitizing and falling back to defaults on any
/// error (missing file, corrupt JSON, unreadable).
pub fn load() -> Settings {
    let Some(path) = settings_path() else {
        return Settings::default();
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Settings::default();
    };
    Settings::from_json(&text)
}

/// Save settings to disk. Creates the parent directory if needed. Returns
/// an error (never panics) on any I/O failure.
pub fn save(settings: &Settings) -> std::io::Result<()> {
    let Some(path) = settings_path() else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "LOCALAPPDATA is not set",
        ));
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let text = settings.to_json();
    std::fs::write(&path, text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trip() {
        let original = Settings {
            last_model_path: Some(PathBuf::from("C:/models/foo.onnx")),
            scale: 2,
            tile_size: 512,
            gpu_choice: GpuChoice::DeviceId(3),
            encoder: EncoderChoice::HevcNvenc,
            crf: 20,
            blend_strength: 0.65,
            grain: 4,
            target_resolution: TargetResolution::K2,
            live_wallpaper: false,
            batch_output_dir: Some(PathBuf::from("C:/out")),
            skip_boot_screen: true,
            crt_fx_enabled: false,
            sfx_enabled: false,
            sfx_volume: 0.42,
            last_update_check_unix: Some(1_700_000_000),
            skipped_update_version: Some("v9.9.9".to_string()),
            recent_scores: vec![BenchmarkScore {
                output_name: "a.png".to_string(),
                resolution: "100x100".to_string(),
                scale: 4,
                elapsed_secs: 1.0,
                model_short: "m".to_string(),
            }],
            engine_mode: EngineMode::Fast,
            hq_model: crate::hq_engine::HqModel::Q8,
            hq_dir: None,
        };
        let json = original.to_json();
        let parsed = Settings::from_json(&json);
        assert_eq!(parsed, original);
    }

    #[test]
    fn corrupt_json_falls_back_to_default() {
        assert_eq!(Settings::from_json("not json at all"), Settings::default());
        assert_eq!(Settings::from_json(""), Settings::default());
        assert_eq!(Settings::from_json("{broken"), Settings::default());
    }

    #[test]
    fn out_of_range_values_are_clamped() {
        let json = r#"{
            "last_model_path": null,
            "scale": 99,
            "tile_size": 999,
            "gpu_choice": "auto",
            "encoder": "auto",
            "crf": 100,
            "blend_strength": 2.5,
            "grain": 99
        }"#;
        let s = Settings::from_json(json);
        assert_eq!(s.scale, 4);
        assert_eq!(s.tile_size, 256);
        assert_eq!(s.crf, 28);
        assert_eq!(s.blend_strength, 1.0);
        assert_eq!(s.grain, 12);
    }

    #[test]
    fn legacy_json_defaults_sfx_fields() {
        let json = r#"{
            "last_model_path": null,
            "scale": 4,
            "tile_size": 256,
            "gpu_choice": "auto",
            "encoder": "auto",
            "crf": 18,
            "blend_strength": 1.0,
            "grain": 0
        }"#;
        let s = Settings::from_json(json);
        assert!(s.sfx_enabled);
        assert!((s.sfx_volume - 0.30).abs() < f32::EPSILON);
    }

    #[test]
    fn v2_json_defaults_phase8_fields() {
        let json = r#"{
            "last_model_path": null,
            "scale": 4,
            "tile_size": 256,
            "gpu_choice": "auto",
            "encoder": "auto",
            "crf": 18,
            "blend_strength": 1.0,
            "grain": 0,
            "live_wallpaper": true,
            "batch_output_dir": null
        }"#;
        let s = Settings::from_json(json);
        assert!(!s.skip_boot_screen);
        assert!(s.crt_fx_enabled);
        assert!(s.sfx_enabled);
        assert!(s.last_update_check_unix.is_none());
        assert!(s.skipped_update_version.is_none());
        assert!(s.recent_scores.is_empty());
    }

    #[test]
    fn v1_json_defaults_new_fields() {
        let json = r#"{
            "last_model_path": null,
            "scale": 4,
            "tile_size": 256,
            "gpu_choice": "auto",
            "encoder": "auto",
            "crf": 18,
            "blend_strength": 1.0,
            "grain": 0
        }"#;
        let s = Settings::from_json(json);
        assert!(s.live_wallpaper);
        assert!(s.batch_output_dir.is_none());
    }

    #[test]
    fn resolve_target_dims_cases() {
        use TargetResolution::*;
        let p = resolve_target_dims(720, 1280, P1080);
        assert_eq!((p.out_w, p.out_h, p.ai_scale, p.needs_resize), (1080, 1920, 2, true));
        let p = resolve_target_dims(720, 1280, K2);
        assert_eq!((p.out_w, p.out_h, p.ai_scale, p.needs_resize), (1440, 2560, 2, false));
        let p = resolve_target_dims(720, 1280, K4);
        assert_eq!((p.out_w, p.out_h, p.ai_scale, p.needs_resize), (2160, 3840, 4, true));
        let p = resolve_target_dims(1280, 720, K4);
        assert_eq!((p.out_w, p.out_h, p.ai_scale, p.needs_resize), (3840, 2160, 4, true));
        // odd dimensions produce even outputs
        let p = resolve_target_dims(721, 1281, P1080);
        assert!(p.out_w % 2 == 0 && p.out_h % 2 == 0);
    }

    #[test]
    fn nan_blend_falls_back() {
        let json = r#"{"last_model_path":null,"scale":4,"tile_size":256,"gpu_choice":"auto","encoder":"auto","crf":18,"blend_strength":null,"grain":0}"#;
        // blend_strength null -> parse error -> default
        assert_eq!(Settings::from_json(json), Settings::default());
    }
}