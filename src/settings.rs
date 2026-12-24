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
    #[serde(default = "default_true")]
    pub live_wallpaper: bool,
    #[serde(default)]
    pub batch_output_dir: Option<PathBuf>,
    #[serde(default)]
    pub skip_boot_screen: bool,
    #[serde(default = "default_true")]
    pub crt_fx_enabled: bool,
    #[serde(default)]
    pub recent_scores: Vec<BenchmarkScore>,
}

fn default_true() -> bool {
    true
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
            live_wallpaper: true,
            batch_output_dir: None,
            skip_boot_screen: false,
            crt_fx_enabled: true,
            recent_scores: Vec::new(),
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
            live_wallpaper: false,
            batch_output_dir: Some(PathBuf::from("C:/out")),
            skip_boot_screen: true,
            crt_fx_enabled: false,
            recent_scores: vec![BenchmarkScore {
                output_name: "a.png".to_string(),
                resolution: "100x100".to_string(),
                scale: 4,
                elapsed_secs: 1.0,
                model_short: "m".to_string(),
            }],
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
    fn nan_blend_falls_back() {
        let json = r#"{"last_model_path":null,"scale":4,"tile_size":256,"gpu_choice":"auto","encoder":"auto","crf":18,"blend_strength":null,"grain":0}"#;
        // blend_strength null -> parse error -> default
        assert_eq!(Settings::from_json(json), Settings::default());
    }
}