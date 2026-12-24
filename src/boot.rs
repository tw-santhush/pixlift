//! Boot / coin-insert screen for the Phase 8 arcade theme.
//!
//! Diagnostics are wired to REAL PixLift state (GPU, model, FFmpeg). No fake
//! benchmark numbers.

use egui::{Color32, Ui};

#[derive(Clone, Debug, Default)]
pub struct BootDiagnostics {
    pub app_version: String,
    pub gpu_label: String,
    pub model_label: String,
    pub model_installed: bool,
    pub ffmpeg_ok: bool,
    pub nvenc_h264: bool,
    pub nvenc_hevc: bool,
    pub credits: u8,
    pub skip_boot: bool,
}

pub fn render(ui: &mut Ui, diag: &BootDiagnostics) {
    ui.label(format!("APP / ROM: PixLift {} [OK]", diag.app_version));
    ui.label(format!("VRAM / GPU: {} [{}]", diag.gpu_label, if diag.gpu_label.is_empty() { "MISSING" } else { "OK" }));
    ui.label(format!(
        "AI MODEL: {} [{}]",
        diag.model_label,
        if diag.model_installed { "ARMED" } else { "MISSING" }
    ));
    ui.label(format!(
        "FFMPEG: {} [{}]",
        if diag.ffmpeg_ok { "OK" } else { "MISSING" },
        if diag.ffmpeg_ok { "OK" } else { "MISSING" }
    ));
    ui.label(format!(
        "NVENC: H.264={} HEVC={}",
        if diag.nvenc_h264 { "OK" } else { "NO" },
        if diag.nvenc_hevc { "OK" } else { "NO" }
    ));
    ui.label(format!("CREDITS: {:02}", diag.credits));
    let _ = Color32::WHITE;
}
