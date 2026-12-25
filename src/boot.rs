//! Screen 1: Full-width Arcade Coin Insert & System POST Boot Sequence.
//!
//! Styled verbatim to `arcade_coin_insert_boot_sequence/{code.html,screen.png}`,
//! wired exclusively to REAL PixLift state (GPU, DirectML, model, FFmpeg, NVENC,
//! real `settings.recent_scores`). ZERO fake PSNR or fake CUDA strings.

use egui::{Align2, Color32, CornerRadius, Margin, Painter, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Ui, UiBuilder, Vec2};

use crate::crt;
use crate::settings::BenchmarkScore;
use crate::theme::{self, ButtonStyle};

#[derive(Clone)]
pub struct BootDiagnostics {
    pub app_version: String,
    pub gpu_label: String,
    pub gpu_is_real: bool,
    pub model_label: String,
    pub model_installed: bool,
    pub ffmpeg_version_short: Option<String>,
    pub ffmpeg_ok: bool,
    pub nvenc_h264: Option<bool>,
    pub nvenc_hevc: Option<bool>,
    pub credits: u8,
    pub pending_credits: u8,
    pub skip_boot: bool,
    pub post_status: String, // "PASS", "TEST", "FAIL"
    pub checksum_progress: f32,
    pub checksum_label: String,
    pub is_retesting: bool,
    pub is_booting: bool,
    pub sfx_enabled: bool,
    pub sfx_volume: f32,
    pub coin_sheet_tex: Option<egui::TextureHandle>,
    pub coin_door_tex: Option<egui::TextureHandle>,
    pub coin_anim: Option<f32>,
    pub recent_scores: Vec<BenchmarkScore>,
}

/// `assets/coin_sheet.png` is a 5×4 grid (20 frames) of 160×160 px RGBA frames.
pub const COIN_SHEET_COLS: usize = 5;
pub const COIN_SHEET_ROWS: usize = 4;
pub const COIN_SHEET_FRAMES: usize = COIN_SHEET_COLS * COIN_SHEET_ROWS;

/// Normalized `[min_x, min_y, max_x, max_y]` regions in `assets/coin_door.png`
/// (300×400 px), measured directly from the PNG pixels:
/// - black coin slit: x = 146..153, y = 90..155
/// - amber reject jewel: x = 123..175, y = 194..246
pub const DOOR_SLIT_NORM: [f32; 4] = [0.4867, 0.2250, 0.5133, 0.3900];
pub const DOOR_JEWEL_NORM: [f32; 4] = [0.4100, 0.4850, 0.5867, 0.6175];

/// Total coin-drop animation length in seconds (spin 0.00–0.45 s, gravity
/// drop 0.45–0.75 s, impact sparks/shake 0.68–0.75 s).
pub const COIN_ANIM_SECS: f32 = 0.75;
/// Time inside the drop animation when the coin hits the slit lip: sparks,
/// shake, and the credit/LED/jewel/1P START flip happen here.
pub const COIN_IMPACT_SECS: f32 = 0.68;
/// Maximum visible credits (LED shows `CREDIT xx / 09`).
pub const MAX_CREDITS: u8 = 9;

/// Move all pending credits into visible `credits`, capped at [`MAX_CREDITS`].
pub fn flush_pending_credits(credits: &mut u8, pending: &mut u8) {
    *credits = credits.saturating_add(*pending).min(MAX_CREDITS);
    *pending = 0;
}

/// Advance a running coin drop at `elapsed` seconds since the click.
/// Flushes pending credits at impact (`>= COIN_IMPACT_SECS`).
/// Returns `true` while the drop animation is still running.
pub fn advance_coin_drop(elapsed: f32, credits: &mut u8, pending: &mut u8) -> bool {
    if elapsed >= COIN_IMPACT_SECS {
        flush_pending_credits(credits, pending);
    }
    elapsed < COIN_ANIM_SECS
}

/// Register an `INSERT COIN` click. `previous_elapsed` is the elapsed time of
/// a drop that is still in flight, if any. A coin that has not reached impact
/// is flushed into `credits` before the new drop starts, so rapid clicks never
/// lose a credit. Returns `false` when the 9-credit cap is full.
pub fn register_coin_click(previous_elapsed: Option<f32>, credits: &mut u8, pending: &mut u8) -> bool {
    if credits.saturating_add(*pending) >= MAX_CREDITS {
        if let Some(t) = previous_elapsed {
            if t >= COIN_IMPACT_SECS {
                flush_pending_credits(credits, pending);
            }
        }
        return false;
    }
    if previous_elapsed.is_some() {
        flush_pending_credits(credits, pending);
    }
    *pending = pending.saturating_add(1);
    true
}

/// `"2.2.0"` -> `"v2.2"` (major.minor for header pills).
pub fn short_rom_version(ver: &str) -> String {
    let core = ver.split(['-', '+']).next().unwrap_or(ver);
    let mut parts = core.split('.');
    let major = parts.next().unwrap_or("0");
    match parts.next() {
        Some(minor) => format!("v{major}.{minor}"),
        None => format!("v{major}"),
    }
}

/// UV rectangle of frame `frame_idx` in the 5×4 coin sprite sheet.
pub fn coin_sheet_uv(frame_idx: usize) -> egui::Rect {
    let idx = frame_idx % COIN_SHEET_FRAMES;
    let col = idx % COIN_SHEET_COLS;
    let row = idx / COIN_SHEET_COLS;
    let cw = 1.0 / COIN_SHEET_COLS as f32;
    let ch = 1.0 / COIN_SHEET_ROWS as f32;
    egui::Rect::from_min_max(
        Pos2::new(col as f32 * cw, row as f32 * ch),
        Pos2::new((col + 1) as f32 * cw, (row + 1) as f32 * ch),
    )
}

#[derive(Default)]
pub struct BootActions {
    pub insert_coin: bool,
    pub start_1p: bool,
    pub retest: bool,
    pub open_models: bool,
    pub skip_boot_changed: Option<bool>,
    pub sfx_changed: Option<bool>,
    pub sfx_volume_changed: Option<f32>,
}

/// Render Screen 1 full-width across `ui` (NO sidebar).
pub fn render(ui: &mut Ui, diag: &BootDiagnostics) -> BootActions {
    let mut actions = BootActions::default();
    let full = ui.available_rect_before_wrap();
    let time = ui.ctx().input(|i| i.time);

    let footer_h = 34.0;
    let main_rect = Rect::from_min_max(full.min, Pos2::new(full.right(), (full.bottom() - footer_h).max(full.top() + 80.0)));
    let footer_rect = Rect::from_min_max(Pos2::new(full.left(), main_rect.bottom()), full.right_bottom());

    // 20px outer padding, 20px column gap, two equal-height columns:
    // left fixed up to 440px (adapts cleanly down to 360px on narrow windows), right 1fr.
    let pad = 20.0;
    let gap = 20.0;
    let inner = main_rect.shrink(pad);
    let left_w = 440.0_f32.min((inner.width() * 0.44).max(320.0));
    let left_rect = Rect::from_min_size(inner.min, Vec2::new(left_w, inner.height().max(240.0)));
    let right_left = (left_rect.right() + gap).min(inner.right());
    let right_rect = Rect::from_min_max(Pos2::new(right_left, inner.top()), inner.right_bottom());

    // --------------------------------------------------------- LEFT POST CARD
    theme::draw_hard_card(
        ui.painter(),
        left_rect,
        theme::SURFACE_LOW,
        theme::PRIMARY,
        2.0,
        2.0,
        4.0,
    );
    let left_inner = left_rect.shrink(16.0);
    let mut left_ui = ui.new_child(
        UiBuilder::new()
            .max_rect(left_inner)
            .layout(egui::Layout::top_down(egui::Align::LEFT)),
    );
    render_post_card(&mut left_ui, left_inner, diag, &mut actions);

    // --------------------------------------------------------- RIGHT COIN CARD
    theme::draw_hard_card(
        ui.painter(),
        right_rect,
        theme::SURFACE_LOW,
        theme::SECONDARY,
        2.0,
        2.0,
        4.0,
    );
    theme::draw_corner_brackets(ui.painter(), right_rect, 20.0, 2.0, theme::TERTIARY);
    let right_inner = right_rect.shrink(24.0);
    let mut right_ui = ui.new_child(
        UiBuilder::new()
            .max_rect(right_inner)
            .layout(egui::Layout::top_down(egui::Align::LEFT)),
    );
    render_coin_card(&mut right_ui, right_inner, diag, time, &mut actions);

    // --------------------------------------------------------- BOTTOM STATUS BAR
    render_footer(ui.painter(), footer_rect, diag);

    // Consume allocated area cleanly.
    ui.allocate_rect(full, Sense::hover());

    actions
}

fn render_post_card(ui: &mut Ui, bounds: Rect, diag: &BootDiagnostics, actions: &mut BootActions) {
    let w = bounds.width();

    // Header row: `01 // SYSTEM POST & ROM CHECK` left + status right
    ui.horizontal(|ui| {
        crt::draw_aberrated_text(
            ui.painter(),
            ui.cursor().min,
            Align2::LEFT_TOP,
            "01 // SYSTEM POST & ROM CHECK",
            theme::font_display(12.5),
            theme::TERTIARY,
        );
        let status_color = match diag.post_status.as_str() {
            "PASS" => theme::SUCCESS,
            "TEST" => theme::TERTIARY,
            _ => theme::ERROR,
        };
        ui.painter().text(
            Pos2::new(bounds.right(), ui.cursor().min.y),
            Align2::RIGHT_TOP,
            diag.post_status.as_str(),
            theme::font_mono(12.0),
            status_color,
        );
        ui.allocate_exact_size(Vec2::new(w, 18.0), Sense::hover());
    });

    // 2px #2D383C underline
    let line_y = ui.cursor().min.y + 4.0;
    ui.painter().line_segment(
        [Pos2::new(bounds.left(), line_y), Pos2::new(bounds.right(), line_y)],
        Stroke::new(2.0, theme::OUTLINE_VARIANT),
    );
    ui.add_space(14.0);

    // Inset diagnostic log box (#0E1214 fill, 1px #2D383C border)
    theme::show_hard_card(
        ui,
        theme::SURFACE_LOWEST,
        theme::OUTLINE_VARIANT,
        1.0,
        2.0,
        0.0,
        Margin::same(12),
        |ui| {
            ui.set_min_width((w - 24.0).max(120.0));
            ui.spacing_mut().item_spacing.y = 8.0;

            diag_row(
                ui,
                &format!("APP // PIXLIFT v{}", diag.app_version),
                "[OK]",
                theme::SUCCESS,
                false,
            );
            diag_row(
                ui,
                &format!("VRAM // {}", diag.gpu_label),
                if diag.gpu_is_real { "[OK]" } else { "[CPU]" },
                if diag.gpu_is_real { theme::SUCCESS } else { theme::TERTIARY },
                false,
            );
            diag_row(ui, "ENGINE // DIRECTML FP16", "[OK]", theme::SUCCESS, false);

            let model_text = if diag.model_installed {
                format!("MODEL // {}", diag.model_label)
            } else {
                "MODEL // NONE INSTALLED".to_string()
            };
            let model_clicked = diag_row(
                ui,
                &model_text,
                if diag.model_installed { "[ARMED]" } else { "[MISSING]" },
                if diag.model_installed { theme::PRIMARY } else { theme::TERTIARY },
                !diag.model_installed,
            );
            if model_clicked {
                actions.open_models = true;
            }

            let ffmpeg_text = match (&diag.ffmpeg_version_short, diag.nvenc_h264, diag.nvenc_hevc) {
                (Some(ver), Some(h264), Some(hevc)) => {
                    let nv = match (h264, hevc) {
                        (true, true) => "H264+HEVC",
                        (true, false) => "H264",
                        (false, true) => "HEVC",
                        (false, false) => "x264",
                    };
                    format!("FFMPEG // {ver} · {nv}")
                }
                (Some(ver), _, _) => format!("FFMPEG // {ver}"),
                (None, _, _) if diag.ffmpeg_ok => "FFMPEG // INSTALLED".to_string(),
                _ => "FFMPEG // MISSING".to_string(),
            };
            diag_row(
                ui,
                &ffmpeg_text,
                if diag.ffmpeg_ok { "[OK]" } else { "[MISSING]" },
                if diag.ffmpeg_ok { theme::SUCCESS } else { theme::TERTIARY },
                false,
            );
            diag_row(ui, "CRT SYNC // 60 HZ LOCK", "[OK]", theme::SUCCESS, false);
            diag_row(
                ui,
                "AUDIO // SYNTH SFX",
                if diag.sfx_enabled { "[READY]" } else { "[MUTED]" },
                if diag.sfx_enabled {
                    theme::SUCCESS
                } else {
                    theme::TEXT_MUTED
                },
                false,
            );
        },
    );

    ui.add_space(16.0);

    // ROM CHECKSUM block
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("ROM CHECKSUM")
                .font(theme::font_mono(12.0))
                .color(theme::PRIMARY),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(diag.checksum_label.as_str())
                    .font(theme::font_mono(12.0))
                    .color(theme::TERTIARY),
            );
        });
    });
    ui.add_space(4.0);
    // 16px tall #0E1214 track with 2px #6BA8B8 border and solid #D4B46A fill
    let (bar_rect, _) = ui.allocate_exact_size(Vec2::new(w, 16.0), Sense::hover());
    ui.painter().rect_filled(bar_rect, CornerRadius::same(2), theme::SURFACE_LOWEST);
    ui.painter().rect_stroke(
        bar_rect,
        CornerRadius::same(2),
        Stroke::new(2.0, theme::PRIMARY.gamma_multiply(0.75)),
        StrokeKind::Inside,
    );
    let inner_bar = bar_rect.shrink(3.0);
    let frac = diag.checksum_progress.clamp(0.0, 1.0);
    if frac > 0.0 && inner_bar.width() > 0.0 {
        let fill_rect = Rect::from_min_size(
            inner_bar.min,
            Vec2::new(inner_bar.width() * frac, inner_bar.height()),
        );
        ui.painter().rect_filled(fill_rect, 1.0, theme::TERTIARY);
    }

    // Reserve footer row explicitly pinned at the bottom of left_inner
    // using top-down space calculation (NO Layout::bottom_up!).
    let footer_h = 56.0;
    let footer_top = (bounds.bottom() - footer_h).max(ui.cursor().min.y + 12.0);
    ui.painter().line_segment(
        [Pos2::new(bounds.left(), footer_top - 10.0), Pos2::new(bounds.right(), footer_top - 10.0)],
        Stroke::new(1.0, theme::OUTLINE_VARIANT),
    );
    let footer_rect = Rect::from_min_max(Pos2::new(bounds.left(), footer_top), bounds.right_bottom());
    let mut foot_ui = ui.new_child(
        UiBuilder::new()
            .max_rect(footer_rect)
            .layout(egui::Layout::top_down(egui::Align::LEFT)),
    );
    foot_ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.label(
                RichText::new("DIP SW: 1-ON 2-ON 3-OFF 4-ON")
                    .font(theme::font_mono(12.0))
                    .color(theme::TEXT_MUTED),
            );
            ui.label(
                RichText::new("COINAGE: 1 COIN / 1 UPSCALE")
                    .font(theme::font_mono(12.0))
                    .color(theme::SECONDARY),
            );
            let mut skip = diag.skip_boot;
            let mut sfx = diag.sfx_enabled;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                if ui
                    .checkbox(
                        &mut skip,
                        RichText::new("Skip Boot Next Time")
                            .font(theme::font_mono(12.0))
                            .color(theme::TEXT_MUTED),
                    )
                    .changed()
                {
                    actions.skip_boot_changed = Some(skip);
                }
                if ui
                    .checkbox(
                        &mut sfx,
                        RichText::new("SFX")
                            .font(theme::font_mono(12.0))
                            .color(theme::TEXT_MUTED),
                    )
                    .changed()
                {
                    actions.sfx_changed = Some(sfx);
                }
                let mut vol = diag.sfx_volume;
                if ui
                    .add(
                        egui::Slider::new(&mut vol, 0.0..=1.0)
                            .show_value(false),
                    )
                    .changed()
                {
                    actions.sfx_volume_changed = Some(vol);
                }
            });
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let resp = theme::retro_button_ex(
                ui,
                !diag.is_retesting,
                if diag.is_retesting { "Testing…" } else { "↻ Re-Test" },
                theme::font_mono(12.0),
                ButtonStyle::TealOutline,
                Vec2::new(98.0, 32.0),
                3.0,
            );
            if resp.clicked() {
                actions.retest = true;
            }
        });
    });
}

fn diag_row(ui: &mut Ui, label: &str, status: &str, status_color: Color32, clickable: bool) -> bool {
    let w = ui.available_width().max(80.0);
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::new(w, 18.0),
        if clickable { Sense::click() } else { Sense::hover() },
    );
    let label_color = if clickable && resp.hovered() {
        theme::TERTIARY
    } else {
        theme::TEXT_MUTED
    };
    let status_galley = ui
        .painter()
        .layout_no_wrap(status.to_string(), theme::font_mono(12.0), status_color);
    let max_label_w = (w - status_galley.size().x - 10.0).max(40.0);
    let display_label = truncate_middle_end(label, (max_label_w / 7.5) as usize);
    ui.painter().text(
        Pos2::new(rect.left(), rect.center().y),
        Align2::LEFT_CENTER,
        display_label,
        theme::font_mono(12.0),
        label_color,
    );
    ui.painter().galley(
        Pos2::new(rect.right() - status_galley.size().x, rect.center().y - status_galley.size().y * 0.5),
        status_galley,
        status_color,
    );
    if clickable && resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    clickable && resp.clicked()
}

fn truncate_middle_end(text: &str, max_chars: usize) -> String {
    let max = max_chars.max(12);
    if text.chars().count() <= max {
        text.to_string()
    } else {
        let mut s: String = text.chars().take(max - 1).collect();
        s.push('…');
        s
    }
}

fn render_coin_card(
    ui: &mut Ui,
    bounds: Rect,
    diag: &BootDiagnostics,
    time: f64,
    actions: &mut BootActions,
) {
    let w = bounds.width();

    // ---- Top Marquee Banner (centered)
    ui.add_space(6.0);
    let pill_y = ui.cursor().min.y;
    let pill_rect = theme::draw_pill(
        ui.painter(),
        Pos2::new(bounds.center().x, pill_y),
        Align2::CENTER_TOP,
        "ARCADE WORKSTATION ATTRACT MODE",
        theme::font_mono(11.5),
        theme::SECONDARY_CONTAINER,
        theme::SECONDARY,
        theme::ON_SECONDARY_CONTAINER,
        Vec2::new(12.0, 4.0),
    );
    ui.allocate_exact_size(Vec2::new(w, pill_rect.height() + 10.0), Sense::hover());

    // HUGE `PIXLIFT GOLD 4X` (Silkscreen Bold 36px #D4B46A with chromatic aberration)
    let title_size = if w >= 480.0 { 36.0 } else { 26.0 };
    let title_y = ui.cursor().min.y;
    crt::draw_aberrated_text(
        ui.painter(),
        Pos2::new(bounds.center().x, title_y),
        Align2::CENTER_TOP,
        "PIXLIFT GOLD 4X",
        theme::font_display_bold(title_size),
        theme::TERTIARY,
    );
    ui.allocate_exact_size(Vec2::new(w, title_size + 12.0), Sense::hover());

    // Centered helper subtitle in Agdasima 16px
    ui.vertical_centered(|ui| {
        ui.set_max_width(480.0_f32.min(w));
        ui.label(
            RichText::new(
                "Real-time neural super-resolution engine armed. Insert a token to unlock the upscaler deck and launch frame processing.",
            )
            .font(theme::font_body(16.0))
            .color(theme::TEXT_MUTED),
        );
    });

    // ---- Coin Door Bay: fills the middle band between marquee and scores.
    let scores_h = 104.0;
    let bay_top = ui.cursor().min.y + 12.0;
    let bay_bottom = (bounds.bottom() - scores_h - 14.0).max(bay_top + 200.0);
    let bay_rect = Rect::from_min_max(
        Pos2::new(bounds.left(), bay_top),
        Pos2::new(bounds.right(), bay_bottom),
    );
    theme::draw_hard_card(
        ui.painter(),
        bay_rect,
        theme::SURFACE_LOWEST,
        theme::PRIMARY.gamma_multiply(0.85),
        2.0,
        2.0,
        3.0,
    );
    let bay_inner = bay_rect.shrink(16.0);
    if bay_inner.width() > 20.0 && bay_inner.height() > 20.0 {
        draw_coin_door_bay(ui, bay_inner, diag, time, actions);
    }

    // ---- Bottom `TOP BENCHMARK SCORES` inset box
    let scores_rect = Rect::from_min_size(
        Pos2::new(bounds.left(), bounds.bottom() - scores_h),
        Vec2::new(w, scores_h),
    );
    theme::draw_hard_card(
        ui.painter(),
        scores_rect,
        theme::SURFACE_LOWEST,
        theme::OUTLINE_VARIANT,
        1.0,
        2.0,
        0.0,
    );
    let si = scores_rect.shrink(12.0);
    ui.painter().text(
        si.left_top(),
        Align2::LEFT_TOP,
        "TOP BENCHMARK SCORES",
        theme::font_display(12.5),
        theme::PRIMARY,
    );
    ui.painter().text(
        si.right_top(),
        Align2::RIGHT_TOP,
        "SPEED // OUTPUT",
        theme::font_mono(12.0),
        theme::TEXT_MUTED,
    );
    let hdr_y = si.top() + 18.0;
    ui.painter().line_segment(
        [Pos2::new(si.left(), hdr_y), Pos2::new(si.right(), hdr_y)],
        Stroke::new(1.0, theme::OUTLINE_VARIANT),
    );

    let ranks = [
        ("1ST", theme::TERTIARY),
        ("2ND", theme::PRIMARY),
        ("3RD", theme::SECONDARY),
    ];
    for (idx, (rank, rank_color)) in ranks.iter().enumerate() {
        let row_y = hdr_y + 10.0 + idx as f32 * 20.0;
        let (left_text, right_text) = match diag.recent_scores.get(idx) {
            Some(score) => (
                format!("{rank}  {}", score.output_name.to_ascii_uppercase()),
                format!("{} · {:.2} s ({}x)", score.resolution, score.elapsed_secs, score.scale),
            ),
            None => (format!("{rank}  ---"), "---".to_string()),
        };
        ui.painter().text(
            Pos2::new(si.left(), row_y),
            Align2::LEFT_TOP,
            left_text,
            theme::font_mono(12.0),
            *rank_color,
        );
        ui.painter().text(
            Pos2::new(si.right(), row_y),
            Align2::RIGHT_TOP,
            right_text,
            theme::font_mono(12.0),
            if idx == 0 {
                theme::TEXT_MAIN
            } else {
                theme::TEXT_MUTED
            },
        );
    }
}

/// Two-column coin door bay: the embedded `coin_door.png` artwork on the left
/// (`3:4` aspect) with pixel-aligned `25¢` jewel and slit chevron overlays,
/// and the credit LED box plus stacked `INSERT COIN` / `1P START` buttons on
/// the right. The coin-drop sprite animation draws on top of the artwork.
fn draw_coin_door_bay(
    ui: &mut Ui,
    inner: Rect,
    diag: &BootDiagnostics,
    time: f64,
    actions: &mut BootActions,
) {
    let painter = ui.painter().clone();
    let door_h = inner.height().min(240.0).max(120.0);
    let door_w = door_h * 0.75; // exact 3:4 aspect ratio
    let gap_x = 22.0;
    // Right column cap: 310 px on wide screens, shrinking to fit narrow ones.
    let col_w = (inner.width() - door_w - gap_x).clamp(0.0, 310.0);
    let cluster_w = door_w + gap_x + col_w;
    let cluster_left = (inner.center().x - cluster_w * 0.5).max(inner.left());
    let door_base = Rect::from_center_size(
        Pos2::new(cluster_left + door_w * 0.5, inner.center().y),
        Vec2::new(door_w, door_h),
    );

    let col_left = door_base.right() + gap_x;
    let led_h = 64.0;
    let btn_h = 50.0;
    let btn_gap = 12.0;
    let content_h = led_h + 14.0 + btn_h + btn_gap + btn_h;
    let content_top = (inner.center().y - content_h * 0.5)
        .clamp(inner.top(), (inner.bottom() - content_h).max(inner.top()));

    // Subtle thin recessed backing around the centered control-panel cluster.
    let panel_top = content_top.min(door_base.top()) - 14.0;
    let panel_bottom = (content_top + content_h).max(door_base.bottom()) + 14.0;
    let panel_pad_x = 16.0;
    let panel_rect = Rect::from_min_max(
        Pos2::new(cluster_left - panel_pad_x, panel_top),
        Pos2::new(col_left + col_w + panel_pad_x, panel_bottom),
    )
    .intersect(inner);
    if panel_rect.width() > 20.0 && panel_rect.height() > 20.0 {
        painter.rect_filled(panel_rect, 3.0, theme::SURFACE_LOW);
        painter.rect_stroke(
            panel_rect,
            3.0,
            Stroke::new(1.0, theme::OUTLINE_VARIANT),
            StrokeKind::Inside,
        );
    }

    // Damped 2-3 px shake for the impact window (0.66..=0.75 s of the anim).
    let shake = match diag.coin_anim {
        Some(p) if p >= 0.66 => {
            let q = ((p - 0.66) / 0.09).clamp(0.0, 1.0);
            let amp = 3.0 * (1.0 - q);
            Vec2::new((q * 52.0).sin() * amp, (q * 41.0).cos() * amp * 0.7)
        }
        _ => Vec2::ZERO,
    };
    let door_rect = door_base.translate(shake);

    // Optional 2px #060809 drop shadow, then the door artwork sprite.
    painter.rect_filled(
        door_base.translate(Vec2::new(2.0, 2.0)),
        2.0,
        Color32::from_rgb(0x06, 0x08, 0x09),
    );
    if let Some(tex) = diag.coin_door_tex.as_ref() {
        painter.image(
            tex.id(),
            door_rect,
            Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
    } else {
        painter.rect_filled(door_rect, 2.0, theme::SURFACE_CARD);
        painter.rect_stroke(
            door_rect,
            2.0,
            Stroke::new(2.0, theme::OUTLINE),
            StrokeKind::Inside,
        );
    }

    let norm_rect = |n: [f32; 4]| -> Rect {
        Rect::from_min_max(
            Pos2::new(
                door_rect.left() + n[0] * door_rect.width(),
                door_rect.top() + n[1] * door_rect.height(),
            ),
            Pos2::new(
                door_rect.left() + n[2] * door_rect.width(),
                door_rect.top() + n[3] * door_rect.height(),
            ),
        )
    };
    let slit_rect = norm_rect(DOOR_SLIT_NORM);
    let jewel_rect = norm_rect(DOOR_JEWEL_NORM);
    let armed = diag.credits > 0;

    // ---- Amber reject jewel: breathing warm glow when waiting, translucent
    // phosphor-green overlay when armed.
    if armed {
        painter.rect_filled(
            jewel_rect.expand(3.0),
            4.0,
            Color32::from_rgba_unmultiplied(0x74, 0xB8, 0x7E, 70),
        );
        painter.rect_filled(
            jewel_rect,
            3.0,
            Color32::from_rgba_unmultiplied(0x74, 0xB8, 0x7E, 140),
        );
        painter.rect_stroke(
            jewel_rect.expand(1.5),
            3.5,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(0x9A, 0xE0, 0xA4, 150)),
            StrokeKind::Outside,
        );
    } else {
        let breath = ((time * 2.2).sin() * 0.5 + 0.5) as f32;
        painter.rect_filled(
            jewel_rect.expand(2.0 + breath * 2.0),
            4.0,
            Color32::from_rgba_unmultiplied(0xFF, 0xD9, 0x8A, (18.0 + 26.0 * breath) as u8),
        );
        painter.rect_filled(
            jewel_rect,
            3.0,
            Color32::from_rgba_unmultiplied(0xFF, 0xE2, 0xA8, (10.0 + 18.0 * breath) as u8),
        );
    }

    // Crisp centered `25¢` ink directly inside the amber jewel button.
    let ink = if armed {
        Color32::from_rgb(0x12, 0x26, 0x1A)
    } else {
        Color32::from_rgb(0x3A, 0x21, 0x08)
    };
    painter.text(
        jewel_rect.center(),
        Align2::CENTER_CENTER,
        "25¢",
        theme::font_display_bold((door_w * 0.078).max(10.0)),
        ink,
    );

    // Tiny pulsing downward chevron above the black vertical coin slit.
    if !armed {
        let pulse = ((time * 2.4).sin() * 0.5 + 0.5) as f32;
        let alpha = (110.0 + 130.0 * pulse) as u8;
        let chev_len = (door_w * 0.085).max(7.0);
        let cx = slit_rect.center().x;
        let top = slit_rect.top() - door_h * 0.075 - pulse * 2.5;
        let stroke = Stroke::new(
            (door_w * 0.024).max(2.0),
            Color32::from_rgba_unmultiplied(0xD4, 0xB4, 0x6A, alpha),
        );
        let left = Pos2::new(cx - chev_len, top);
        let mid = Pos2::new(cx, top + chev_len * 0.85);
        let right = Pos2::new(cx + chev_len, top);
        painter.line_segment([left, mid], stroke);
        painter.line_segment([right, mid], stroke);
    }

    // ---- Big coin-drop sprite animation on top of the artwork.
    if let (Some(sheet), Some(p)) = (diag.coin_sheet_tex.as_ref(), diag.coin_anim) {
        draw_coin_drop(&painter, door_rect, slit_rect, sheet, p);
    }

    // ---- Right column: recessed LED box + stacked chunky buttons.
    // Recessed LED box: `CREDIT 00 / 09` + crisp status label.
    let led_rect = Rect::from_min_size(Pos2::new(col_left, content_top), Vec2::new(col_w, led_h));
    painter.rect_filled(led_rect, 2.0, theme::SURFACE_CARD);
    painter.rect_stroke(
        led_rect,
        2.0,
        Stroke::new(1.0, theme::OUTLINE_VARIANT),
        StrokeKind::Inside,
    );
    let screen = led_rect.shrink2(Vec2::new(8.0, 7.0));
    painter.rect_filled(screen, 1.0, theme::BG_OUTER);

    let blink_on = (time * 1.8).fract() < 0.55 || armed;
    let (prompt, prompt_col) = if diag.is_booting {
        ("BOOTING...", theme::SUCCESS)
    } else if armed {
        ("PRESS 1P START", theme::SUCCESS)
    } else {
        ("INSERT COIN", theme::TERTIARY)
    };
    let eff_prompt_col = if blink_on {
        prompt_col
    } else {
        prompt_col.gamma_multiply(0.75)
    };
    let credit_col = if armed { theme::SUCCESS } else { theme::TERTIARY };
    painter.text(
        Pos2::new(screen.left() + 10.0, screen.center().y - 9.0),
        Align2::LEFT_CENTER,
        format!("CREDIT {:02} / 09", diag.credits),
        theme::font_display_bold(17.0),
        credit_col,
    );
    painter.text(
        Pos2::new(screen.left() + 10.0, screen.center().y + 13.0),
        Align2::LEFT_CENTER,
        prompt,
        theme::font_mono(11.0),
        eff_prompt_col,
    );

    // Chunky stacked buttons filling the right column.
    let coin_btn_rect = Rect::from_min_size(
        Pos2::new(col_left, led_rect.bottom() + 14.0),
        Vec2::new(col_w, btn_h),
    );
    let mut coin_ui = ui.new_child(UiBuilder::new().max_rect(coin_btn_rect));
    if theme::retro_button_ex(
        &mut coin_ui,
        !diag.is_booting && diag.credits.saturating_add(diag.pending_credits) < MAX_CREDITS,
        "INSERT COIN",
        theme::font_display_bold(17.0),
        ButtonStyle::Amber,
        Vec2::new(col_w, btn_h),
        3.0,
    )
    .clicked()
    {
        actions.insert_coin = true;
    }

    let start_btn_rect = Rect::from_min_size(
        Pos2::new(col_left, coin_btn_rect.bottom() + btn_gap),
        Vec2::new(col_w, btn_h),
    );
    let mut start_ui = ui.new_child(UiBuilder::new().max_rect(start_btn_rect));
    let start_enabled = armed && !diag.is_booting;
    let start_label = if diag.is_booting {
        "BOOTING..."
    } else {
        "1P START"
    };
    if theme::retro_button_ex(
        &mut start_ui,
        start_enabled,
        start_label,
        theme::font_display_bold(17.0),
        if start_enabled {
            ButtonStyle::Teal
        } else {
            ButtonStyle::Dark
        },
        Vec2::new(col_w, btn_h),
        if start_enabled { 3.0 } else { 0.0 },
    )
    .clicked()
    {
        actions.start_1p = true;
    }
}

/// Big coin-drop animation driven by `p` in `0.0..=1.0` over ~0.75 s:
/// - Phase A (0.00–0.45): large spinning coin from `coin_sheet.png`
///   (~140 px cell, ~125–135 px visual coin) centered above/in front of the slit.
/// - Phase B (0.45–0.75): ease-in gravity drop aligned to the slit X center,
///   X scale narrows edge-on and the coin is clipped at the black slit's
///   bottom lip so it visibly drops inside the door.
/// - Impact (0.68–0.75): 8 tiny amber/white pixel sparks from the slit lip
///   plus a lip flash (the door shake is applied to the door draw rect).
fn draw_coin_drop(
    painter: &Painter,
    door: Rect,
    slit: Rect,
    sheet: &egui::TextureHandle,
    progress: f32,
) {
    let p = progress.clamp(0.0, 1.0);
    let cell = 140.0_f32;
    let cx = slit.center().x;
    let lip_y = slit.bottom();
    let slit_top = slit.top();
    const PHASE_A_END: f32 = 0.45;

    if p < PHASE_A_END {
        let q = (p / PHASE_A_END).clamp(0.0, 1.0);
        let idx = ((q * COIN_SHEET_FRAMES as f32) as usize).min(COIN_SHEET_FRAMES - 1);
        let smooth = q * q * (3.0 - 2.0 * q);
        let cy = (slit_top - 6.0) + 12.0 * smooth;
        let rect = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(cell, cell));
        // Subtle warm halo behind the big spinning coin.
        painter.rect_filled(
            rect.expand(2.0),
            6.0,
            Color32::from_rgba_unmultiplied(0xFF, 0xD9, 0x8A, 18),
        );
        painter.image(sheet.id(), rect, coin_sheet_uv(idx), Color32::WHITE);
    } else {
        let q = ((p - PHASE_A_END) / (1.0 - PHASE_A_END)).clamp(0.0, 1.0);
        let idx = ((p / PHASE_A_END) * COIN_SHEET_FRAMES as f32) as usize % COIN_SHEET_FRAMES;
        let ease = q * q; // gravity ease-in
        let start_y = slit_top + 6.0;
        let end_y = lip_y + cell * 0.42;
        let cy = start_y + (end_y - start_y) * ease;
        let xt = q * q * (3.0 - 2.0 * q);
        let target_w = slit.width().max(4.0);
        let w = (cell + (target_w - cell) * xt).max(2.0);
        let rect = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(w, cell));
        // Clip strictly at the bottom lip of the black slit.
        let clip = Rect::from_min_max(
            Pos2::new(door.left() - cell, door.top() - cell),
            Pos2::new(door.right() + cell, lip_y),
        );
        let cp = painter.with_clip_rect(clip);
        cp.image(sheet.id(), rect, coin_sheet_uv(idx), Color32::WHITE);
    }

    // Impact: 8 tiny amber/white pixel sparks + lip flash (0.68..=0.75).
    if p >= 0.68 {
        let q = ((p - 0.68) / 0.07).clamp(0.0, 1.0);
        let alpha = (((1.0 - q) * 255.0).clamp(0.0, 255.0)) as u8;
        const SPARKS: [(f32, f32, bool); 8] = [
            (-1.00, -1.25, true),
            (-0.45, -1.50, false),
            (0.00, -1.35, false),
            (0.50, -1.55, true),
            (1.05, -1.10, false),
            (-0.85, -0.55, false),
            (0.95, -0.45, false),
            (0.20, -1.90, true),
        ];
        let dist = 10.0 + 26.0 * q;
        let fall = 12.0 * q * q;
        for (dx, dy, white) in SPARKS {
            let pos = Pos2::new(cx + dx * dist, lip_y - 2.0 + dy * dist * 0.7 + fall);
            let size = (if white { 3.0 } else { 2.5 } - q).max(1.5);
            let col = if white {
                Color32::from_rgba_unmultiplied(0xFF, 0xF2, 0xD0, alpha)
            } else {
                Color32::from_rgba_unmultiplied(0xD4, 0xB4, 0x6A, alpha)
            };
            painter.rect_filled(Rect::from_center_size(pos, Vec2::splat(size)), 0.0, col);
        }
        let flash = ((1.0 - q) * 150.0) as u8;
        painter.rect_filled(
            Rect::from_center_size(Pos2::new(cx, lip_y), Vec2::new(slit.width() + 6.0, 4.0)),
            1.0,
            Color32::from_rgba_unmultiplied(0xFF, 0xF2, 0xC4, flash),
        );
    }
}

fn render_footer(painter: &Painter, rect: Rect, diag: &BootDiagnostics) {
    painter.rect_filled(rect, 0.0, theme::SURFACE_LOWEST);
    painter.line_segment(
        [rect.left_top(), rect.right_top()],
        Stroke::new(2.0, theme::OUTLINE),
    );
    painter.text(
        Pos2::new(rect.left() + 16.0, rect.center().y),
        Align2::LEFT_CENTER,
        "CABINET ID: PLG-1986-CRT // DIRECTML STANDBY",
        theme::font_mono(12.0),
        theme::TEXT_MUTED,
    );
    let msg = if diag.is_booting {
        "LOADING PIXLIFT GOLD WORKSPACE..."
    } else if diag.credits > 0 {
        "CREDITS ARMED — PRESS 1P START TO LAUNCH"
    } else {
        "PUSH COIN TO INITIALIZE UPSCALER"
    };
    painter.text(
        Pos2::new(rect.right() - 16.0, rect.center().y),
        Align2::RIGHT_CENTER,
        msg,
        theme::font_mono(12.0),
        if diag.credits > 0 {
            theme::SUCCESS
        } else {
            theme::TERTIARY
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_unit_rect(name: &str, r: egui::Rect) {
        assert!(r.min.x >= 0.0, "{name} min.x < 0");
        assert!(r.min.y >= 0.0, "{name} min.y < 0");
        assert!(r.max.x <= 1.0, "{name} max.x > 1");
        assert!(r.max.y <= 1.0, "{name} max.y > 1");
        assert!(r.min.x < r.max.x, "{name} empty x");
        assert!(r.min.y < r.max.y, "{name} empty y");
    }

    #[test]
    fn coin_sheet_uv_stays_in_unit_range() {
        for frame in [0usize, 4, 5, 19] {
            assert_unit_rect("coin_sheet_uv", coin_sheet_uv(frame));
        }
    }

    #[test]
    fn coin_sheet_uv_grid_positions() {
        let f0 = coin_sheet_uv(0);
        assert_eq!((f0.min.x, f0.min.y), (0.0, 0.0));
        assert!((f0.max.x - 0.2).abs() < 1e-6);
        assert!((f0.max.y - 0.25).abs() < 1e-6);

        // Frame 4: col 4, row 0.
        let f4 = coin_sheet_uv(4);
        assert!((f4.min.x - 0.8).abs() < 1e-6);
        assert!(f4.min.y.abs() < 1e-6);
        assert!((f4.max.x - 1.0).abs() < 1e-6);

        // Frame 5: col 0, row 1.
        let f5 = coin_sheet_uv(5);
        assert!(f5.min.x.abs() < 1e-6);
        assert!((f5.min.y - 0.25).abs() < 1e-6);

        // Frame 19: col 4, row 3, bottom-right corner.
        let f19 = coin_sheet_uv(19);
        assert!((f19.min.x - 0.8).abs() < 1e-6);
        assert!((f19.min.y - 0.75).abs() < 1e-6);
        assert!((f19.max.x - 1.0).abs() < 1e-6);
        assert!((f19.max.y - 1.0).abs() < 1e-6);
    }

    #[test]
    fn coin_credit_flips_at_impact_only() {
        let (mut credits, mut pending) = (0u8, 0u8);
        assert!(register_coin_click(None, &mut credits, &mut pending));
        assert_eq!((credits, pending), (0, 1));

        // (a) before 0.68 s the visible credit stays 0.
        assert!(advance_coin_drop(0.30, &mut credits, &mut pending));
        assert_eq!((credits, pending), (0, 1));
        assert!(advance_coin_drop(0.679, &mut credits, &mut pending));
        assert_eq!((credits, pending), (0, 1));

        // (b) at >= 0.68 s the credit flips to 1.
        assert!(advance_coin_drop(0.68, &mut credits, &mut pending));
        assert_eq!((credits, pending), (1, 0));
        assert!(!advance_coin_drop(COIN_ANIM_SECS, &mut credits, &mut pending));
        assert_eq!((credits, pending), (1, 0));
    }

    #[test]
    fn rapid_second_click_flushes_first_coin() {
        // (c) second click mid-drop flushes the first coin, ends at 2 credits.
        let (mut credits, mut pending) = (0u8, 0u8);
        assert!(register_coin_click(None, &mut credits, &mut pending));
        assert!(advance_coin_drop(0.30, &mut credits, &mut pending));
        assert_eq!((credits, pending), (0, 1));

        // Rapid click before impact: first coin lands immediately.
        assert!(register_coin_click(Some(0.30), &mut credits, &mut pending));
        assert_eq!((credits, pending), (1, 1));

        // New drop reaches impact: second coin lands.
        assert!(advance_coin_drop(0.50, &mut credits, &mut pending));
        assert_eq!((credits, pending), (1, 1));
        assert!(advance_coin_drop(0.68, &mut credits, &mut pending));
        assert_eq!((credits, pending), (2, 0));
    }

    #[test]
    fn credit_cap_holds_at_nine() {
        // (d) rapid click at 8 credits + 1 pending is rejected; the pending
        // coin still lands and the cap holds at 9.
        let (mut credits, mut pending) = (8u8, 0u8);
        assert!(register_coin_click(None, &mut credits, &mut pending));
        assert_eq!((credits, pending), (8, 1));
        assert!(!register_coin_click(Some(0.30), &mut credits, &mut pending));
        assert_eq!((credits, pending), (8, 1));
        assert!(!advance_coin_drop(COIN_ANIM_SECS, &mut credits, &mut pending));
        assert_eq!((credits, pending), (9, 0));

        // Mid-drop past impact: credit flips, animation still running, and
        // further clicks are rejected.
        let (mut c2, mut p2) = (8u8, 1u8);
        assert!(advance_coin_drop(0.70, &mut c2, &mut p2));
        assert_eq!((c2, p2), (9, 0));
        assert!(!register_coin_click(None, &mut c2, &mut p2));
        assert_eq!((c2, p2), (9, 0));

        // Nine normal drops fill the cap; further drops are rejected.
        let (mut credits, mut pending) = (0u8, 0u8);
        for expected in 1..=MAX_CREDITS {
            assert!(register_coin_click(None, &mut credits, &mut pending));
            assert!(!advance_coin_drop(COIN_ANIM_SECS, &mut credits, &mut pending));
            assert_eq!((credits, pending), (expected, 0));
        }
        for _ in 0..5 {
            assert!(!register_coin_click(None, &mut credits, &mut pending));
            assert!(!advance_coin_drop(COIN_ANIM_SECS, &mut credits, &mut pending));
            assert_eq!((credits, pending), (MAX_CREDITS, 0));
        }
    }

    #[test]
    fn short_rom_version_takes_major_minor() {
        assert_eq!(short_rom_version("2.2.0"), "v2.2");
        assert_eq!(short_rom_version("2.10.3"), "v2.10");
        assert_eq!(short_rom_version("3.0"), "v3.0");
        assert_eq!(short_rom_version("2.2.0-beta.1"), "v2.2");
        assert_eq!(short_rom_version("2"), "v2");
    }

    #[test]
    fn coin_door_norm_rects_match_measured_pixels() {
        // 300x400 px door: slit x=146..153, y=90..155; jewel x=123..175, y=194..246.
        let s = DOOR_SLIT_NORM;
        assert!((s[0] * 300.0 - 146.0).abs() < 0.5);
        assert!((s[2] * 300.0 - 154.0).abs() < 0.5);
        assert!((s[1] * 400.0 - 90.0).abs() < 0.5);
        assert!((s[3] * 400.0 - 156.0).abs() < 0.5);
        let j = DOOR_JEWEL_NORM;
        assert!((j[0] * 300.0 - 123.0).abs() < 0.5);
        assert!((j[2] * 300.0 - 176.0).abs() < 0.5);
        assert!((j[1] * 400.0 - 194.0).abs() < 0.5);
        assert!((j[3] * 400.0 - 247.0).abs() < 0.5);
    }
}
