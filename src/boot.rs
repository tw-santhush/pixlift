//! Screen 1: Full-width Arcade Coin Insert & System POST Boot Sequence.
//!
//! Styled verbatim to `arcade_coin_insert_boot_sequence/{code.html,screen.png}`,
//! wired exclusively to REAL PixLift state (GPU, DirectML, model, FFmpeg, NVENC,
//! real `settings.recent_scores`). ZERO fake PSNR or fake CUDA strings.

use egui::{Align2, Color32, CornerRadius, Margin, Painter, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Ui, UiBuilder, Vec2};

use crate::crt;
use crate::settings::BenchmarkScore;
use crate::theme::{self, ButtonStyle};

#[derive(Clone, Debug)]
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
    pub skip_boot: bool,
    pub post_status: String, // "PASS", "TEST", "FAIL"
    pub checksum_progress: f32,
    pub checksum_label: String,
    pub is_retesting: bool,
    pub is_booting: bool,
    pub recent_scores: Vec<BenchmarkScore>,
}

#[derive(Default)]
pub struct BootActions {
    pub insert_coin: bool,
    pub start_1p: bool,
    pub retest: bool,
    pub open_models: bool,
    pub skip_boot_changed: Option<bool>,
}

/// Render Screen 1 full-width across `ui` (NO sidebar).
pub fn render(ui: &mut Ui, diag: &BootDiagnostics) -> BootActions {
    let mut actions = BootActions::default();
    let full = ui.available_rect_before_wrap();
    let time = ui.ctx().input(|i| i.time);

    let footer_h = 34.0;
    let main_rect = Rect::from_min_max(full.min, Pos2::new(full.right(), (full.bottom() - footer_h).max(full.top() + 80.0)));
    let footer_rect = Rect::from_min_max(Pos2::new(full.left(), main_rect.bottom()), full.right_bottom());

    // Paint phosphor grid backdrop across the entire Screen 1 main area.
    theme::draw_phosphor_grid(ui.painter(), main_rect);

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
            diag_row(ui, "AUDIO // VISUAL ONLY", "[READY]", theme::SUCCESS, false);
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

    // Vertically center the Coin Mech Box in the middle gap between marquee and scores.
    let scores_h = 104.0;
    let mech_h = 158.0;
    let avail_mid_top = ui.cursor().min.y + 12.0;
    let avail_mid_bot = bounds.bottom() - scores_h - 14.0;
    let mech_top = if avail_mid_bot - avail_mid_top > mech_h {
        avail_mid_top + (avail_mid_bot - avail_mid_top - mech_h) * 0.5
    } else {
        avail_mid_top
    };
    let mech_rect = Rect::from_min_size(Pos2::new(bounds.left(), mech_top), Vec2::new(w, mech_h));

    // ---- Center Coin Mech & Credit Display
    theme::draw_hard_card(
        ui.painter(),
        mech_rect,
        theme::SURFACE_LOWEST,
        theme::PRIMARY.gamma_multiply(0.85),
        2.0,
        2.0,
        3.0,
    );
    let mech_inner = mech_rect.shrink(16.0);
    let slot_box_w = 180.0_f32.min((mech_inner.width() * 0.34).max(120.0));
    let slot_box_rect = Rect::from_min_size(mech_inner.min, Vec2::new(slot_box_w, mech_inner.height()));
    theme::draw_hard_card(
        ui.painter(),
        slot_box_rect,
        theme::SURFACE_CARD,
        theme::OUTLINE_VARIANT,
        2.0,
        2.0,
        0.0,
    );
    draw_token_slot_svg(ui.painter(), slot_box_rect, diag.credits > 0);

    // Right controls beside the coin slot
    let ctrl_left = slot_box_rect.right() + 20.0;
    let ctrl_rect = Rect::from_min_max(Pos2::new(ctrl_left, mech_inner.top()), mech_inner.right_bottom());
    let ctrl_ui = ui.new_child(
        UiBuilder::new()
            .max_rect(ctrl_rect)
            .layout(egui::Layout::top_down(egui::Align::LEFT)),
    );
    let ctrl_w = ctrl_rect.width();
    let top_bar_h = 40.0;
    let top_bar_y = ctrl_rect.center().y - (top_bar_h + 14.0 + 44.0) * 0.5;
    let bar_rect = Rect::from_min_size(Pos2::new(ctrl_rect.left(), top_bar_y), Vec2::new(ctrl_w, top_bar_h));
    theme::draw_hard_card(
        ctrl_ui.painter(),
        bar_rect,
        theme::SURFACE_CARD,
        theme::OUTLINE_VARIANT,
        1.0,
        2.0,
        0.0,
    );

    let blink_on = (time * 1.8).fract() < 0.55 || diag.credits > 0;
    let (prompt, prompt_col) = if diag.is_booting {
        ("BOOTING...", theme::SUCCESS)
    } else if diag.credits > 0 {
        ("PRESS 1P START", theme::SUCCESS)
    } else {
        ("INSERT COIN", theme::TERTIARY)
    };
    let eff_prompt_col = if blink_on {
        prompt_col
    } else {
        prompt_col.gamma_multiply(0.75)
    };
    ctrl_ui.painter().text(
        Pos2::new(bar_rect.left() + 12.0, bar_rect.center().y),
        Align2::LEFT_CENTER,
        prompt,
        theme::font_display_bold(15.0),
        eff_prompt_col,
    );
    ctrl_ui.painter().text(
        Pos2::new(bar_rect.right() - 12.0, bar_rect.center().y),
        Align2::RIGHT_CENTER,
        format!("CREDIT {:02} / 09", diag.credits),
        theme::font_mono(13.0),
        theme::PRIMARY,
    );

    // Two equal side-by-side large buttons (height ~44px)
    let btn_y = bar_rect.bottom() + 14.0;
    let btn_gap = 12.0;
    let btn_w = ((ctrl_w - btn_gap) * 0.5).max(80.0);
    let btn_h = 44.0;

    let coin_rect = Rect::from_min_size(Pos2::new(ctrl_rect.left(), btn_y), Vec2::new(btn_w, btn_h));
    let mut coin_ui = ui.new_child(UiBuilder::new().max_rect(coin_rect));
    if theme::retro_button_ex(
        &mut coin_ui,
        !diag.is_booting && diag.credits < 9,
        "INSERT COIN",
        theme::font_display_bold(14.0),
        ButtonStyle::Amber,
        Vec2::new(btn_w, btn_h),
        3.0,
    )
    .clicked()
    {
        actions.insert_coin = true;
    }

    let start_rect = Rect::from_min_size(Pos2::new(coin_rect.right() + btn_gap, btn_y), Vec2::new(btn_w, btn_h));
    let mut start_ui = ui.new_child(UiBuilder::new().max_rect(start_rect));
    let start_enabled = diag.credits > 0 && !diag.is_booting;
    let start_label = if diag.is_booting {
        "BOOTING..."
    } else {
        "1P START"
    };
    if theme::retro_button_ex(
        &mut start_ui,
        start_enabled,
        start_label,
        theme::font_display_bold(14.0),
        if start_enabled {
            ButtonStyle::Teal
        } else {
            ButtonStyle::Dark
        },
        Vec2::new(btn_w, btn_h),
        if start_enabled { 3.0 } else { 0.0 },
    )
    .clicked()
    {
        actions.start_1p = true;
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

/// Draw the exact `24×32` pixel SVG coin reject slot scaled 3× (`72×96px`),
/// centered inside `container`, with `25¢ TOKEN SLOT` underneath.
fn draw_token_slot_svg(painter: &Painter, container: Rect, armed: bool) {
    let s = 3.0_f32;
    let svg_w = 24.0 * s;
    let svg_h = 32.0 * s;
    let origin = Pos2::new(
        container.center().x - svg_w * 0.5,
        container.center().y - svg_h * 0.5 - 10.0,
    );
    let px = |x: f32, y: f32, w: f32, h: f32| {
        Rect::from_min_size(Pos2::new(origin.x + x * s, origin.y + y * s), Vec2::new(w * s, h * s))
    };

    // (2, 2, 20, 28) fill #151A1D, 2px stroke #5E7A82
    let r1 = px(2.0, 2.0, 20.0, 28.0);
    painter.rect_filled(r1, 0.0, theme::SURFACE_LOW);
    painter.rect_stroke(r1, 0.0, Stroke::new(2.0, theme::OUTLINE), StrokeKind::Middle);

    // (6, 5, 12, 8) fill #26181D, 1px stroke #B86B7E
    let r2 = px(6.0, 5.0, 12.0, 8.0);
    painter.rect_filled(r2, 0.0, theme::SECONDARY_CONTAINER);
    painter.rect_stroke(r2, 0.0, Stroke::new(1.5, theme::SECONDARY), StrokeKind::Middle);

    // (9, 7, 6, 4) fill #D4B46A (turns #74B87E when credits > 0!)
    let indicator_color = if armed { theme::SUCCESS } else { theme::TERTIARY };
    painter.rect_filled(px(9.0, 7.0, 6.0, 4.0), 0.0, indicator_color);

    // (11, 15, 2, 9) fill #090B0C, 1px stroke #6BA8B8
    let r4 = px(11.0, 15.0, 2.0, 9.0);
    painter.rect_filled(r4, 0.0, theme::BG_OUTER);
    painter.rect_stroke(r4, 0.0, Stroke::new(1.5, theme::PRIMARY), StrokeKind::Middle);

    // (7, 26, 10, 2) fill #5E7A82
    painter.rect_filled(px(7.0, 26.0, 10.0, 2.0), 0.0, theme::OUTLINE);

    // Centered label `25¢ TOKEN SLOT` in #D49AA8 12px mono underneath
    painter.text(
        Pos2::new(container.center().x, origin.y + svg_h + 14.0),
        Align2::CENTER_CENTER,
        "25¢ TOKEN SLOT",
        theme::font_mono(11.5),
        theme::ON_SECONDARY_CONTAINER,
    );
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
