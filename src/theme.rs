//! Black & Gold design system for PixLift v2.
//!
//! Keep this module free of heavy dependencies: it only uses `egui`.

use egui::{Color32, Context, CornerRadius, CursorIcon, FontId, Stroke, Style, Visuals};

// Palette (80s arcade CRT, from Stitch exports)
pub const BG_VOID: Color32 = Color32::from_rgb(0x06, 0x08, 0x09);
pub const BG_PANEL: Color32 = Color32::from_rgb(0x0E, 0x12, 0x14);
pub const BG_CARD: Color32 = Color32::from_rgb(0x12, 0x16, 0x18);
pub const BG_CARD_HOVER: Color32 = Color32::from_rgb(0x1A, 0x20, 0x24);
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x2D, 0x38, 0x3C);
pub const BORDER_GOLD: Color32 = Color32::from_rgb(0x6B, 0xA8, 0xB8);
pub const GOLD: Color32 = Color32::from_rgb(0xD4, 0xB4, 0x6A);
pub const GOLD_BRIGHT: Color32 = Color32::from_rgb(0xE3, 0xC9, 0x8A);
pub const GOLD_DEEP: Color32 = Color32::from_rgb(0x9A, 0x6F, 0x2E);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xD6, 0xD2, 0xC4);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x9B, 0xA3, 0xA0);
pub const TEXT_ON_GOLD: Color32 = Color32::from_rgb(0x06, 0x08, 0x09);
pub const OK_GREEN: Color32 = Color32::from_rgb(0x74, 0xB8, 0x7E);
pub const WARN_AMBER: Color32 = Color32::from_rgb(0xD4, 0xB4, 0x6A);
pub const ERR_RED: Color32 = Color32::from_rgb(0xC9, 0x6D, 0x6D);
pub const ACCENT_TEAL: Color32 = Color32::from_rgb(0x54, 0x8C, 0x9B);
pub const ACCENT_ROSE: Color32 = Color32::from_rgb(0xB8, 0x6B, 0x7E);


/// Apply the Black & Gold visuals to an egui context.
pub fn apply_theme(ctx: &Context) {
    // Embedded OFL fonts (no runtime downloads).
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "silkscreen".into(),
        egui::FontData::from_static(include_bytes!("../assets/fonts/Silkscreen-Regular.ttf")).into(),
    );
    fonts.font_data.insert(
        "silkscreen_bold".into(),
        egui::FontData::from_static(include_bytes!("../assets/fonts/Silkscreen-Bold.ttf")).into(),
    );
    fonts.font_data.insert(
        "agdasima".into(),
        egui::FontData::from_static(include_bytes!("../assets/fonts/Agdasima-Regular.ttf")).into(),
    );
    fonts.font_data.insert(
        "agdasima_bold".into(),
        egui::FontData::from_static(include_bytes!("../assets/fonts/Agdasima-Bold.ttf")).into(),
    );
    fonts.font_data.insert(
        "spline".into(),
        egui::FontData::from_static(include_bytes!("../assets/fonts/SplineSansMono-Variable.ttf")).into(),
    );
    fonts
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default()
        .insert(0, "agdasima".into());
    fonts
        .families
        .entry(egui::FontFamily::Monospace)
        .or_default()
        .insert(0, "spline".into());
    fonts.families.insert(
        egui::FontFamily::Name("silkscreen".into()),
        vec!["silkscreen".into(), "silkscreen_bold".into()],
    );
    ctx.set_fonts(fonts);
    ctx.set_theme(egui::ThemePreference::Dark);
    ctx.all_styles_mut(|style: &mut Style| {
        let mut visuals = Visuals::dark();
        visuals.panel_fill = BG_PANEL;
        visuals.window_fill = BG_PANEL;
        visuals.extreme_bg_color = BG_VOID;
        visuals.faint_bg_color = BG_CARD;
        visuals.override_text_color = Some(TEXT_PRIMARY);
        visuals.selection.bg_fill = GOLD.gamma_multiply(0.30);
        visuals.selection.stroke = Stroke::new(1.0, GOLD);
        visuals.slider_trailing_fill = true;
        visuals.interact_cursor = Some(CursorIcon::PointingHand);

        let widget_corner = CornerRadius::same(3);
        let window_corner = CornerRadius::same(4);

        visuals.widgets.noninteractive.bg_fill = BG_PANEL;
        visuals.widgets.noninteractive.weak_bg_fill = BG_PANEL;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
        visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_MUTED);
        visuals.widgets.noninteractive.corner_radius = widget_corner;

        visuals.widgets.inactive.bg_fill = BG_CARD;
        visuals.widgets.inactive.weak_bg_fill = BG_CARD;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
        visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
        visuals.widgets.inactive.corner_radius = widget_corner;

        visuals.widgets.hovered.bg_fill = BG_CARD_HOVER;
        visuals.widgets.hovered.weak_bg_fill = BG_CARD_HOVER;
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, BORDER_GOLD);
        visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
        visuals.widgets.hovered.corner_radius = widget_corner;

        visuals.widgets.active.bg_fill = GOLD.gamma_multiply(0.18);
        visuals.widgets.active.weak_bg_fill = GOLD.gamma_multiply(0.18);
        visuals.widgets.active.bg_stroke = Stroke::new(1.0, GOLD);
        visuals.widgets.active.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
        visuals.widgets.active.corner_radius = widget_corner;

        visuals.widgets.open.bg_fill = BG_CARD;
        visuals.widgets.open.weak_bg_fill = BG_CARD;
        visuals.widgets.open.bg_stroke = Stroke::new(1.0, BORDER_GOLD);
        visuals.widgets.open.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
        visuals.widgets.open.corner_radius = widget_corner;

        visuals.window_stroke = Stroke::new(1.0, BORDER_SUBTLE);
        visuals.window_corner_radius = window_corner;
        visuals.menu_corner_radius = window_corner;

        style.visuals = visuals;
        style.spacing.item_spacing = egui::Vec2::new(8.0, 6.0);
        style.spacing.button_padding = egui::Vec2::new(10.0, 5.0);
        style.spacing.interact_size.y = 26.0;

        // Optional font polish: prefer Bahnschrift/Consolas when present, but
        // never copy font files. Fall back to egui bundled fonts otherwise.
        let bahnschrift = std::path::Path::new("C:/Windows/Fonts/Bahnschrift.ttf");
        let consola = std::path::Path::new("C:/Windows/Fonts/consola.ttf");
        let _ = (bahnschrift, consola);
        style.text_styles.insert(
            egui::TextStyle::Body,
            FontId::proportional(13.0),
        );
        style.text_styles.insert(
            egui::TextStyle::Button,
            FontId::proportional(13.0),
        );
        style.text_styles.insert(
            egui::TextStyle::Heading,
            FontId::proportional(16.0),
        );
        style.text_styles.insert(
            egui::TextStyle::Small,
            FontId::proportional(11.0),
        );
    });
}

/// Draw crisp geometric corner brackets on a rect.
pub fn draw_corner_brackets(painter: &egui::Painter, rect: egui::Rect, len: f32, stroke: Stroke) {
    let l = len.max(1.0);
    let corners = [
        (rect.left_top(), (1.0, 1.0)),
        (rect.right_top(), (-1.0, 1.0)),
        (rect.left_bottom(), (1.0, -1.0)),
        (rect.right_bottom(), (-1.0, -1.0)),
    ];
    for (corner, (sx, sy)) in corners {
        painter.line_segment(
            [corner, corner + egui::Vec2::new(sx * l, 0.0)],
            stroke,
        );
        painter.line_segment(
            [corner, corner + egui::Vec2::new(0.0, sy * l)],
            stroke,
        );
    }
}
