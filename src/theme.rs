//! Retro CRT Arcade design system for PixLift Gold (exact Stitch tokens).
//!
//! Keep this module free of heavy dependencies: it only uses `egui`.

use egui::{
    Align2, Color32, Context, CornerRadius, CursorIcon, FontData, FontDefinitions, FontFamily,
    FontId, Frame, Margin, Painter, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind, Style,
    Ui, Vec2, Visuals,
};

// ------------------------------------------------------------ exact palette
// Matched verbatim to Stitch HTML/CSS Tailwind config (`code.html`).

/// Outer desk padding around the curved CRT shell (`background`).
pub const BG_OUTER: Color32 = Color32::from_rgb(0x09, 0x0B, 0x0C);
/// Main CRT screen interior fill (`surface`).
pub const SURFACE: Color32 = Color32::from_rgb(0x12, 0x16, 0x18);
/// Header, footer, inset boxes, grid base, slider track, progress track.
pub const SURFACE_LOWEST: Color32 = Color32::from_rgb(0x0E, 0x12, 0x14);
/// Boot cards, left sidebar background, preview header, transport bar.
pub const SURFACE_LOW: Color32 = Color32::from_rgb(0x15, 0x1A, 0x1D);
/// `01 //` & `02 //` section cards, default inactive buttons.
pub const SURFACE_CARD: Color32 = Color32::from_rgb(0x1A, 0x20, 0x24);
/// Hovered dark buttons.
pub const SURFACE_HIGH: Color32 = Color32::from_rgb(0x22, 0x29, 0x2E);

/// Primary teal-cyan accent.
pub const PRIMARY: Color32 = Color32::from_rgb(0x6B, 0xA8, 0xB8);
/// Hover / glow teal-cyan accent (`gold-glow`).
pub const PRIMARY_GLOW: Color32 = Color32::from_rgb(0x9A, 0xC7, 0xD4);
/// Dark ink on primary fill.
pub const ON_PRIMARY: Color32 = Color32::from_rgb(0x0B, 0x14, 0x17);

/// Secondary dusty rose-magenta accent.
pub const SECONDARY: Color32 = Color32::from_rgb(0xB8, 0x6B, 0x7E);
/// Rose pill / badge container background.
pub const SECONDARY_CONTAINER: Color32 = Color32::from_rgb(0x26, 0x18, 0x1D);
/// Rose container text / active rose button border.
pub const ON_SECONDARY_CONTAINER: Color32 = Color32::from_rgb(0xD4, 0x9A, 0xA8);
/// Dark ink on secondary fill.
pub const ON_SECONDARY: Color32 = Color32::from_rgb(0x1A, 0x0B, 0x10);

/// Tertiary antique amber-gold accent.
pub const TERTIARY: Color32 = Color32::from_rgb(0xD4, 0xB4, 0x6A);
/// Amber button hover fill.
pub const TERTIARY_HOVER: Color32 = Color32::from_rgb(0xDE, 0xC1, 0x7E);
/// Amber button bright border.
pub const TERTIARY_BORDER: Color32 = Color32::from_rgb(0xE3, 0xC9, 0x8A);
/// Dark ink on tertiary fill.
pub const ON_TERTIARY: Color32 = Color32::from_rgb(0x1A, 0x14, 0x05);

/// Header/footer borders, coin bezel outer.
pub const OUTLINE: Color32 = Color32::from_rgb(0x5E, 0x7A, 0x82);
/// Inner dividers, inactive borders, curved glass rim.
pub const OUTLINE_VARIANT: Color32 = Color32::from_rgb(0x2D, 0x38, 0x3C);

/// Primary warm ivory text (brightened slightly for comfortable CRT legibility).
pub const TEXT_MAIN: Color32 = Color32::from_rgb(0xE6, 0xE2, 0xD6);
/// Muted sage-grey secondary text (brightened slightly for contrast).
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0xB2, 0xBA, 0xB6);

/// Semantic status colors.
pub const SUCCESS: Color32 = Color32::from_rgb(0x74, 0xB8, 0x7E);
pub const ERROR: Color32 = Color32::from_rgb(0xC9, 0x6D, 0x6D);

/// Crisp hard drop-shadow color.
pub const HARD_SHADOW: Color32 = Color32::from_rgb(0x06, 0x08, 0x09);
/// Outer CRT monitor bezel stroke.
pub const BEZEL_OUTER: Color32 = Color32::from_rgb(0x1E, 0x23, 0x26);

/// Chromatic aberration ghost hues.
pub const ABERRATION_ROSE: Color32 = Color32::from_rgb(0xE0, 0x58, 0x76);
pub const ABERRATION_CYAN: Color32 = Color32::from_rgb(0x5C, 0xCE, 0xE0);

// ------------------------------------------------------------ font helpers

pub fn font_display(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("display".into()))
}

pub fn font_display_bold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("display_bold".into()))
}

pub fn font_mono(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("mono".into()))
}

pub fn font_body(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("body".into()))
}

/// Apply the exact Stitch Retro CRT Arcade fonts & visuals to an `egui` context.
pub fn apply_theme(ctx: &Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "silkscreen".into(),
        FontData::from_static(include_bytes!("../assets/fonts/Silkscreen-Regular.ttf")).into(),
    );
    fonts.font_data.insert(
        "silkscreen_bold".into(),
        FontData::from_static(include_bytes!("../assets/fonts/Silkscreen-Bold.ttf")).into(),
    );
    fonts.font_data.insert(
        "agdasima".into(),
        FontData::from_static(include_bytes!("../assets/fonts/Agdasima-Regular.ttf")).into(),
    );
    fonts.font_data.insert(
        "agdasima_bold".into(),
        FontData::from_static(include_bytes!("../assets/fonts/Agdasima-Bold.ttf")).into(),
    );
    fonts.font_data.insert(
        "spline".into(),
        FontData::from_static(include_bytes!("../assets/fonts/SplineSansMono-Variable.ttf")).into(),
    );

    // Keep Spline Sans Mono as the primary font for Proportional & Monospace so
    // every control, button, dropdown, log, and readout stays crisp & legible.
    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "spline".into());
    fonts
        .families
        .entry(FontFamily::Monospace)
        .or_default()
        .insert(0, "spline".into());

    // Named families matching Stitch Tailwind typography roles.
    fonts.families.insert(
        FontFamily::Name("display".into()),
        vec!["silkscreen".into(), "spline".into()],
    );
    fonts.families.insert(
        FontFamily::Name("display_bold".into()),
        vec!["silkscreen_bold".into(), "silkscreen".into(), "spline".into()],
    );
    fonts.families.insert(
        FontFamily::Name("mono".into()),
        vec!["spline".into()],
    );
    fonts.families.insert(
        FontFamily::Name("body".into()),
        vec!["agdasima".into(), "spline".into()],
    );

    ctx.set_fonts(fonts);
    ctx.set_theme(egui::ThemePreference::Dark);

    ctx.all_styles_mut(|style: &mut Style| {
        let mut visuals = Visuals::dark();
        visuals.panel_fill = SURFACE;
        visuals.window_fill = SURFACE_LOW;
        visuals.extreme_bg_color = SURFACE_LOWEST;
        visuals.faint_bg_color = SURFACE_CARD;
        visuals.override_text_color = Some(TEXT_MAIN);
        visuals.selection.bg_fill = PRIMARY.gamma_multiply(0.32);
        visuals.selection.stroke = Stroke::new(1.0, PRIMARY);
        visuals.slider_trailing_fill = true;
        visuals.interact_cursor = Some(CursorIcon::PointingHand);

        let widget_corner = CornerRadius::same(2);
        let window_corner = CornerRadius::same(2);

        visuals.widgets.noninteractive.bg_fill = SURFACE_LOW;
        visuals.widgets.noninteractive.weak_bg_fill = SURFACE_LOW;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, OUTLINE_VARIANT);
        visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_MUTED);
        visuals.widgets.noninteractive.corner_radius = widget_corner;

        visuals.widgets.inactive.bg_fill = SURFACE_LOWEST;
        visuals.widgets.inactive.weak_bg_fill = SURFACE_CARD;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.5, OUTLINE_VARIANT);
        visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_MAIN);
        visuals.widgets.inactive.corner_radius = widget_corner;

        visuals.widgets.hovered.bg_fill = SURFACE_HIGH;
        visuals.widgets.hovered.weak_bg_fill = SURFACE_HIGH;
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.5, PRIMARY);
        visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, PRIMARY_GLOW);
        visuals.widgets.hovered.corner_radius = widget_corner;

        visuals.widgets.active.bg_fill = SURFACE_HIGH;
        visuals.widgets.active.weak_bg_fill = SURFACE_HIGH;
        visuals.widgets.active.bg_stroke = Stroke::new(1.5, TERTIARY);
        visuals.widgets.active.fg_stroke = Stroke::new(1.0, TERTIARY);
        visuals.widgets.active.corner_radius = widget_corner;

        visuals.widgets.open.bg_fill = SURFACE_LOWEST;
        visuals.widgets.open.weak_bg_fill = SURFACE_LOWEST;
        visuals.widgets.open.bg_stroke = Stroke::new(1.5, PRIMARY);
        visuals.widgets.open.fg_stroke = Stroke::new(1.0, TEXT_MAIN);
        visuals.widgets.open.corner_radius = widget_corner;

        visuals.window_stroke = Stroke::new(2.0, PRIMARY);
        visuals.window_corner_radius = window_corner;
        visuals.menu_corner_radius = window_corner;
        visuals.popup_shadow = egui::epaint::Shadow {
            offset: [3, 3],
            blur: 0,
            spread: 0,
            color: HARD_SHADOW,
        };
        visuals.window_shadow = egui::epaint::Shadow {
            offset: [4, 4],
            blur: 0,
            spread: 0,
            color: HARD_SHADOW,
        };

        style.visuals = visuals;
        style.spacing.item_spacing = Vec2::new(8.0, 6.0);
        style.spacing.button_padding = Vec2::new(10.0, 5.0);
        style.spacing.combo_width = 200.0;
        style.spacing.interact_size.y = 26.0;

        style
            .text_styles
            .insert(egui::TextStyle::Body, font_mono(13.0));
        style
            .text_styles
            .insert(egui::TextStyle::Button, font_mono(12.5));
        style
            .text_styles
            .insert(egui::TextStyle::Heading, font_display_bold(15.0));
        style
            .text_styles
            .insert(egui::TextStyle::Monospace, font_mono(12.5));
        style
            .text_styles
            .insert(egui::TextStyle::Small, font_mono(12.0));
    });
}

// ------------------------------------------------------------ painter helpers

/// Paint a crisp rectangular card with hard `#060809` offset drop shadow,
/// solid fill, and inside border stroke.
pub fn draw_hard_card(
    painter: &Painter,
    rect: Rect,
    fill: Color32,
    border_color: Color32,
    border_w: f32,
    radius: f32,
    shadow_offset: f32,
) {
    let cr = CornerRadius::same(radius.clamp(0.0, 255.0) as u8);
    if shadow_offset > 0.0 {
        let shadow_rect = rect.translate(Vec2::splat(shadow_offset));
        painter.rect_filled(shadow_rect, cr, HARD_SHADOW);
    }
    painter.rect_filled(rect, cr, fill);
    if border_w > 0.0 {
        painter.rect_stroke(rect, cr, Stroke::new(border_w, border_color), StrokeKind::Inside);
    }
}

/// Draw 4 crisp L-shaped targeting brackets inset `8px` from `rect` corners.
pub fn draw_corner_brackets(
    painter: &Painter,
    rect: Rect,
    len: f32,
    thick: f32,
    color: Color32,
) {
    let inset = 8.0;
    let inner = rect.shrink(inset);
    if inner.width() < 4.0 || inner.height() < 4.0 {
        return;
    }
    let l = len.max(1.0).min(inner.width() * 0.45).min(inner.height() * 0.45);
    let half = thick * 0.5;
    let stroke = Stroke::new(thick, color);
    let corners = [
        (inner.left_top(), (1.0, 1.0)),
        (inner.right_top(), (-1.0, 1.0)),
        (inner.left_bottom(), (1.0, -1.0)),
        (inner.right_bottom(), (-1.0, -1.0)),
    ];
    for (corner, (sx, sy)) in corners {
        let h_start = Pos2::new(corner.x, corner.y + sy * half);
        let h_end = Pos2::new(corner.x + sx * l, corner.y + sy * half);
        let v_start = Pos2::new(corner.x + sx * half, corner.y);
        let v_end = Pos2::new(corner.x + sx * half, corner.y + sy * l);
        painter.line_segment([h_start, h_end], stroke);
        painter.line_segment([v_start, v_end], stroke);
    }
}

/// Fill `rect` with `SURFACE_LOWEST` (`#0E1214`) and draw a `24px × 24px`
/// phosphor grid in `PRIMARY` (`#6BA8B8`) at alpha `16` (~6.5%).
pub fn draw_phosphor_grid(painter: &Painter, rect: Rect) {
    let clipped = painter.with_clip_rect(rect);
    clipped.rect_filled(rect, 0.0, SURFACE_LOWEST);
    let line_color = Color32::from_rgba_unmultiplied(0x6B, 0xA8, 0xB8, 16);
    let stroke = Stroke::new(1.0, line_color);
    let step = 24.0;
    let mut x = rect.left();
    while x <= rect.right() {
        clipped.line_segment(
            [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
            stroke,
        );
        x += step;
    }
    let mut y = rect.top();
    while y <= rect.bottom() {
        clipped.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            stroke,
        );
        y += step;
    }
}

/// Draw a dashed rectangular border around `rect`.
pub fn draw_dashed_rect(
    painter: &Painter,
    rect: Rect,
    color: Color32,
    thick: f32,
    dash: f32,
    gap: f32,
) {
    let stroke = Stroke::new(thick, color);
    let step = (dash + gap).max(2.0);
    // Top & bottom
    let mut x = rect.left();
    while x < rect.right() {
        let x2 = (x + dash).min(rect.right());
        painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x2, rect.top())], stroke);
        painter.line_segment(
            [Pos2::new(x, rect.bottom()), Pos2::new(x2, rect.bottom())],
            stroke,
        );
        x += step;
    }
    // Left & right
    let mut y = rect.top();
    while y < rect.bottom() {
        let y2 = (y + dash).min(rect.bottom());
        painter.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.left(), y2)], stroke);
        painter.line_segment(
            [Pos2::new(rect.right(), y), Pos2::new(rect.right(), y2)],
            stroke,
        );
        y += step;
    }
}

/// Wrap arbitrary child widgets inside a hard-shadowed bordered card whose
/// background paints dynamically to fit the rendered content height.
pub fn show_hard_card<R>(
    ui: &mut Ui,
    fill: Color32,
    border_color: Color32,
    border_w: f32,
    radius: f32,
    shadow_offset: f32,
    margin: Margin,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<R> {
    let shadow_idx = ui.painter().add(Shape::Noop);
    let inner = Frame::new()
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::NONE)
        .inner_margin(margin)
        .show(ui, add_contents);
    let rect = inner.response.rect;
    let cr = CornerRadius::same(radius.clamp(0.0, 255.0) as u8);
    let mut shapes = Vec::with_capacity(3);
    if shadow_offset > 0.0 {
        shapes.push(Shape::rect_filled(
            rect.translate(Vec2::splat(shadow_offset)),
            cr,
            HARD_SHADOW,
        ));
    }
    shapes.push(Shape::rect_filled(rect, cr, fill));
    if border_w > 0.0 {
        shapes.push(Shape::rect_stroke(
            rect,
            cr,
            Stroke::new(border_w, border_color),
            StrokeKind::Inside,
        ));
    }
    ui.painter().set(shadow_idx, Shape::Vec(shapes));
    inner
}

// ------------------------------------------------------------ retro widgets

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ButtonStyle {
    Amber,
    Teal,
    Rose,
    TealOutline,
    RoseOutline,
    Dark,
}

impl ButtonStyle {
    fn colors(self, hovered: bool, enabled: bool) -> (Color32, Color32, Color32) {
        if !enabled {
            return (
                SURFACE_CARD.gamma_multiply(0.75),
                OUTLINE_VARIANT,
                TEXT_MUTED.gamma_multiply(0.60),
            );
        }
        match self {
            Self::Amber => (
                if hovered { TERTIARY_HOVER } else { TERTIARY },
                TERTIARY_BORDER,
                ON_TERTIARY,
            ),
            Self::Teal => (
                if hovered { PRIMARY_GLOW } else { PRIMARY },
                PRIMARY_GLOW,
                ON_PRIMARY,
            ),
            Self::Rose => (
                if hovered { ON_SECONDARY_CONTAINER } else { SECONDARY },
                ON_SECONDARY_CONTAINER,
                ON_SECONDARY,
            ),
            Self::TealOutline => (
                if hovered { SURFACE_HIGH } else { SURFACE_LOWEST },
                if hovered { PRIMARY_GLOW } else { PRIMARY },
                if hovered { PRIMARY_GLOW } else { PRIMARY },
            ),
            Self::RoseOutline => (
                if hovered { SECONDARY_CONTAINER } else { SURFACE_LOWEST },
                if hovered { ON_SECONDARY_CONTAINER } else { SECONDARY },
                if hovered { ON_SECONDARY_CONTAINER } else { SECONDARY },
            ),
            Self::Dark => (
                if hovered { SURFACE_HIGH } else { SURFACE_CARD },
                if hovered { PRIMARY } else { OUTLINE_VARIANT },
                if hovered { PRIMARY_GLOW } else { TEXT_MUTED },
            ),
        }
    }
}

/// Crisp bordered rectangular button (`CornerRadius::same(2)`) with hard
/// `#060809` shadow and NO text aberration. Uses `mono` font at `12.5px`.
pub fn retro_button(ui: &mut Ui, label: &str, style: ButtonStyle, min_size: Vec2) -> Response {
    retro_button_ex(ui, true, label, font_mono(12.5), style, min_size, 2.0)
}

/// Full-featured retro button with custom font, enabled flag, and shadow offset.
pub fn retro_button_ex(
    ui: &mut Ui,
    enabled: bool,
    label: &str,
    font: FontId,
    style: ButtonStyle,
    min_size: Vec2,
    shadow_offset: f32,
) -> Response {
    let galley_probe =
        ui.painter()
            .layout_no_wrap(label.to_string(), font.clone(), TEXT_MAIN);
    let pad = Vec2::new(10.0, 5.0);
    let desired = Vec2::new(
        min_size.x.max(galley_probe.size().x + pad.x * 2.0),
        min_size.y.max(galley_probe.size().y + pad.y * 2.0),
    );
    let (rect, response) = ui.allocate_exact_size(
        desired,
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    if ui.is_rect_visible(rect) {
        let hovered = enabled && response.hovered();
        let pressed = enabled && response.is_pointer_button_down_on();
        let (fill, border, text_color) = style.colors(hovered, enabled);
        let draw_rect = if pressed {
            rect.translate(Vec2::splat(shadow_offset.min(1.0)))
        } else {
            rect
        };
        let eff_shadow = if pressed || !enabled {
            0.0
        } else {
            shadow_offset
        };
        draw_hard_card(
            ui.painter(),
            draw_rect,
            fill,
            border,
            1.5,
            2.0,
            eff_shadow,
        );
        let galley = ui
            .painter()
            .layout_no_wrap(label.to_string(), font, text_color);
        let text_pos = draw_rect.center() - galley.size() * 0.5;
        ui.painter().galley(text_pos, galley, text_color);
    }
    if enabled && response.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    response
}

/// Custom `egui::Painter` chunky retro range slider:
/// `8px` high `#0E1214` track with `2px` `#2D383C` border, subtle `#D4B46A`
/// left fill bar, and a chunky `16×22px` solid `#D4B46A` rectangular thumb
/// with `2px` `#1A1405` border and `CornerRadius::same(2)`.
pub fn retro_slider(
    ui: &mut Ui,
    id_salt: impl std::hash::Hash,
    value: &mut f32,
    min: f32,
    max: f32,
    step: f32,
) -> Response {
    let width = ui.available_width().max(60.0);
    let height = 24.0;
    let (rect, mut response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click_and_drag());
    let _ = id_salt;

    let thumb_w = 16.0;
    let thumb_h = 22.0;
    let track_h = 8.0;
    let half_thumb = thumb_w * 0.5;
    let usable_left = rect.left() + half_thumb;
    let usable_right = (rect.right() - half_thumb).max(usable_left + 1.0);
    let range = (max - min).max(f32::EPSILON);

    if (response.clicked() || response.dragged()) && ui.is_enabled() {
        if let Some(pointer_pos) = response.interact_pointer_pos() {
            let t = ((pointer_pos.x - usable_left) / (usable_right - usable_left)).clamp(0.0, 1.0);
            let raw = min + t * range;
            let snapped = if step > 0.0 {
                (min + ((raw - min) / step).round() * step).clamp(min, max)
            } else {
                raw.clamp(min, max)
            };
            if (snapped - *value).abs() > f32::EPSILON {
                *value = snapped;
                response.mark_changed();
            }
        }
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let t = ((*value - min) / range).clamp(0.0, 1.0);
        let track_rect = Rect::from_center_size(
            Pos2::new(rect.center().x, rect.center().y),
            Vec2::new(rect.width(), track_h),
        );
        let cr = CornerRadius::same(2);
        painter.rect_filled(track_rect, cr, SURFACE_LOWEST);
        painter.rect_stroke(track_rect, cr, Stroke::new(2.0, OUTLINE_VARIANT), StrokeKind::Inside);

        let thumb_cx = usable_left + t * (usable_right - usable_left);
        // Subtle amber left fill bar inside the track.
        let fill_right = thumb_cx.clamp(track_rect.left() + 2.0, track_rect.right() - 2.0);
        if fill_right > track_rect.left() + 2.0 {
            let fill_rect = Rect::from_min_max(
                Pos2::new(track_rect.left() + 2.0, track_rect.top() + 2.0),
                Pos2::new(fill_right, track_rect.bottom() - 2.0),
            );
            painter.rect_filled(fill_rect, 1.0, TERTIARY.gamma_multiply(0.55));
        }

        // Chunky 16×22px solid amber rectangular thumb.
        let thumb_rect = Rect::from_center_size(
            Pos2::new(thumb_cx, rect.center().y),
            Vec2::new(thumb_w, thumb_h),
        );
        let thumb_fill = if response.hovered() || response.dragged() {
            TERTIARY_HOVER
        } else {
            TERTIARY
        };
        painter.rect_filled(thumb_rect, cr, thumb_fill);
        painter.rect_stroke(thumb_rect, cr, Stroke::new(2.0, ON_TERTIARY), StrokeKind::Inside);
    }

    if response.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    response
}

/// Small bordered pill badge (`CornerRadius::same(2)`).
pub fn draw_pill(
    painter: &Painter,
    pos: Pos2,
    anchor: Align2,
    text: &str,
    font: FontId,
    fill: Color32,
    border: Color32,
    text_color: Color32,
    pad: Vec2,
) -> Rect {
    let galley = painter.layout_no_wrap(text.to_string(), font, text_color);
    let text_rect = anchor.anchor_size(pos, galley.size());
    let rect = text_rect.expand2(pad);
    let cr = CornerRadius::same(2);
    painter.rect_filled(rect, cr, fill);
    painter.rect_stroke(rect, cr, Stroke::new(1.0, border), StrokeKind::Inside);
    painter.galley(text_rect.min, galley, text_color);
    rect
}
