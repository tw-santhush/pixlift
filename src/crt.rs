//! CRT overlay for the Phase 8 arcade theme.
//!
//! Pure `egui::Painter` drawing. Scanlines, flicker and sync-tear are
//! disabled inside the monitor exclude rect (the Screen 2 preview canvas).

use egui::{Align2, Color32, Context, FontId, Pos2, Rect, Stroke, Vec2};

pub fn draw_aberrated_text(
    painter: &egui::Painter,
    pos: Pos2,
    font_id: FontId,
    text: &str,
    base_color: Color32,
) {
    let ghost_red = Color32::from_rgba_unmultiplied(0xC9, 0x6D, 0x6D, 0x55);
    let ghost_cyan = Color32::from_rgba_unmultiplied(0x6B, 0xA8, 0xB8, 0x55);
    painter.text(pos + Vec2::new(-1.0, 0.0), Align2::LEFT_TOP, text, font_id.clone(), ghost_red);
    painter.text(pos + Vec2::new(1.0, 0.0), Align2::LEFT_TOP, text, font_id.clone(), ghost_cyan);
    painter.text(pos, Align2::LEFT_TOP, text, font_id, base_color);
}

fn bands_around(exclude: Option<Rect>, screen: Rect) -> Vec<Rect> {
    let Some(ex) = exclude else {
        return vec![screen];
    };
    let mut out = Vec::new();
    // top band
    if ex.top() > screen.top() {
        out.push(Rect::from_min_max(screen.left_top(), Pos2::new(screen.right(), ex.top())));
    }
    // bottom band
    if ex.bottom() < screen.bottom() {
        out.push(Rect::from_min_max(Pos2::new(screen.left(), ex.bottom()), screen.right_bottom()));
    }
    // left band (middle)
    if ex.left() > screen.left() {
        out.push(Rect::from_min_max(
            Pos2::new(screen.left(), ex.top().max(screen.top())),
            Pos2::new(ex.left(), ex.bottom().min(screen.bottom())),
        ));
    }
    // right band (middle)
    if ex.right() < screen.right() {
        out.push(Rect::from_min_max(
            Pos2::new(ex.right(), ex.top().max(screen.top())),
            Pos2::new(screen.right(), ex.bottom().min(screen.bottom())),
        ));
    }
    out
}

#[allow(deprecated)]
pub fn paint(ctx: &Context, exclude: Option<Rect>, enabled: bool, animate: bool) {
    if !enabled {
        return;
    }
    let screen = ctx.input(|i| i.raw.screen_rect).unwrap_or_else(|| Rect::from_min_size(Pos2::ZERO, Vec2::new(1920.0, 1080.0)));
    let time = if animate {
        ctx.input(|i| i.time)
    } else {
        0.0
    };
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("crt_overlay")));

    // vignette
    painter.rect_filled(screen, 0.0, Color32::from_rgba_unmultiplied(0, 0, 0, 0x33));

    // scanlines (low alpha)
    let line_color = Color32::from_rgba_unmultiplied(0, 0, 0, 0x18);
    for band in bands_around(exclude, screen) {
        let mut y = band.top();
        while y < band.bottom() {
            painter.line_segment(
                [Pos2::new(band.left(), y), Pos2::new(band.right(), y)],
                Stroke::new(1.0, line_color),
            );
            y += 3.0;
        }
    }

    // subtle sync-tear bar (chrome only, skipped over exclude via bands)
    let bar_y = ((time * 60.0) % screen.height() as f64) as f32;
    let bar_rect = Rect::from_min_size(Pos2::new(screen.left(), bar_y), Vec2::new(screen.width(), 2.0));
    // draw only if not intersecting exclude
    let intersects_exclude = exclude.map(|e| bar_rect.intersects(e)).unwrap_or(false);
    if !intersects_exclude {
        painter.rect_filled(bar_rect, 0.0, Color32::from_rgba_unmultiplied(0x6B, 0xA8, 0xB8, 0x22));
    }

    // gentle flicker: no repaint request here; caller decides.
    let _ = time;
}
