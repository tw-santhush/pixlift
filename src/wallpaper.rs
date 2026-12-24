//! Procedural live wallpaper for the PixLift central viewport.
//!
//! The wallpaper allocates its particle array once and only advances when it is
//! active. It never allocates per frame.

use std::time::Duration;

use egui::{Color32, Context, Pos2, Rect, Ui};

use crate::theme;

#[derive(Clone, Copy)]
pub struct Particle {
    pub x: f32,
    pub y: f32,
    pub speed: f32,
    pub radius: f32,
    pub phase: f32,
    pub opacity: f32,
}

pub struct LiveWallpaper {
    pub time: f32,
    pub particles: Vec<Particle>,
}

impl LiveWallpaper {
    pub fn new() -> Self {
        let mut particles = Vec::with_capacity(48);
        // Deterministic seeded pseudo-random generator (no external crate).
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..48 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r1 = (state >> 32) as f32 / u32::MAX as f32;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r2 = (state >> 32) as f32 / u32::MAX as f32;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r3 = (state >> 32) as f32 / u32::MAX as f32;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r4 = (state >> 32) as f32 / u32::MAX as f32;
            particles.push(Particle {
                x: r1.clamp(0.0, 1.0),
                y: r2.clamp(0.0, 1.0),
                speed: 0.03 + r3 * 0.09,
                radius: 0.8 + r4 * 1.6,
                phase: r2 * 6.283,
                opacity: 0.15 + r4 * 0.35,
            });
        }
        Self { time: 0.0, particles }
    }

    pub fn advance(&mut self, dt_secs: f32, active: bool, ctx: &Context) {
        if active {
            let dt = dt_secs.clamp(0.0, 0.05);
            self.time += dt;
            ctx.request_repaint_after(Duration::from_millis(33));
        }
    }

    pub fn paint(&mut self, ui: &Ui, rect: Rect, dt_secs: f32, active: bool) {
        let painter = ui.painter_at(rect);
        // Base void.
        painter.rect_filled(rect, 0.0, theme::BG_OUTER);

        // Ambient horizon band near the bottom.
        let band_h = rect.height() * 0.22;
        let band_rect = Rect::from_min_max(
            Pos2::new(rect.left(), rect.bottom() - band_h),
            rect.right_bottom(),
        );
        painter.rect_filled(
            band_rect,
            0.0,
            Color32::from_rgba_unmultiplied(0x7A, 0x5F, 0x28, 14),
        );

        // Perspective grid on lower 38%.
        let horizon_y = rect.bottom() - rect.height() * 0.38;
        let _grid_rect = Rect::from_min_max(
            Pos2::new(rect.left(), horizon_y),
            rect.right_bottom(),
        );
        let alpha = 18u8;
        let gold_low = Color32::from_rgba_unmultiplied(0xE5, 0xB5, 0x4D, alpha);
        // Converging vertical lines.
        let center_x = rect.center().x;
        for i in 0..13 {
            let t = (i as f32 - 6.0) / 6.0;
            let bottom_x = center_x + t * rect.width() * 0.62;
            painter.line_segment(
                [Pos2::new(center_x, horizon_y), Pos2::new(bottom_x, rect.bottom())],
                egui::Stroke::new(1.0, gold_low),
            );
        }
        // Scrolling horizontal lines.
        let scroll = (self.time * 0.35).fract();
        for i in 0..9 {
            let frac = (i as f32 + scroll) / 9.0;
            let y = horizon_y + (rect.bottom() - horizon_y) * frac * frac;
            if y <= rect.bottom() {
                painter.line_segment(
                    [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                    egui::Stroke::new(1.0, gold_low),
                );
            }
        }

        // Ember motes rising upward.
        for p in &self.particles {
            let travel = (self.time * p.speed + p.phase).fract();
            let y = 1.0 - travel;
            let sway = (self.time * 0.6 + p.phase).sin() * 0.025;
            let x = (p.x + sway).clamp(0.0, 1.0);
            let pos = Pos2::new(
                rect.left() + x * rect.width(),
                rect.top() + y * rect.height(),
            );
            let twinkle = ((self.time * 2.0 + p.phase).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
            let a = (p.opacity * (0.45 + 0.55 * twinkle) * 255.0) as u8;
            painter.circle_filled(
                pos,
                p.radius,
                Color32::from_rgba_unmultiplied(0xF5, 0xD2, 0x76, a),
            );
        }

        // Soft dark central backdrop for readability.
        let center_rect = Rect::from_center_size(
            rect.center(),
            egui::Vec2::new(rect.width() * 0.72, rect.height() * 0.62),
        );
        painter.rect_filled(
            center_rect,
            8.0,
            Color32::from_rgba_unmultiplied(0x08, 0x08, 0x0B, 110),
        );

        // Vignette: darken edges with translucent bands.
        let vignette = Color32::from_rgba_unmultiplied(0x00, 0x00, 0x00, 70);
        painter.rect_filled(
            Rect::from_min_max(rect.left_top(), Pos2::new(rect.left() + rect.width() * 0.08, rect.bottom())),
            0.0,
            vignette,
        );
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(rect.right() - rect.width() * 0.08, rect.top()), rect.right_bottom()),
            0.0,
            vignette,
        );

        self.advance(dt_secs, active, ui.ctx());
    }
}

impl Default for LiveWallpaper {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_seed() {
        let a = LiveWallpaper::new();
        let b = LiveWallpaper::new();
        assert_eq!(a.particles.len(), b.particles.len());
        for (pa, pb) in a.particles.iter().zip(b.particles.iter()) {
            assert_eq!(pa.x, pb.x);
            assert_eq!(pa.y, pb.y);
            assert_eq!(pa.speed, pb.speed);
            assert_eq!(pa.radius, pb.radius);
            assert_eq!(pa.phase, pb.phase);
            assert_eq!(pa.opacity, pb.opacity);
        }
    }

    #[test]
    fn wrap_bounds() {
        let wp = LiveWallpaper::new();
        for p in &wp.particles {
            assert!((0.0..=1.0).contains(&p.x));
            assert!((0.0..=1.0).contains(&p.y));
        }
    }

    #[test]
    fn dt_clamping() {
        let ctx = Context::default();
        let mut wp = LiveWallpaper::new();
        let before = wp.time;
        wp.advance(1.0, true, &ctx);
        assert!((wp.time - (before + 0.05)).abs() < 1e-6);
        let t = wp.time;
        wp.advance(0.016, false, &ctx);
        assert_eq!(wp.time, t);
    }
}
