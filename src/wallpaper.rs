//! Calm live arcade CRT backdrop for selected PixLift surfaces.
//!
//! Drawn strictly on: Screen 1 behind the two cards, the `04 // BATCH QUEUE`
//! background, and the empty `03 // REAL-TIME PREVIEW` dropzone only (never
//! behind an active loaded image/video). Contrast stays very low so all text
//! remains crisp.
//!
//! Deterministic positions, fixed-size array (zero per-frame `Vec`
//! allocations), throttled to ~22 fps (`45 ms`), and completely frozen when
//! inactive (CRT FX off, busy job, video playback, unfocused, minimized).

use std::time::Duration;

use egui::{Color32, Context, Painter, Pos2, Rect, Stroke, Vec2};

use crate::theme;

/// Repaint throttle: ~22 fps.
pub const FRAME_INTERVAL: Duration = Duration::from_millis(45);
const EMBER_COUNT: usize = 26;

#[derive(Clone, Copy)]
struct Ember {
    x: f32,
    phase: f32,
    speed: f32,
    size: f32,
    warm: bool,
}

pub struct CrtBackdrop {
    pub time: f32,
    embers: [Ember; EMBER_COUNT],
}

impl CrtBackdrop {
    pub fn new() -> Self {
        let mut embers = [Ember {
            x: 0.0,
            phase: 0.0,
            speed: 0.0,
            size: 2.0,
            warm: false,
        }; EMBER_COUNT];
        // Deterministic seeded pseudo-random generator (no external crate).
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 32) as f32 / u32::MAX as f32
        };
        for ember in &mut embers {
            let r1 = next();
            let r2 = next();
            let r3 = next();
            let r4 = next();
            let r5 = next();
            *ember = Ember {
                x: r1.clamp(0.0, 1.0),
                phase: r2.clamp(0.0, 1.0),
                speed: 0.025 + r3 * 0.05,
                size: 1.0 + (r4 * 2.0).floor(),
                warm: r5 > 0.55,
            };
        }
        Self { time: 0.0, embers }
    }

    /// Advance animation time ONLY while `active`. Never schedules a repaint
    /// when inactive so the backdrop freezes completely.
    pub fn advance(&mut self, dt_secs: f32, active: bool, ctx: &Context) {
        if active {
            let dt = dt_secs.clamp(0.0, 0.05);
            self.time = (self.time + dt).fract();
            ctx.request_repaint_after(FRAME_INTERVAL);
        }
    }

    /// Paint the backdrop inside `rect`. Always fills the base surface; the
    /// animated layers only draw when `enabled` (tied to `crt_fx_enabled`).
    pub fn paint(&self, painter: &Painter, rect: Rect, enabled: bool) {
        if rect.width() < 4.0 || rect.height() < 4.0 {
            return;
        }
        let clipped = painter.with_clip_rect(rect);
        // Base void.
        clipped.rect_filled(rect, 0.0, theme::SURFACE_LOWEST);
        if !enabled {
            return;
        }

        let t = self.time;

        // 1. Subtle drifting phosphor grid lines.
        let step = 32.0_f32;
        let drift_x = (t * 32.0) % step;
        let drift_y = (t * 14.0) % step;
        let grid_color = Color32::from_rgba_unmultiplied(0x6B, 0xA8, 0xB8, 9);
        let grid_stroke = Stroke::new(1.0, grid_color);
        let mut x = rect.left() - step + drift_x;
        while x <= rect.right() {
            clipped.line_segment(
                [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                grid_stroke,
            );
            x += step;
        }
        let mut y = rect.top() - step + drift_y;
        while y <= rect.bottom() {
            clipped.line_segment(
                [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                grid_stroke,
            );
            y += step;
        }

        // 2. Gentle slow glow sweep (soft translucent band crossing once per loop).
        let sweep_t = (t * 0.22).fract();
        let sweep_x = rect.left() - rect.width() * 0.2 + sweep_t * rect.width() * 1.4;
        let band_w = (rect.width() * 0.16).max(90.0);
        for (scale, alpha) in [(1.0_f32, 5_u8), (0.55_f32, 7_u8), (0.25_f32, 9_u8)] {
            let w = band_w * scale;
            let band = Rect::from_min_max(
                Pos2::new(sweep_x - w * 0.5, rect.top()),
                Pos2::new(sweep_x + w * 0.5, rect.bottom()),
            );
            clipped.rect_filled(
                band,
                0.0,
                Color32::from_rgba_unmultiplied(0x6B, 0xA8, 0xB8, alpha),
            );
        }

        // 3. Sparse faint rising pixel embers (deterministic, fixed array).
        for ember in &self.embers {
            let travel = (t * ember.speed + ember.phase).fract();
            let y = rect.bottom() - travel * (rect.height() + 12.0) + 6.0;
            let sway = (t * std::f32::consts::TAU * 0.5 + ember.phase * 6.283).sin() * 0.012;
            let nx = (ember.x + sway).clamp(0.0, 1.0);
            let px = rect.left() + nx * rect.width();
            let twinkle = ((t * 18.0 + ember.phase * 6.283).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
            let alpha = (10.0 + 20.0 * twinkle) as u8;
            let color = if ember.warm {
                Color32::from_rgba_unmultiplied(0xD4, 0xB4, 0x6A, alpha)
            } else {
                Color32::from_rgba_unmultiplied(0x6B, 0xA8, 0xB8, alpha)
            };
            let size = ember.size.max(1.0);
            let ember_rect = Rect::from_min_size(
                Pos2::new(px - size * 0.5, y - size * 0.5),
                Vec2::splat(size),
            );
            clipped.rect_filled(ember_rect, 0.0, color);
        }
    }
}

impl Default for CrtBackdrop {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_seed() {
        let a = CrtBackdrop::new();
        let b = CrtBackdrop::new();
        for (ea, eb) in a.embers.iter().zip(b.embers.iter()) {
            assert_eq!(ea.x, eb.x);
            assert_eq!(ea.phase, eb.phase);
            assert_eq!(ea.speed, eb.speed);
            assert_eq!(ea.size, eb.size);
            assert_eq!(ea.warm, eb.warm);
        }
    }

    #[test]
    fn ember_bounds_are_normalized() {
        let wp = CrtBackdrop::new();
        for e in &wp.embers {
            assert!((0.0..=1.0).contains(&e.x));
            assert!((0.0..=1.0).contains(&e.phase));
            assert!(e.size >= 1.0 && e.size <= 3.0);
        }
    }

    #[test]
    fn advance_freezes_when_inactive_and_clamps_dt() {
        let ctx = Context::default();
        let mut wp = CrtBackdrop::new();
        wp.advance(1.0, true, &ctx);
        assert!((wp.time - 0.05).abs() < 1e-5);
        let t = wp.time;
        wp.advance(0.04, false, &ctx);
        assert_eq!(wp.time, t);
    }
}
