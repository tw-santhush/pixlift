//! Authentic 80s CRT curved glass shell & overlay for PixLift Gold.
//!
//! Pure `egui::Painter` drawing:
//! - Outer `CornerRadius::same(22)` curved bezel frame (`#1E2326` 4px outer +
//!   `#2D383C` 2px inner stroke) with clean corner masking over `#090B0C`.
//! - Fine horizontal scanlines (`2px` clear / `2px` `rgba(0,0,0,0.22)`).
//! - Soft edge vignette bands around the curved glass.
//! - Subtle flicker (`alpha 0.87..=1.0`) and periodic `14px` horizontal
//!   sync-tear glitch sweep bar every `5.5s`.
//! - Strict Studio Monitor exclusion rect: when `exclude` is `Some(rect)`,
//!   neither scanlines nor the glitch sweep bar paint over `rect`.

use std::time::Duration;

use egui::{Align2, Color32, Context, CornerRadius, FontId, LayerId, Order, Pos2, Rect, Stroke, StrokeKind, Vec2};

use crate::theme;

/// Draw text with subtle horizontal RGB chromatic aberration on dark CRT glass.
/// Strictly for titles / headlines on dark surfaces — NEVER on filled buttons.
/// Large display titles (>= 15px) get gentle `±1.0px` alpha `85` ghosts;
/// smaller section headers get razor-sharp `±0.6px` alpha `45` ghosts.
pub fn draw_aberrated_text(
    painter: &egui::Painter,
    pos: Pos2,
    align: Align2,
    text: &str,
    font_id: FontId,
    color: Color32,
) {
    let (offset, alpha) = if font_id.size >= 15.0 {
        (1.0_f32, 85_u8)
    } else {
        (0.6_f32, 45_u8)
    };
    let ghost_rose = Color32::from_rgba_unmultiplied(
        theme::ABERRATION_ROSE.r(),
        theme::ABERRATION_ROSE.g(),
        theme::ABERRATION_ROSE.b(),
        alpha,
    );
    let ghost_cyan = Color32::from_rgba_unmultiplied(
        theme::ABERRATION_CYAN.r(),
        theme::ABERRATION_CYAN.g(),
        theme::ABERRATION_CYAN.b(),
        alpha,
    );
    painter.text(
        pos + Vec2::new(-offset, 0.0),
        align,
        text,
        font_id.clone(),
        ghost_rose,
    );
    painter.text(
        pos + Vec2::new(offset, 0.0),
        align,
        text,
        font_id.clone(),
        ghost_cyan,
    );
    painter.text(pos, align, text, font_id, color);
}

/// Partition `shell` into up to 4 non-overlapping strips around `exclude`.
pub fn bands_around(exclude: Option<Rect>, shell: Rect) -> Vec<Rect> {
    let Some(raw_ex) = exclude else {
        return vec![shell];
    };
    let ex = raw_ex.intersect(shell);
    if ex.width() <= 0.0 || ex.height() <= 0.0 {
        return vec![shell];
    }
    let mut out = Vec::with_capacity(4);
    if ex.top() > shell.top() {
        out.push(Rect::from_min_max(
            shell.left_top(),
            Pos2::new(shell.right(), ex.top()),
        ));
    }
    if ex.bottom() < shell.bottom() {
        out.push(Rect::from_min_max(
            Pos2::new(shell.left(), ex.bottom()),
            shell.right_bottom(),
        ));
    }
    if ex.left() > shell.left() {
        out.push(Rect::from_min_max(
            Pos2::new(shell.left(), ex.top()),
            Pos2::new(ex.left(), ex.bottom()),
        ));
    }
    if ex.right() < shell.right() {
        out.push(Rect::from_min_max(
            Pos2::new(ex.right(), ex.top()),
            Pos2::new(shell.right(), ex.bottom()),
        ));
    }
    out
}

/// Gentle flicker multiplier keeping text rock-steady (`0.95..=1.0`).
fn flicker_factor(time: f64) -> f32 {
    let step = ((time / 0.09) as u64) % 4;
    match step {
        0 => 0.97,
        1 => 1.00,
        2 => 0.95,
        _ => 0.98,
    }
}

/// Draw the curved outer CRT bezel ring and optional scanlines / vignette /
/// sync-tear sweep bar inside `shell_rect`.
///
/// Repaint scheduling is handled here: it calls `request_repaint_after` ONLY
/// when `enabled && animate` (caller passes `!busy && focused`).
pub fn paint_shell_overlay(
    ctx: &Context,
    shell_rect: Rect,
    exclude: Option<Rect>,
    enabled: bool,
    animate: bool,
) {
    let painter = ctx.layer_painter(LayerId::new(
        Order::Foreground,
        egui::Id::unique("crt_shell_overlay"),
    ));
    let outer_rect = ctx.content_rect();
    let radius = 22.0_f32;
    let cr = CornerRadius::same(radius as u8);

    if enabled {
        let time = if animate {
            ctx.input(|i| i.time)
        } else {
            0.0
        };
        let flicker = if animate { flicker_factor(time) } else { 0.95 };

        // 1. Edge vignette bands (4 graduated bands on each edge for curved glass depth).
        let bands = bands_around(exclude, shell_rect);
        let vig_depth = 52.0_f32;
        let steps = 5;
        for band in &bands {
            let bp = painter.with_clip_rect(*band);
            for i in 0..steps {
                let frac = 1.0 - (i as f32 / steps as f32);
                let alpha = (frac * frac * 42.0 * flicker).round() as u8;
                let edge_col = Color32::from_rgba_unmultiplied(0, 0, 0, alpha);
                let offset = i as f32 * (vig_depth / steps as f32);
                let thickness = vig_depth / steps as f32 + 1.0;

                // Top edge
                let top = Rect::from_min_max(
                    Pos2::new(shell_rect.left(), shell_rect.top() + offset),
                    Pos2::new(shell_rect.right(), shell_rect.top() + offset + thickness),
                );
                bp.rect_filled(top, 0.0, edge_col);
                // Bottom edge
                let bot = Rect::from_min_max(
                    Pos2::new(shell_rect.left(), shell_rect.bottom() - offset - thickness),
                    Pos2::new(shell_rect.right(), shell_rect.bottom() - offset),
                );
                bp.rect_filled(bot, 0.0, edge_col);
                // Left edge
                let left = Rect::from_min_max(
                    Pos2::new(shell_rect.left() + offset, shell_rect.top()),
                    Pos2::new(shell_rect.left() + offset + thickness, shell_rect.bottom()),
                );
                bp.rect_filled(left, 0.0, edge_col);
                // Right edge
                let right = Rect::from_min_max(
                    Pos2::new(shell_rect.right() - offset - thickness, shell_rect.top()),
                    Pos2::new(shell_rect.right() - offset, shell_rect.bottom()),
                );
                bp.rect_filled(right, 0.0, edge_col);
            }

            // 2. Fine horizontal scanlines: 2px clear / 2px rgba(0, 0, 0, 0.08).
            let scan_alpha = (20.0 * flicker).round().clamp(0.0, 255.0) as u8;
            let scan_color = Color32::from_rgba_unmultiplied(0, 0, 0, scan_alpha);
            let mut y = (band.top() / 4.0).floor() * 4.0;
            while y < band.bottom() {
                let line_rect = Rect::from_min_max(
                    Pos2::new(band.left(), y + 2.0),
                    Pos2::new(band.right(), (y + 4.0).min(band.bottom())),
                );
                if line_rect.height() > 0.0 {
                    bp.rect_filled(line_rect, 0.0, scan_color);
                }
                y += 4.0;
            }
        }

        // 3. Periodic horizontal sync-tear glitch sweep bar (~50% softer opacity).
        if animate {
            let phase = (time % 5.5) / 5.5;
            if (0.85..=0.91).contains(&phase) {
                let t = ((phase - 0.85) / 0.06) as f32;
                let y = shell_rect.top() + shell_rect.height() * (0.14 + t * 0.78);
                let bar_h = 14.0;
                let bar_rect = Rect::from_min_size(
                    Pos2::new(shell_rect.left(), y),
                    Vec2::new(shell_rect.width(), bar_h),
                );
                let fill_col = Color32::from_rgba_unmultiplied(0x5C, 0xCE, 0xE0, 13);
                let rose_mid = Color32::from_rgba_unmultiplied(0xE0, 0x58, 0x76, 15);
                let top_edge = Color32::from_rgba_unmultiplied(0x5C, 0xCE, 0xE0, 58);
                let bot_edge = Color32::from_rgba_unmultiplied(0xE0, 0x58, 0x76, 58);
                for band in &bands {
                    let clip = bar_rect.intersect(*band);
                    if clip.width() <= 0.0 || clip.height() <= 0.0 {
                        continue;
                    }
                    let bp = painter.with_clip_rect(*band);
                    bp.rect_filled(clip, 0.0, fill_col);
                    let mid = Rect::from_min_max(
                        Pos2::new(clip.left(), clip.top() + bar_h * 0.35),
                        Pos2::new(clip.right(), clip.bottom() - bar_h * 0.2),
                    );
                    if mid.height() > 0.0 {
                        bp.rect_filled(mid, 0.0, rose_mid);
                    }
                    bp.line_segment(
                        [Pos2::new(clip.left(), bar_rect.top()), Pos2::new(clip.right(), bar_rect.top())],
                        Stroke::new(1.0, top_edge),
                    );
                    bp.line_segment(
                        [Pos2::new(clip.left(), bar_rect.bottom()), Pos2::new(clip.right(), bar_rect.bottom())],
                        Stroke::new(1.0, bot_edge),
                    );
                }
            }
            ctx.request_repaint_after(Duration::from_millis(60));
        }
    }

    // 4. Outer desk corner mask so sharp panel corners never poke outside the
    //    rounded 22px CRT glass shell.
    paint_outer_shell_mask(&painter, outer_rect, shell_rect, radius);

    // 5. Crisp 4px outer bezel (#1E2326) + 2px inner stroke (#2D383C).
    painter.rect_stroke(
        shell_rect.expand(2.0),
        CornerRadius::same((radius + 2.0) as u8),
        Stroke::new(4.0, theme::BEZEL_OUTER),
        StrokeKind::Outside,
    );
    painter.rect_stroke(
        shell_rect,
        cr,
        Stroke::new(2.0, theme::OUTLINE_VARIANT),
        StrokeKind::Inside,
    );
}

/// Fill the small triangular cutouts between the axis-aligned `shell_rect`
/// corners and the rounded arc of radius `r`, using `BG_OUTER` (`#090B0C`).
fn paint_outer_shell_mask(painter: &egui::Painter, outer: Rect, shell: Rect, r: f32) {
    let steps = 16usize;
    let corners = [
        // (arc_center, corner_vertex, angle_start, angle_end)
        (
            Pos2::new(shell.left() + r, shell.top() + r),
            Pos2::new(outer.left(), outer.top()),
            std::f32::consts::PI,
            std::f32::consts::PI * 1.5,
        ),
        (
            Pos2::new(shell.right() - r, shell.top() + r),
            Pos2::new(outer.right(), outer.top()),
            std::f32::consts::PI * 1.5,
            std::f32::consts::TAU,
        ),
        (
            Pos2::new(shell.right() - r, shell.bottom() - r),
            Pos2::new(outer.right(), outer.bottom()),
            0.0,
            std::f32::consts::FRAC_PI_2,
        ),
        (
            Pos2::new(shell.left() + r, shell.bottom() - r),
            Pos2::new(outer.left(), outer.bottom()),
            std::f32::consts::FRAC_PI_2,
            std::f32::consts::PI,
        ),
    ];

    for (center, corner_pt, a0, a1) in corners {
        let mut pts = Vec::with_capacity(steps + 3);
        pts.push(corner_pt);
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let a = a0 + (a1 - a0) * t;
            pts.push(Pos2::new(center.x + r * a.cos(), center.y + r * a.sin()));
        }
        painter.add(egui::Shape::convex_polygon(
            pts,
            theme::BG_OUTER,
            Stroke::NONE,
        ));
    }

    // Outer padding strips around shell_rect so nothing bleeds into BG_OUTER.
    if shell.top() > outer.top() {
        painter.rect_filled(
            Rect::from_min_max(outer.left_top(), Pos2::new(outer.right(), shell.top())),
            0.0,
            theme::BG_OUTER,
        );
    }
    if shell.bottom() < outer.bottom() {
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(outer.left(), shell.bottom()), outer.right_bottom()),
            0.0,
            theme::BG_OUTER,
        );
    }
    if shell.left() > outer.left() {
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(outer.left(), shell.top()),
                Pos2::new(shell.left(), shell.bottom()),
            ),
            0.0,
            theme::BG_OUTER,
        );
    }
    if shell.right() < outer.right() {
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(shell.right(), shell.top()),
                Pos2::new(outer.right(), shell.bottom()),
            ),
            0.0,
            theme::BG_OUTER,
        );
    }
}
