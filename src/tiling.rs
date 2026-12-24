//! Pure-Rust overlapping tile planner and overlap-cropped stitcher.
//!
//! Every tile carries an overlap margin on each side. After upscaling, the
//! overlap margins are cropped away and only the tile's core region is copied
//! into the destination. Core regions of all tiles are adjacent and never
//! overlap, so the stitch has no seams and no gaps, even when the image is
//! smaller than the tile size or dimensions are not evenly divisible.

/// A tile in input-pixel coordinates, plus how many input pixels to crop from
/// each side of the upscaled tile before stitching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    /// Left edge in input pixels.
    pub x: usize,
    /// Top edge in input pixels.
    pub y: usize,
    /// Tile width in input pixels (includes overlap margins).
    pub width: usize,
    /// Tile height in input pixels (includes overlap margins).
    pub height: usize,
    /// Input pixels dropped from the left side of the upscaled tile.
    pub crop_left: usize,
    /// Input pixels dropped from the top side of the upscaled tile.
    pub crop_top: usize,
    /// Input pixels dropped from the right side of the upscaled tile.
    pub crop_right: usize,
    /// Input pixels dropped from the bottom side of the upscaled tile.
    pub crop_bottom: usize,
}

impl Tile {
    /// Width of the kept core region, in input pixels.
    pub fn keep_width(&self) -> usize {
        self.width - self.crop_left - self.crop_right
    }

    /// Height of the kept core region, in input pixels.
    pub fn keep_height(&self) -> usize {
        self.height - self.crop_top - self.crop_bottom
    }

    /// Left edge of the kept region in the final output image.
    pub fn output_x(&self, scale: usize) -> usize {
        (self.x + self.crop_left) * scale
    }

    /// Top edge of the kept region in the final output image.
    pub fn output_y(&self, scale: usize) -> usize {
        (self.y + self.crop_top) * scale
    }

    /// Width of the kept region in the final output image.
    pub fn output_width(&self, scale: usize) -> usize {
        self.keep_width() * scale
    }

    /// Height of the kept region in the final output image.
    pub fn output_height(&self, scale: usize) -> usize {
        self.keep_height() * scale
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AxisSegment {
    start: usize,
    len: usize,
    crop_start: usize,
    crop_end: usize,
}

/// Plan one axis. Kept intervals are adjacent and cover `0..length` exactly.
fn plan_axis(length: usize, tile_size: usize, overlap: usize) -> Vec<AxisSegment> {
    if length == 0 || tile_size == 0 {
        return Vec::new();
    }
    if length <= tile_size {
        return vec![AxisSegment {
            start: 0,
            len: length,
            crop_start: 0,
            crop_end: 0,
        }];
    }

    let tile = tile_size;
    // Keep the core width at least 1 px and the step at least 1 px.
    let overlap = overlap.min((tile - 1) / 2);

    let mut segments = Vec::new();
    let mut core_start = 0usize;
    loop {
        let start = if core_start == 0 {
            0
        } else {
            core_start.saturating_sub(overlap)
        };
        let crop_start = core_start - start;
        let remaining = length - start;

        if remaining <= tile {
            // Final tile: run to the end of the image, no crop on the far side.
            segments.push(AxisSegment {
                start,
                len: remaining,
                crop_start,
                crop_end: 0,
            });
            break;
        }

        // Full-size tile: overlap on the left (if any) and on the right.
        segments.push(AxisSegment {
            start,
            len: tile,
            crop_start,
            crop_end: overlap,
        });
        core_start = start + tile - overlap;
    }
    segments
}

/// Plan tiles for a `width` x `height` input image, with a maximum tile size
/// of `tile_size` and `overlap` pixels of margin per side.
///
/// Returns an empty list if any of `width`, `height`, or `tile_size` is zero.
/// Overlap is clamped so that every tile keeps at least one pixel and the
/// planner always terminates.
pub fn plan_tiles(width: usize, height: usize, tile_size: usize, overlap: usize) -> Vec<Tile> {
    let xs = plan_axis(width, tile_size, overlap);
    let ys = plan_axis(height, tile_size, overlap);
    let mut tiles = Vec::with_capacity(xs.len() * ys.len());
    for sy in &ys {
        for sx in &xs {
            tiles.push(Tile {
                x: sx.start,
                y: sy.start,
                width: sx.len,
                height: sy.len,
                crop_left: sx.crop_start,
                crop_top: sy.crop_start,
                crop_right: sx.crop_end,
                crop_bottom: sy.crop_end,
            });
        }
    }
    tiles
}

/// Copy the kept core of one upscaled tile into `dst`.
///
/// * `tile_pixels` is the upscaled tile with `tile_width` x `tile_height`
///   pixels and `channels` interleaved channels. Its size must equal
///   `(tile.width * scale)` x `(tile.height * scale)`.
/// * `dst` is the final output buffer with `dst_width` x `dst_height` pixels.
/// * `scale` is the model upscale factor (for example 4).
pub fn stitch_tile(
    dst: &mut [u8],
    dst_width: usize,
    dst_height: usize,
    channels: usize,
    tile: &Tile,
    tile_pixels: &[u8],
    tile_width: usize,
    tile_height: usize,
    scale: usize,
) -> Result<(), String> {
    if scale == 0 {
        return Err("scale must be greater than 0".to_string());
    }
    if channels == 0 {
        return Err("channel count must be greater than 0".to_string());
    }
    if dst.len() != dst_width * dst_height * channels {
        return Err(format!(
            "destination buffer is {} bytes, expected {} for {}x{}x{}",
            dst.len(),
            dst_width * dst_height * channels,
            dst_width,
            dst_height,
            channels
        ));
    }
    if tile.keep_width() == 0 || tile.keep_height() == 0 {
        return Ok(());
    }

    let expected_tile_w = tile.width * scale;
    let expected_tile_h = tile.height * scale;
    if tile_width != expected_tile_w || tile_height != expected_tile_h {
        return Err(format!(
            "tile output is {}x{}, expected {}x{} for a {}x{} input tile at scale {}",
            tile_width, tile_height, expected_tile_w, expected_tile_h, tile.width, tile.height, scale
        ));
    }
    if tile_pixels.len() != tile_width * tile_height * channels {
        return Err(format!(
            "tile buffer is {} bytes, expected {} for {}x{}x{}",
            tile_pixels.len(),
            tile_width * tile_height * channels,
            tile_width,
            tile_height,
            channels
        ));
    }

    let keep_w = tile.output_width(scale);
    let keep_h = tile.output_height(scale);
    let src_x = tile.crop_left * scale;
    let src_y = tile.crop_top * scale;
    let dst_x = tile.output_x(scale);
    let dst_y = tile.output_y(scale);

    if src_x + keep_w > tile_width
        || src_y + keep_h > tile_height
        || dst_x + keep_w > dst_width
        || dst_y + keep_h > dst_height
    {
        return Err(format!(
            "tile core ({}+{} x {}+{}) does not fit in source {}x{} / destination {}x{}",
            src_x, keep_w, src_y, keep_h, tile_width, tile_height, dst_width, dst_height
        ));
    }

    let row_bytes = keep_w * channels;
    for row in 0..keep_h {
        let src_start = ((src_y + row) * tile_width + src_x) * channels;
        let dst_start = ((dst_y + row) * dst_width + dst_x) * channels;
        dst[dst_start..dst_start + row_bytes]
            .copy_from_slice(&tile_pixels[src_start..src_start + row_bytes]);
    }
    Ok(())
}

/// RGB convenience wrapper around [`stitch_tile`] (`channels = 3`).
#[allow(clippy::too_many_arguments)]
pub fn stitch_tile_rgb(
    dst: &mut [u8],
    dst_width: usize,
    dst_height: usize,
    tile: &Tile,
    tile_rgb: &[u8],
    tile_width: usize,
    tile_height: usize,
    scale: usize,
) -> Result<(), String> {
    stitch_tile(
        dst,
        dst_width,
        dst_height,
        3,
        tile,
        tile_rgb,
        tile_width,
        tile_height,
        scale,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Check that every input pixel is covered by exactly one tile core, and
    /// that every tile stays inside the image.
    fn assert_exact_cover(width: usize, height: usize, tile_size: usize, overlap: usize) -> Vec<Tile> {
        let tiles = plan_tiles(width, height, tile_size, overlap);
        let mut cover = vec![0u32; width * height];
        for t in &tiles {
            assert!(t.width > 0 && t.height > 0, "empty tile: {t:?}");
            assert!(t.x + t.width <= width, "tile exceeds width: {t:?}");
            assert!(t.y + t.height <= height, "tile exceeds height: {t:?}");
            assert!(
                t.width <= tile_size && t.height <= tile_size,
                "tile larger than tile_size: {t:?}"
            );
            assert!(
                t.crop_left + t.crop_right < t.width,
                "no core width left: {t:?}"
            );
            assert!(
                t.crop_top + t.crop_bottom < t.height,
                "no core height left: {t:?}"
            );
            for y in (t.y + t.crop_top)..(t.y + t.height - t.crop_bottom) {
                for x in (t.x + t.crop_left)..(t.x + t.width - t.crop_right) {
                    cover[y * width + x] += 1;
                }
            }
        }
        for (i, &c) in cover.iter().enumerate() {
            assert_eq!(
                c, 1,
                "pixel ({}, {}) covered {} times for {}x{} tile {} overlap {}",
                i % width,
                i / width,
                c,
                width,
                height,
                tile_size,
                overlap
            );
        }
        tiles
    }

    #[test]
    fn small_image_smaller_than_tile_is_one_tile() {
        let tiles = assert_exact_cover(20, 10, 256, 16);
        assert_eq!(tiles.len(), 1);
        let t = tiles[0];
        assert_eq!((t.x, t.y, t.width, t.height), (0, 0, 20, 10));
        assert_eq!((t.crop_left, t.crop_top, t.crop_right, t.crop_bottom), (0, 0, 0, 0));
        assert_eq!(t.keep_width(), 20);
        assert_eq!(t.keep_height(), 10);
    }

    #[test]
    fn image_exactly_equal_to_tile_is_one_tile() {
        let tiles = assert_exact_cover(256, 256, 256, 16);
        assert_eq!(tiles.len(), 1);
        assert_eq!((tiles[0].width, tiles[0].height), (256, 256));
        assert_eq!((tiles[0].crop_left, tiles[0].crop_right), (0, 0));
    }

    #[test]
    fn exact_multiple_512_with_256_tile_covers_once() {
        let tiles = assert_exact_cover(512, 512, 256, 16);
        assert_eq!(tiles.len(), 9);
        let first = tiles[0];
        assert_eq!((first.x, first.y, first.width, first.height), (0, 0, 256, 256));
        assert_eq!((first.crop_left, first.crop_top, first.crop_right, first.crop_bottom), (0, 0, 16, 16));
        // The last tile ends exactly at the image edge and keeps no right/bottom overlap.
        let last = tiles[tiles.len() - 1];
        assert_eq!(last.x + last.width, 512);
        assert_eq!(last.y + last.height, 512);
        assert_eq!((last.crop_right, last.crop_bottom), (0, 0));
    }

    #[test]
    fn odd_dimensions_100x37_cover_once() {
        let tiles = assert_exact_cover(100, 37, 32, 4);
        assert_eq!(tiles.len(), 8); // 4 columns x 2 rows
        for t in &tiles {
            assert!(t.width <= 32 && t.height <= 32);
        }
        // First column and row have no overlap crop on the left/top.
        assert!(tiles.iter().any(|t| t.x == 0 && t.crop_left == 0));
        assert!(tiles.iter().any(|t| t.y == 0 && t.crop_top == 0));
        // Some tile reaches the right and bottom image edge exactly.
        assert!(tiles.iter().any(|t| t.x + t.width == 100 && t.crop_right == 0));
        assert!(tiles.iter().any(|t| t.y + t.height == 37 && t.crop_bottom == 0));
    }

    #[test]
    fn odd_dimensions_with_default_tile_and_overlap() {
        assert_exact_cover(100, 37, 256, 16);
        assert_exact_cover(257, 257, 256, 16);
        assert_exact_cover(513, 511, 256, 16);
        assert_exact_cover(1000, 3, 64, 8);
    }

    #[test]
    fn zero_size_inputs_produce_no_tiles() {
        assert!(plan_tiles(0, 10, 256, 16).is_empty());
        assert!(plan_tiles(10, 0, 256, 16).is_empty());
        assert!(plan_tiles(10, 10, 0, 16).is_empty());
    }

    #[test]
    fn excessive_overlap_is_clamped_and_still_covers_once() {
        // overlap >= tile_size would otherwise cause an infinite loop.
        assert_exact_cover(50, 33, 16, 100);
        assert_exact_cover(50, 33, 16, 8);
    }

    #[test]
    fn stitching_places_each_core_pixel_exactly_once() {
        let (w, h, tile_size, overlap, scale) = (37, 23, 16, 4, 4);
        let tiles = plan_tiles(w, h, tile_size, overlap);
        let out_w = w * scale;
        let out_h = h * scale;
        let mut dst = vec![0u8; out_w * out_h * 3];

        // Expected output: each pixel encodes its own global coordinate.
        let expected_pixel = |gx: usize, gy: usize| -> [u8; 3] {
            [(gx % 251) as u8, (gy % 251) as u8, ((gx * 3 + gy * 7) % 251) as u8]
        };

        for tile in &tiles {
            let tw = tile.width * scale;
            let th = tile.height * scale;
            // Fill the overlap margins with a marker that must never land in
            // the destination; fill the core with the correct global values.
            let mut tile_px = vec![0xEEu8; tw * th * 3];
            let src_x = tile.crop_left * scale;
            let src_y = tile.crop_top * scale;
            let dst_x = tile.output_x(scale);
            let dst_y = tile.output_y(scale);
            for ly in 0..tile.keep_height() * scale {
                for lx in 0..tile.keep_width() * scale {
                    let p = expected_pixel(dst_x + lx, dst_y + ly);
                    let idx = ((src_y + ly) * tw + src_x + lx) * 3;
                    tile_px[idx..idx + 3].copy_from_slice(&p);
                }
            }
            stitch_tile_rgb(&mut dst, out_w, out_h, tile, &tile_px, tw, th, scale).unwrap();
        }

        for gy in 0..out_h {
            for gx in 0..out_w {
                let idx = (gy * out_w + gx) * 3;
                assert_eq!(
                    &dst[idx..idx + 3],
                    &expected_pixel(gx, gy),
                    "wrong pixel at output ({gx}, {gy})"
                );
            }
        }
    }

    #[test]
    fn stitching_reports_bad_buffers_without_panicking() {
        let tiles = plan_tiles(16, 16, 16, 4);
        let tile = tiles[0];
        let mut dst = vec![0u8; 4 * 4 * 3]; // too small for 16x16 at scale 4
        let tile_px = vec![0u8; 64 * 64 * 3];
        assert!(stitch_tile_rgb(&mut dst, 4, 4, &tile, &tile_px, 64, 64, 4).is_err());

        let mut dst = vec![0u8; 64 * 64 * 3];
        // Wrong tile output dimensions.
        assert!(stitch_tile_rgb(&mut dst, 64, 64, &tile, &tile_px, 32, 32, 4).is_err());
        // Zero scale.
        assert!(stitch_tile_rgb(&mut dst, 64, 64, &tile, &tile_px, 64, 64, 0).is_err());
        // Correct call succeeds.
        assert!(stitch_tile_rgb(&mut dst, 64, 64, &tile, &tile_px, 64, 64, 4).is_ok());
    }

    #[test]
    fn stitching_handles_scale_2_and_scale_4() {
        for &scale in &[2usize, 4] {
            let (w, h, tile_size, overlap) = (37usize, 23usize, 16usize, 4usize);
            let tiles = plan_tiles(w, h, tile_size, overlap);
            let out_w = w * scale;
            let out_h = h * scale;
            let mut dst = vec![0u8; out_w * out_h * 3];
            let expected_pixel = |gx: usize, gy: usize| -> [u8; 3] {
                [(gx % 251) as u8, (gy % 251) as u8, ((gx * 3 + gy * 7) % 251) as u8]
            };
            for tile in &tiles {
                let tw = tile.width * scale;
                let th = tile.height * scale;
                let mut tile_px = vec![0xEEu8; tw * th * 3];
                let src_x = tile.crop_left * scale;
                let src_y = tile.crop_top * scale;
                let dst_x = tile.output_x(scale);
                let dst_y = tile.output_y(scale);
                for ly in 0..tile.keep_height() * scale {
                    for lx in 0..tile.keep_width() * scale {
                        let p = expected_pixel(dst_x + lx, dst_y + ly);
                        let idx = ((src_y + ly) * tw + src_x + lx) * 3;
                        tile_px[idx..idx + 3].copy_from_slice(&p);
                    }
                }
                stitch_tile_rgb(&mut dst, out_w, out_h, tile, &tile_px, tw, th, scale)
                    .expect("stitch ok");
            }
            for gy in 0..out_h {
                for gx in 0..out_w {
                    let idx = (gy * out_w + gx) * 3;
                    assert_eq!(&dst[idx..idx + 3], &expected_pixel(gx, gy));
                }
            }
        }
    }
}

