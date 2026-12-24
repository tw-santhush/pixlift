use image::{ImageEncoder, ImageFormat, Rgba, RgbaImage};
use std::fs;

fn render(size: u32) -> RgbaImage {
    let mut img = RgbaImage::new(size, size);
    let s = size as f32;
    let cx = s * 0.5;
    let cy = s * 0.5;
    let half = s * 0.5;
    let radius = s * 0.1875;
    let border = (s * 0.0234375).max(1.0);
    let diamond_half_w = s * 0.21875;
    let diamond_half_h = s * 0.28125;

    let black = Rgba([0x0B, 0x0B, 0x0E, 0xFF]);
    let gold_border = Rgba([0xE5, 0xB5, 0x4D, 0xFF]);
    let gold_top = Rgba([0xF7, 0xD3, 0x73, 0xFF]);
    let gold_bottom = Rgba([0xD4, 0x9B, 0x2A, 0xFF]);

    for y in 0..size {
        for x in 0..size {
            let xf = x as f32 + 0.5;
            let yf = y as f32 + 0.5;
            let ax = (xf - cx).abs();
            let ay = (yf - cy).abs();

            let inside_outer = if ax <= half - radius || ay <= half - radius {
                true
            } else {
                let corner_x = ax - (half - radius);
                let corner_y = ay - (half - radius);
                corner_x * corner_x + corner_y * corner_y <= radius * radius
            };
            if !inside_outer {
                img.put_pixel(x, y, Rgba([0, 0, 0, 0]));
                continue;
            }

            let inner_half = half - border;
            let inner_radius = (radius - border).max(0.0);
            let inside_inner = if ax <= inner_half - inner_radius || ay <= inner_half - inner_radius {
                true
            } else {
                let corner_x = ax - (inner_half - inner_radius);
                let corner_y = ay - (inner_half - inner_radius);
                corner_x * corner_x + corner_y * corner_y <= inner_radius * inner_radius
            };

            if !inside_inner {
                img.put_pixel(x, y, gold_border);
                continue;
            }

            let in_diamond = (ax / diamond_half_w) + (ay / diamond_half_h) <= 1.0;
            if in_diamond {
                let t = (yf / s).clamp(0.0, 1.0);
                let r = (gold_top[0] as f32 * (1.0 - t) + gold_bottom[0] as f32 * t) as u8;
                let g = (gold_top[1] as f32 * (1.0 - t) + gold_bottom[1] as f32 * t) as u8;
                let b = (gold_top[2] as f32 * (1.0 - t) + gold_bottom[2] as f32 * t) as u8;
                img.put_pixel(x, y, Rgba([r, g, b, 0xFF]));
            } else {
                img.put_pixel(x, y, black);
            }
        }
    }
    img
}

fn png_bytes(img: &RgbaImage) -> Vec<u8> {
    let mut buf = Vec::new();
    image::codecs::png::PngEncoder::new(&mut buf)
        .write_image(
            img.as_raw(),
            img.width(),
            img.height(),
            image::ExtendedColorType::Rgba8,
        )
        .expect("png encode");
    buf
}

fn main() {
    fs::create_dir_all("assets").expect("create assets dir");
    let base = render(256);
    base.save_with_format("assets/icon_256.png", ImageFormat::Png)
        .expect("save png");

    // Build PNG frames for each resolution.
    let sizes = [16u32, 32, 48, 256];
    let mut frame_pngs: Vec<(u32, Vec<u8>)> = Vec::new();
    for &size in &sizes {
        let img = if size == 256 {
            base.clone()
        } else {
            image::imageops::resize(&base, size, size, image::imageops::FilterType::Lanczos3)
        };
        frame_pngs.push((size, png_bytes(&img)));
    }

    // Write a valid multi-resolution ICO file manually (PNG frames).
    let mut ico = Vec::new();
    // ICONDIR
    ico.extend_from_slice(&0u16.to_le_bytes()); // reserved
    ico.extend_from_slice(&1u16.to_le_bytes()); // type = icon
    ico.extend_from_slice(&(frame_pngs.len() as u16).to_le_bytes()); // count

    let header_size = 6usize;
    let entry_size = 16usize;
    let dir_size = header_size + entry_size * frame_pngs.len();

    // Directory entries.
    let mut data_offset = dir_size;
    for (size, png) in &frame_pngs {
        let w = if *size == 256 { 0u8 } else { *size as u8 };
        let h = if *size == 256 { 0u8 } else { *size as u8 };
        ico.push(w);
        ico.push(h);
        ico.push(0); // color count
        ico.push(0); // reserved
        ico.extend_from_slice(&1u16.to_le_bytes()); // planes
        ico.extend_from_slice(&32u16.to_le_bytes()); // bit count
        ico.extend_from_slice(&(png.len() as u32).to_le_bytes()); // size
        ico.extend_from_slice(&(data_offset as u32).to_le_bytes()); // offset
        data_offset += png.len();
    }

    // Image data.
    for (_, png) in &frame_pngs {
        ico.extend_from_slice(png);
    }

    std::fs::write("assets/pixlift.ico", ico).expect("write ico");
    println!("Generated assets/icon_256.png and assets/pixlift.ico");
}
