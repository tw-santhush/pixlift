#![cfg_attr(
    all(not(debug_assertions), not(test), target_os = "windows"),
    windows_subsystem = "windows"
)]

use std::sync::Arc;

use eframe::egui;
use pixlift::ui;

fn main() -> eframe::Result<()> {
    let icon_bytes = include_bytes!("../assets/icon_256.png");
    let icon_image = image::load_from_memory(icon_bytes)
        .expect("embedded icon must decode")
        .into_rgba8();
    let (width, height) = icon_image.dimensions();
    let icon = Arc::new(egui::IconData {
        rgba: icon_image.into_raw(),
        width,
        height,
    });

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_decorations(false)
            .with_resizable(true)
            .with_inner_size([1180.0, 760.0])
            .with_min_inner_size([900.0, 600.0])
            .with_title("PixLift")
            .with_icon(icon),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "PixLift",
        options,
        Box::new(|cc| Ok(Box::new(ui::PixLiftApp::new(cc)))),
    )
}
