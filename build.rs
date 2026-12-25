fn main() {
    // Rebuild the Windows resource + re-embed icons whenever either icon
    // asset changes, so replacing artwork always triggers a fresh compile.
    println!("cargo:rerun-if-changed=assets/pixlift.ico");
    println!("cargo:rerun-if-changed=assets/icon_256.png");
    println!("cargo:rerun-if-changed=assets/coin_sheet.png");
    println!("cargo:rerun-if-changed=assets/coin_door.png");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/pixlift.ico");
        res.set("FileDescription", "PixLift native Windows AI upscaler");
        res.set("ProductName", "PixLift");
        res.set("ProductVersion", env!("CARGO_PKG_VERSION"));
        res.set("FileVersion", env!("CARGO_PKG_VERSION"));
        if let Err(error) = res.compile() {
            panic!("failed to compile Windows resources: {error}");
        }
    }
}
