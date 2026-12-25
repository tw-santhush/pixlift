use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use sha2::{Digest, Sha256};

/// Speed / size class of a catalog model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelTier {
    /// Small and fast (a few MB). Good on any DirectML GPU.
    Compact,
    /// Bigger, slower, more detail (tens of MB, FP32).
    Quality,
    /// Transformer / DAT style models. Stills and short clips only.
    Heavy,
}

impl ModelTier {
    /// Short uppercase tag shown on a model card, e.g. `[COMPACT]`.
    pub fn tag(self) -> &'static str {
        match self {
            ModelTier::Compact => "[COMPACT]",
            ModelTier::Quality => "[QUALITY]",
            ModelTier::Heavy => "[HEAVY]",
        }
    }

    /// Group heading used by the model manager.
    pub fn group_title(self) -> &'static str {
        match self {
            ModelTier::Compact => "COMPACT (FAST)",
            ModelTier::Quality => "QUALITY (DETAILED)",
            ModelTier::Heavy => "HEAVY (STILLS & SHORT CLIPS)",
        }
    }
}

pub struct ModelEntry {
    pub id: &'static str,
    pub filename: &'static str,
    pub display_name: &'static str,
    pub size_bytes: u64,
    pub purpose: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    /// Speed / size class.
    pub tier: ModelTier,
    /// Below this much dedicated VRAM the model is not advised.
    pub min_vram_mb: u32,
    /// At or above this much dedicated VRAM the model runs comfortably.
    pub recommended_vram_mb: u32,
    /// Suggested tile size: `None` means Whole Frame, `Some(256)` means 256 px tiles.
    pub recommended_tile: Option<u32>,
    /// Exact upstream license label, e.g. `"BSD-3-Clause"`.
    pub license_label: &'static str,
    /// True when the weights may not be used commercially.
    pub is_non_commercial: bool,
    /// `"FP16"` or `"FP32"` weights.
    pub precision_note: &'static str,
    /// Plain-English beginner text reused by the model manager and tooltips.
    pub best_for: &'static str,
    /// Optional honest heads-up shown as a subtle amber caution tag.
    pub caution_note: Option<&'static str>,
}

/// How well a catalog model fits the selected compute device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelRecommendation {
    /// Good fit on this GPU.
    Recommended,
    /// Runs, but slowly or with 256 px tiles.
    HeavyTile,
    /// CPU fallback or too little VRAM.
    LowVram,
}

impl ModelRecommendation {
    /// Badge text shown on the model card.
    pub fn badge(self) -> &'static str {
        match self {
            ModelRecommendation::Recommended => "[★ RECOMMENDED]",
            ModelRecommendation::HeavyTile => "[HEAVY · 256PX TILE]",
            ModelRecommendation::LowVram => "[NOT ADVISED · LOW VRAM]",
        }
    }

    /// Badge color as sRGB bytes: green, amber, rose.
    pub fn color_rgb(self) -> (u8, u8, u8) {
        match self {
            ModelRecommendation::Recommended => (0x74, 0xB8, 0x7E),
            ModelRecommendation::HeavyTile => (0xD4, 0xB4, 0x6A),
            ModelRecommendation::LowVram => (0xC9, 0x6D, 0x6D),
        }
    }
}

/// Pick the GPU-aware badge for `model`.
///
/// `gpu_vram_mb` is the dedicated VRAM of the selected DirectML adapter;
/// `None` together with `is_cpu` means no usable GPU was found.
pub fn recommend_for_gpu(
    model: &ModelEntry,
    gpu_vram_mb: Option<u64>,
    is_cpu: bool,
) -> ModelRecommendation {
    if is_cpu {
        return ModelRecommendation::LowVram;
    }
    let Some(vram) = gpu_vram_mb else {
        return ModelRecommendation::LowVram;
    };
    if vram < u64::from(model.min_vram_mb) {
        return ModelRecommendation::LowVram;
    }
    if model.tier != ModelTier::Heavy && vram >= u64::from(model.recommended_vram_mb) {
        ModelRecommendation::Recommended
    } else {
        ModelRecommendation::HeavyTile
    }
}

/// Catalog entry that matches a model file, if any.
pub fn entry_for_path(path: &std::path::Path) -> Option<&'static ModelEntry> {
    let name = path.file_name().and_then(|n| n.to_str())?;
    MODEL_CATALOG.iter().find(|e| e.filename == name)
}

/// Plain-English description used for hover tooltips in the model dropdown.
pub fn model_description(path: &std::path::Path) -> String {
    if let Some(entry) = entry_for_path(path) {
        let mut text = format!(
            "{} · {} · {:.1} MB\nSuggested tile: {}",
            entry.best_for,
            entry.license_label,
            entry.size_bytes as f64 / 1_000_000.0,
            tile_tip(entry.recommended_tile),
        );
        if entry.is_non_commercial {
            text.push_str("\nNon-commercial use only.");
        }
        return text;
    }
    "Custom ONNX model — inspect results with Preview Frame first".to_string()
}

/// Tooltip text for a model, with the live GPU recommendation badge added.
pub fn model_description_with_gpu(
    path: &std::path::Path,
    gpu_vram_mb: Option<u64>,
    is_cpu: bool,
) -> String {
    let mut text = model_description(path);
    if let Some(entry) = entry_for_path(path) {
        let rec = recommend_for_gpu(entry, gpu_vram_mb, is_cpu);
        text.push_str("\n");
        text.push_str(rec.badge());
    }
    text
}

/// `"Whole Frame"` or `"256 px"` tip text for a catalog entry.
pub fn tile_tip(tile: Option<u32>) -> String {
    match tile {
        None => "Whole Frame".to_string(),
        Some(px) => format!("{px} px"),
    }
}

pub static MODEL_CATALOG: &[ModelEntry] = &[
    ModelEntry {
        id: "general-fp16",
        filename: "realesr-general-x4v3-fp16.onnx",
        display_name: "Fast General",
        size_bytes: 2_444_980,
        purpose: "Best balance for photos and general video (~2.4 MB).",
        url: "https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model_fp16.onnx",
        sha256: "19e86172c2f4345a40ac5b3467bcaa6702623d24f3defdf9feceb7a070f28288",
        tier: ModelTier::Compact,
        min_vram_mb: 2048,
        recommended_vram_mb: 4096,
        recommended_tile: None,
        license_label: "BSD-3-Clause",
        is_non_commercial: false,
        precision_note: "FP16",
        best_for: "Photos, everyday video, natural textures",
        caution_note: Some("Turn on ENHANCE FACES for portraits"),
    },
    ModelEntry {
        id: "general-dn50",
        filename: "realesr-general-x4v3-dn50.onnx",
        display_name: "Fast Clean & Denoise",
        size_bytes: 4_860_000,
        purpose: "Softer 50% denoise for realistic footage (~4.9 MB).",
        url: "https://huggingface.co/Danielmm78/realesrgan-general-x4v3/resolve/main/realesr-general-x4v3-dn50.onnx",
        sha256: "152a44621a7906878d0a580c0347e8bcce78bafeb949af99383fba13e81f253a",
        tier: ModelTier::Compact,
        min_vram_mb: 2048,
        recommended_vram_mb: 4096,
        recommended_tile: None,
        license_label: "BSD-3-Clause",
        is_non_commercial: false,
        precision_note: "FP32",
        best_for: "Live-action footage, faces, denoise",
        caution_note: Some("Turn on ENHANCE FACES for portraits"),
    },
    ModelEntry {
        id: "anime-v3",
        filename: "realesr-animevideov3.onnx",
        display_name: "Anime & 2D",
        size_bytes: 1_253_495,
        purpose: "Fastest preview and animation (~1.2 MB).",
        url: "https://huggingface.co/skillsafe-ai/realesr-animevideov3/resolve/main/model_fp16.onnx",
        sha256: "3e8ba0496441c428408c9b8f1192d956100095f4a978322aa93fcd630ce144c9",
        tier: ModelTier::Compact,
        min_vram_mb: 1024,
        recommended_vram_mb: 2048,
        recommended_tile: None,
        license_label: "BSD-3-Clause",
        is_non_commercial: false,
        precision_note: "FP16",
        best_for: "Anime, 2D cartoons, illustrations",
        caution_note: Some("Not for photos or live video"),
    },
    ModelEntry {
        id: "x4plus",
        filename: "realesrgan-x4plus.onnx",
        display_name: "Natural Photo & Video",
        size_bytes: 68_811_310,
        purpose: "The classic Real-ESRGAN model. More detail than the compact models (~68.8 MB).",
        url: "https://huggingface.co/liangmu261004/real-esrgan-onnx/resolve/main/RealESRGAN_x4plus.onnx",
        sha256: "3767c17388381cfca3d7196a4a517737fefc22b57c9fd98d3bae78e98e2bebc9",
        tier: ModelTier::Quality,
        min_vram_mb: 4096,
        recommended_vram_mb: 6144,
        recommended_tile: None,
        license_label: "BSD-3-Clause",
        is_non_commercial: false,
        precision_note: "FP32",
        best_for: "Old photos, scans, soft video",
        caution_note: Some("Turn on ENHANCE FACES for portraits"),
    },
    ModelEntry {
        id: "ultrasharp-lite",
        filename: "ultrasharpv2-lite-fp32.onnx",
        display_name: "Fast 3D & Games",
        size_bytes: 29_911_078,
        purpose: "Shows texture the compact models smooth away (~29.9 MB).",
        url: "https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2_Lite_fp32_op17.onnx",
        sha256: "ba692ad6c7b59bdebbaa9951c9ef5295a6d69e7444f1c46824c3cafdaab067a8",
        tier: ModelTier::Quality,
        min_vram_mb: 4096,
        recommended_vram_mb: 6144,
        recommended_tile: None,
        license_label: "CC BY-NC-SA 4.0",
        is_non_commercial: true,
        precision_note: "FP32",
        best_for: "Photos, textures, anime (personal)",
        caution_note: Some("Harsh on soft faces; best for 3D/games"),
    },
    ModelEntry {
        id: "ultrasharp-dat2",
        filename: "ultrasharpv2-dat2-fp32.onnx",
        display_name: "Sharp 3D & Games",
        size_bytes: 51_800_517,
        purpose: "Heaviest detail model. Stills and short clips only (~51.8 MB).",
        url: "https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2_fp32_op17.onnx",
        sha256: "6c0201e3403745f39a9aa5273c50ed084cf6c4af5a71a4654c30252cf19bf0a5",
        tier: ModelTier::Heavy,
        min_vram_mb: 6144,
        recommended_vram_mb: 12288,
        recommended_tile: Some(256),
        license_label: "CC BY-NC-SA 4.0",
        is_non_commercial: true,
        precision_note: "FP32",
        best_for: "Stills, cleanup, dehalo, denoise",
        caution_note: Some("Harsh on soft faces; best for 3D/games"),
    },
];

/// Optional face-restoration add-on model (never a 4x SR model, so it never
/// appears in the `MODEL` dropdown).
pub struct FaceModelEntry {
    pub id: &'static str,
    pub filename: &'static str,
    pub display_name: &'static str,
    pub size_bytes: u64,
    pub purpose: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    /// Upstream license label, e.g. `"MIT"` or `"Apache-2.0"`.
    pub license_label: &'static str,
    /// Short plain-English "best for" phrase for the card.
    pub best_for: &'static str,
    /// Amber note shown on the card (for example the FFHQ dataset caveat).
    pub dataset_note: Option<&'static str>,
}

/// Subfolder of the models directory used for the optional face pack.
pub const FACE_MODELS_SUBDIR: &str = "faces";

/// Verified face-pack catalog: YuNet detector + GFPGAN v1.4 restorer.
pub static FACE_MODEL_CATALOG: &[FaceModelEntry] = &[
    FaceModelEntry {
        id: "face-yunet",
        filename: "face_detection_yunet_2026may.onnx",
        display_name: "Face Finder (YuNet)",
        size_bytes: 229_738,
        purpose: "Finds faces and 5 landmarks on the source frame (~0.23 MB).",
        url: "https://huggingface.co/pollen-robotics/face_detection_yunet_2026may/resolve/main/face_detection_yunet_2026may.onnx",
        sha256: "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
        license_label: "MIT",
        best_for: "Face detection, landmarks",
        dataset_note: None,
    },
    FaceModelEntry {
        id: "face-gfpgan",
        filename: "gfpgan-v1.4.onnx",
        display_name: "Face Enhancer (GFPGAN)",
        size_bytes: 170_362_246,
        purpose: "Restores eyes, skin and detail on aligned 512×512 face crops (~170 MB).",
        url: "https://huggingface.co/momoapps/optimix-models/resolve/main/gfpgan-v1.4.onnx",
        sha256: "6b12e9428c2a0983b2726604f09c4eec9e2e250370c79946a31b139f9befc1ea",
        license_label: "Apache-2.0",
        best_for: "Face restoration, eyes, skin",
        dataset_note: Some(
            "Trained on FFHQ (CC BY-NC-SA 4.0 dataset compilation). Whether those terms carry over to the weights is unsettled — review before commercial use.",
        ),
    },
];

#[derive(Debug)]
pub enum DownloadOutcome {
    Completed(PathBuf),
    Cancelled,
}

#[derive(Debug)]
pub enum DownloadError {
    Cancelled,
    Other(String),
}

#[derive(Debug)]
pub struct DownloadFileResult {
    pub downloaded: u64,
    pub total: Option<u64>,
    pub sha256: String,
}

/// Directory where the optional face pack is downloaded (`models/faces/`).
pub fn face_models_dir() -> PathBuf {
    models_dir().join(FACE_MODELS_SUBDIR)
}

/// Locate an installed face model in the candidate `models/` dirs, checking
/// `models/faces/` first and a flat file second.
pub fn face_model_installed_path(entry: &FaceModelEntry) -> Option<PathBuf> {
    for dir in candidate_models_dirs() {
        let nested = dir.join(FACE_MODELS_SUBDIR).join(entry.filename);
        if nested.is_file() {
            return Some(nested);
        }
        let flat = dir.join(entry.filename);
        if flat.is_file() {
            return Some(flat);
        }
    }
    None
}

/// True when `entry` exists on disk.
pub fn is_face_model_installed(entry: &FaceModelEntry) -> bool {
    face_model_installed_path(entry).is_some()
}

/// True when both face-pack models exist under `models_dir/faces/` (or flat
/// in `models_dir`).
pub fn face_pack_installed(models_dir: &std::path::Path) -> bool {
    FACE_MODEL_CATALOG.iter().all(|entry| {
        models_dir.join(FACE_MODELS_SUBDIR).join(entry.filename).is_file()
            || models_dir.join(entry.filename).is_file()
    })
}

/// Paths `(detector, restorer)` of the installed face pack, if both exist.
pub fn installed_face_pack_paths() -> Option<(PathBuf, PathBuf)> {
    let detector = FACE_MODEL_CATALOG.first()?;
    let detector_path = face_model_installed_path(detector)?;
    let folder = detector_path.parent()?;
    for entry in FACE_MODEL_CATALOG.iter().skip(1) {
        let sibling = folder.join(entry.filename);
        if sibling.is_file() {
            return Some((detector_path.clone(), sibling));
        }
        if let Some(path) = face_model_installed_path(entry) {
            return Some((detector_path.clone(), path));
        }
    }
    None
}

/// Download one face-pack model into `models/faces/` with SHA-256 verification.
pub fn download_face_model(
    entry: &FaceModelEntry,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(u64, Option<u64>),
) -> Result<DownloadOutcome, DownloadError> {
    let dir = face_models_dir();
    fs::create_dir_all(&dir)
        .map_err(|e| DownloadError::Other(format!("create faces dir failed: {e}")))?;
    let dest = dir.join(entry.filename);
    let part = dir.join(format!("{}.part", entry.filename));
    let _ = fs::remove_file(&part);

    let result = download_file(entry.url, &part, cancel, &mut on_progress)?;
    if cancel.load(Ordering::Relaxed) {
        let _ = fs::remove_file(&part);
        return Err(DownloadError::Cancelled);
    }
    if !sha256_matches(&result.sha256, entry.sha256) {
        let _ = fs::remove_file(&part);
        return Err(DownloadError::Other(format!(
            "SHA-256 mismatch: expected {}, got {}",
            entry.sha256, result.sha256
        )));
    }
    fs::rename(&part, &dest)
        .map_err(|e| DownloadError::Other(format!("finalize failed: {e}")))?;
    Ok(DownloadOutcome::Completed(dest))
}

pub fn models_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("models");
            if fs::create_dir_all(&candidate).is_ok() {
                let probe = candidate.join(".pixlift_write_test");
                if fs::write(&probe, b"").is_ok() {
                    let _ = fs::remove_file(&probe);
                    return candidate;
                }
            }
        }
    }
    if let Some(base) = local_app_data() {
        let candidate = base.join("PixLift").join("models");
        let _ = fs::create_dir_all(&candidate);
        return candidate;
    }
    PathBuf::from("models")
}

pub fn candidate_models_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join("models");
            if !dirs.contains(&beside) {
                dirs.push(beside);
            }
        }
    }
    let cwd_models = PathBuf::from("models");
    if !dirs.contains(&cwd_models) {
        dirs.push(cwd_models);
    }
    if let Some(base) = local_app_data() {
        let local = base.join("PixLift").join("models");
        if !dirs.contains(&local) {
            dirs.push(local);
        }
    }
    dirs
}

pub fn local_app_data() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
}

pub fn is_model_installed(entry: &ModelEntry) -> bool {
    model_installed_path(entry).is_some()
}

pub fn model_installed_path(entry: &ModelEntry) -> Option<PathBuf> {
    for dir in candidate_models_dirs() {
        let path = dir.join(entry.filename);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

pub fn sha256_matches(actual: &str, expected: &str) -> bool {
    actual.eq_ignore_ascii_case(expected)
}

pub fn sha256_file(path: &std::path::Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let finalized = hasher.finalize();
    Ok(finalized.iter().map(|b| format!("{:02x}", b)).collect::<String>())
}

pub fn is_binary_content_type(content_type: &str) -> bool {
    let ct = content_type.to_ascii_lowercase();
    !(ct.contains("text/html")
        || ct.contains("text/plain")
        || ct.contains("application/json")
        || ct.contains("text/xml")
        || ct.contains("text/markdown"))
}

pub fn looks_like_text_payload(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    if bytes[0] == b'<' || bytes[0] == b'{' {
        return true;
    }
    if bytes.len() >= 7 && &bytes[..7] == b"version" {
        return true;
    }
    false
}

pub fn parse_sha256_text(text: &str) -> Option<String> {
    for token in text.split_whitespace() {
        let candidate = token.trim();
        if candidate.len() == 64 && candidate.chars().all(|c| c.is_ascii_hexdigit()) {
            return Some(candidate.to_ascii_lowercase());
        }
    }
    None
}

pub fn zip_entry_matches(entry_name: &str, target: &str) -> bool {
    let path = Path::new(entry_name);
    if path.is_absolute() {
        return false;
    }
    for comp in path.components() {
        match comp {
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
            _ => {}
        }
    }
    path.file_name().and_then(|s| s.to_str()) == Some(target)
}

pub(crate) fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::NativeTls)
                .build(),
        )
        .build()
        .into()
}

pub fn download_file(
    url: &str,
    part_path: &Path,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(u64, Option<u64>),
) -> Result<DownloadFileResult, DownloadError> {
    let resp = agent()
        .get(url)
        .call()
        .map_err(|e| DownloadError::Other(format!("HTTP request failed: {e}")))?;

    let status = resp.status();
    if !status.is_success() {
        return Err(DownloadError::Other(format!("HTTP error: {status}")));
    }

    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    if !is_binary_content_type(&content_type) {
        return Err(DownloadError::Other(format!(
            "Server returned a text/HTML page instead of a binary file (Content-Type: {})",
            content_type
        )));
    }

    let total = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());

    let mut reader = resp.into_body().into_reader();
    let mut file = File::create(part_path)
        .map_err(|e| DownloadError::Other(format!("create part file failed: {e}")))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    let mut downloaded: u64 = 0;
    let mut first_chunk = true;

    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = fs::remove_file(part_path);
            return Err(DownloadError::Cancelled);
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| {
                let _ = fs::remove_file(part_path);
                DownloadError::Other(format!("read failed: {e}"))
            })?;
        if n == 0 {
            break;
        }
        if first_chunk {
            first_chunk = false;
            if looks_like_text_payload(&buf[..n]) {
                let _ = fs::remove_file(part_path);
                return Err(DownloadError::Other(
                    "Downloaded file looks like text/HTML/JSON or a Git LFS pointer, not a binary model".to_string(),
                ));
            }
        }
        file.write_all(&buf[..n]).map_err(|e| {
            let _ = fs::remove_file(part_path);
            DownloadError::Other(format!("write failed: {e}"))
        })?;
        hasher.update(&buf[..n]);
        downloaded += n as u64;
        on_progress(downloaded, total);
    }

    file.flush()
        .map_err(|e| DownloadError::Other(format!("flush failed: {e}")))?;
    drop(file);

    if cancel.load(Ordering::Relaxed) {
        let _ = fs::remove_file(part_path);
        return Err(DownloadError::Cancelled);
    }

    let finalized = hasher.finalize();
    let hash = finalized.iter().map(|b| format!("{:02x}", b)).collect::<String>();
    Ok(DownloadFileResult {
        downloaded,
        total,
        sha256: hash,
    })
}

pub fn download_model(
    entry: &ModelEntry,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(u64, Option<u64>),
) -> Result<DownloadOutcome, DownloadError> {
    let dir = models_dir();
    fs::create_dir_all(&dir)
        .map_err(|e| DownloadError::Other(format!("create models dir failed: {e}")))?;
    let dest = dir.join(entry.filename);
    let part = dir.join(format!("{}.part", entry.filename));
    let _ = fs::remove_file(&part);

    let result = download_file(entry.url, &part, cancel, &mut on_progress)?;
    if cancel.load(Ordering::Relaxed) {
        let _ = fs::remove_file(&part);
        return Err(DownloadError::Cancelled);
    }
    if !sha256_matches(&result.sha256, entry.sha256) {
        let _ = fs::remove_file(&part);
        return Err(DownloadError::Other(format!(
            "SHA-256 mismatch: expected {}, got {}",
            entry.sha256, result.sha256
        )));
    }
    fs::rename(&part, &dest)
        .map_err(|e| DownloadError::Other(format!("finalize failed: {e}")))?;
    Ok(DownloadOutcome::Completed(dest))
}

fn download_text(url: &str) -> Result<String, DownloadError> {
    let resp = agent()
        .get(url)
        .call()
        .map_err(|e| DownloadError::Other(format!("HTTP request failed: {e}")))?;
    if !resp.status().is_success() {
        return Err(DownloadError::Other(format!("HTTP error: {}", resp.status())));
    }
    let mut s = String::new();
    resp.into_body()
        .into_reader()
        .read_to_string(&mut s)
        .map_err(|e| DownloadError::Other(format!("read failed: {e}")))?;
    Ok(s)
}

fn ffmpeg_install_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let probe = dir.join(".pixlift_write_test");
            if fs::write(&probe, b"").is_ok() {
                let _ = fs::remove_file(&probe);
                return dir.to_path_buf();
            }
        }
    }
    if let Some(base) = local_app_data() {
        return base.join("PixLift").join("bin");
    }
    PathBuf::from(".")
}

pub fn install_ffmpeg(
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(u64, Option<u64>),
) -> Result<PathBuf, DownloadError> {
    let hash_text = download_text("https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip.sha256")?;
    let expected = parse_sha256_text(&hash_text)
        .ok_or_else(|| DownloadError::Other("could not parse FFmpeg sha256".to_string()))?;

    let url = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip";
    let part = std::env::temp_dir().join("pixlift_ffmpeg.zip.part");
    let _ = fs::remove_file(&part);

    let result = download_file(url, &part, cancel, &mut on_progress)?;
    if cancel.load(Ordering::Relaxed) {
        let _ = fs::remove_file(&part);
        return Err(DownloadError::Cancelled);
    }
    if !sha256_matches(&result.sha256, &expected) {
        let _ = fs::remove_file(&part);
        return Err(DownloadError::Other(format!(
            "SHA-256 mismatch: expected {}, got {}",
            expected, result.sha256
        )));
    }

    let target_dir = ffmpeg_install_dir();
    fs::create_dir_all(&target_dir)
        .map_err(|e| DownloadError::Other(format!("create target dir failed: {e}")))?;

    let file = File::open(&part)
        .map_err(|e| DownloadError::Other(format!("open zip failed: {e}")))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| DownloadError::Other(format!("open zip archive failed: {e}")))?;

    let mut found_ffmpeg = false;
    let mut found_ffprobe = false;

    for i in 0..archive.len() {
        if cancel.load(Ordering::Relaxed) {
            let _ = fs::remove_file(&part);
            return Err(DownloadError::Cancelled);
        }
        let mut entry = archive
            .by_index(i)
            .map_err(|e| DownloadError::Other(format!("read zip entry failed: {e}")))?;
        let name = entry.name().map(|c| c.into_owned()).unwrap_or_default();
        let dest_name = if zip_entry_matches(&name, "ffmpeg.exe") {
            found_ffmpeg = true;
            "ffmpeg.exe"
        } else if zip_entry_matches(&name, "ffprobe.exe") {
            found_ffprobe = true;
            "ffprobe.exe"
        } else {
            continue;
        };
        let dest = target_dir.join(dest_name);
        let part_dest = target_dir.join(format!("{}.part", dest_name));
        let mut out = File::create(&part_dest)
            .map_err(|e| DownloadError::Other(format!("create output failed: {e}")))?;
        std::io::copy(&mut entry, &mut out)
            .map_err(|e| DownloadError::Other(format!("extract failed: {e}")))?;
        out.flush().ok();
        drop(out);
        fs::rename(&part_dest, &dest)
            .map_err(|e| DownloadError::Other(format!("finalize extracted file failed: {e}")))?;
    }

    let _ = fs::remove_file(&part);
    if !found_ffmpeg || !found_ffprobe {
        return Err(DownloadError::Other(
            "ffmpeg.exe or ffprobe.exe not found in archive".to_string(),
        ));
    }
    Ok(target_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_case_insensitive() {
        assert!(sha256_matches("abc", "ABC"));
        assert!(!sha256_matches("abc", "def"));
    }

    #[test]
    fn parse_sha256_text_handles_variants() {
        let plain = "19e86172c2f4345a40ac5b3467bcaa6702623d24f3defdf9feceb7a070f28288";
        assert_eq!(parse_sha256_text(plain).as_deref(), Some(plain));
        let with_name = "19E86172C2F4345A40AC5B3467BCAA6702623D24F3DEFDF9FECEB7A070F28288  model.onnx";
        assert_eq!(
            parse_sha256_text(with_name).as_deref(),
            Some("19e86172c2f4345a40ac5b3467bcaa6702623d24f3defdf9feceb7a070f28288")
        );
        assert!(parse_sha256_text("not a hash").is_none());
        assert!(parse_sha256_text("gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg").is_none());
    }

    #[test]
    fn zip_entry_filter_works() {
        assert!(zip_entry_matches("ffmpeg-9.1-essentials_build/bin/ffmpeg.exe", "ffmpeg.exe"));
        assert!(zip_entry_matches("ffmpeg-9.1-essentials_build/bin/ffprobe.exe", "ffprobe.exe"));
        assert!(!zip_entry_matches("../../evil.exe", "ffmpeg.exe"));
        assert!(!zip_entry_matches("docs/readme.txt", "ffmpeg.exe"));
    }

    #[test]
    fn catalog_sanity() {
        let mut names = std::collections::HashSet::new();
        for entry in MODEL_CATALOG {
            assert!(entry.url.starts_with("https://"));
            assert_eq!(entry.sha256.len(), 64);
            assert!(entry.sha256.chars().all(|c| c.is_ascii_hexdigit()));
            assert!(names.insert(entry.filename));
        }
        assert_eq!(MODEL_CATALOG.len(), 6);
        // Anime FP16 must point at the FP16 file, not the full-precision one.
        let anime = MODEL_CATALOG.iter().find(|e| e.id == "anime-v3").unwrap();
        assert!(anime.url.ends_with("model_fp16.onnx"));
        assert_eq!(anime.size_bytes, 1_253_495);
        for entry in MODEL_CATALOG {
            assert!(entry.min_vram_mb > 0);
            assert!(entry.recommended_vram_mb >= entry.min_vram_mb);
            assert!(!entry.license_label.is_empty());
            assert!(!entry.best_for.is_empty());
            assert!(matches!(entry.precision_note, "FP16" | "FP32"));
        }
        assert_eq!(anime.tier, ModelTier::Compact);
        assert!(!anime.is_non_commercial);
    }

    #[test]
    fn face_catalog_sanity() {
        assert_eq!(FACE_MODEL_CATALOG.len(), 2);
        let mut ids = std::collections::HashSet::new();
        let mut filenames = std::collections::HashSet::new();
        for entry in FACE_MODEL_CATALOG {
            assert!(entry.url.starts_with("https://"));
            assert_eq!(entry.sha256.len(), 64);
            assert!(entry.sha256.chars().all(|c| c.is_ascii_hexdigit()));
            assert!(ids.insert(entry.id));
            assert!(filenames.insert(entry.filename));
            // Face models must never appear in the 4x SR model catalog.
            assert!(MODEL_CATALOG.iter().all(|sr| sr.filename != entry.filename));
            assert!(MODEL_CATALOG.iter().all(|sr| sr.id != entry.id));
            assert!(!entry.license_label.is_empty());
            assert!(!entry.purpose.is_empty());
            assert!(entry.size_bytes > 0);
        }
        let yunet = FACE_MODEL_CATALOG.iter().find(|e| e.id == "face-yunet").unwrap();
        assert!(yunet.url.ends_with("face_detection_yunet_2026may.onnx"));
        assert_eq!(yunet.size_bytes, 229_738);
        assert_eq!(yunet.license_label, "MIT");
        let gfpgan = FACE_MODEL_CATALOG.iter().find(|e| e.id == "face-gfpgan").unwrap();
        assert!(gfpgan.url.ends_with("gfpgan-v1.4.onnx"));
        assert_eq!(gfpgan.size_bytes, 170_362_246);
        assert_eq!(gfpgan.license_label, "Apache-2.0");
        assert!(gfpgan.dataset_note.is_some());
    }

    #[test]
    fn model_nicknames_unique_and_short() {
        let mut names = std::collections::HashSet::new();
        for entry in MODEL_CATALOG {
            assert!(!entry.display_name.is_empty());
            assert!(entry.display_name.len() <= 28);
            assert!(names.insert(entry.display_name));
            assert!(!entry.best_for.is_empty());
        }
        let mut face_names = std::collections::HashSet::new();
        for entry in FACE_MODEL_CATALOG {
            assert!(!entry.display_name.is_empty());
            assert!(entry.display_name.len() <= 28);
            assert!(face_names.insert(entry.display_name));
            assert!(!entry.best_for.is_empty());
        }
    }

    #[test]
    fn face_pack_missing_dir_is_not_installed() {
        let dir = std::env::temp_dir().join("pixlift_face_pack_nonexistent_test_dir");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!face_pack_installed(&dir));
    }

    fn test_entry(tier: ModelTier, min: u32, rec: u32) -> ModelEntry {
        ModelEntry {
            id: "test",
            filename: "test.onnx",
            display_name: "Test",
            size_bytes: 1,
            purpose: "",
            url: "https://example.com/x.onnx",
            sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            tier,
            min_vram_mb: min,
            recommended_vram_mb: rec,
            recommended_tile: None,
            license_label: "BSD-3-Clause",
            is_non_commercial: false,
            precision_note: "FP16",
            best_for: "",
            caution_note: None,
        }
    }

    #[test]
    fn recommend_8gb_rtx_5060() {
        let compact = test_entry(ModelTier::Compact, 2048, 4096);
        let quality = test_entry(ModelTier::Quality, 4096, 6144);
        let heavy = test_entry(ModelTier::Heavy, 8192, 12288);
        assert_eq!(
            recommend_for_gpu(&compact, Some(7899), false),
            ModelRecommendation::Recommended
        );
        assert_eq!(
            recommend_for_gpu(&quality, Some(7899), false),
            ModelRecommendation::Recommended
        );
        // Heavy needs 8 GB minimum, the card has 7899 MB.
        assert_eq!(
            recommend_for_gpu(&heavy, Some(7899), false),
            ModelRecommendation::LowVram
        );
    }

    #[test]
    fn recommend_4gb_gpu() {
        let compact = test_entry(ModelTier::Compact, 2048, 4096);
        let quality = test_entry(ModelTier::Quality, 4096, 6144);
        let heavy = test_entry(ModelTier::Heavy, 8192, 12288);
        assert_eq!(
            recommend_for_gpu(&compact, Some(4096), false),
            ModelRecommendation::Recommended
        );
        assert_eq!(
            recommend_for_gpu(&quality, Some(4096), false),
            ModelRecommendation::HeavyTile
        );
        assert_eq!(
            recommend_for_gpu(&heavy, Some(4096), false),
            ModelRecommendation::LowVram
        );
    }

    #[test]
    fn recommend_2gb_gpu() {
        let compact = test_entry(ModelTier::Compact, 2048, 4096);
        let quality = test_entry(ModelTier::Quality, 4096, 6144);
        assert_eq!(
            recommend_for_gpu(&compact, Some(2048), false),
            ModelRecommendation::HeavyTile
        );
        assert_eq!(
            recommend_for_gpu(&compact, Some(2047), false),
            ModelRecommendation::LowVram
        );
        assert_eq!(
            recommend_for_gpu(&quality, Some(2048), false),
            ModelRecommendation::LowVram
        );
    }

    #[test]
    fn recommend_cpu_fallback() {
        let compact = test_entry(ModelTier::Compact, 1024, 2048);
        assert_eq!(
            recommend_for_gpu(&compact, Some(7899), true),
            ModelRecommendation::LowVram
        );
        assert_eq!(
            recommend_for_gpu(&compact, None, true),
            ModelRecommendation::LowVram
        );
    }

    #[test]
    fn badge_text_and_colors() {
        assert_eq!(ModelRecommendation::Recommended.badge(), "[★ RECOMMENDED]");
        assert_eq!(ModelRecommendation::HeavyTile.badge(), "[HEAVY · 256PX TILE]");
        assert_eq!(ModelRecommendation::LowVram.badge(), "[NOT ADVISED · LOW VRAM]");
        assert_eq!(ModelRecommendation::Recommended.color_rgb(), (0x74, 0xB8, 0x7E));
        assert_eq!(ModelRecommendation::HeavyTile.color_rgb(), (0xD4, 0xB4, 0x6A));
        assert_eq!(ModelRecommendation::LowVram.color_rgb(), (0xC9, 0x6D, 0x6D));
        assert_eq!(ModelTier::Heavy.tag(), "[HEAVY]");
        assert_eq!(tile_tip(None), "Whole Frame");
        assert_eq!(tile_tip(Some(256)), "256 px");
    }

    #[test]
    fn binary_content_type_check() {
        assert!(is_binary_content_type("application/octet-stream"));
        assert!(is_binary_content_type(""));
        assert!(!is_binary_content_type("text/html; charset=utf-8"));
        assert!(!is_binary_content_type("application/json"));
    }

    #[test]
    fn text_payload_detection() {
        assert!(looks_like_text_payload(b"<!DOCTYPE html>"));
        assert!(looks_like_text_payload(b"{\"error\":true}"));
        assert!(looks_like_text_payload(b"version https://git-lfs.github.com/spec/v1"));
        assert!(!looks_like_text_payload(&[0x08, 0x08, 0x12, 0x07]));
        assert!(!looks_like_text_payload(b""));
    }
}
