use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use sha2::{Digest, Sha256};

pub struct ModelEntry {
    pub id: &'static str,
    pub filename: &'static str,
    pub display_name: &'static str,
    pub size_bytes: u64,
    pub purpose: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
}

/// Plain-English description used for hover tooltips in the model dropdown.
pub fn model_description(path: &std::path::Path) -> String {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    match stem {
        "realesr-general-x4v3-fp16" =>
            "Best all-rounder for real videos, photos & social clips. Fast FP16 speed; ideal on 4 GB+ GPUs.".to_string(),
        "realesr-general-x4v3-dn50" =>
            "Less smooth / more natural texture for live-action footage & faces (50% denoise). Ideal on 4 GB+ GPUs.".to_string(),
        "realesr-animevideov3" =>
            "Fastest model — built for anime, 2D cartoons, illustrations & quick previews. Runs easily on any GPU.".to_string(),
        _ => "Custom ONNX model — inspect results with Preview Frame first".to_string(),
    }
}

pub static MODEL_CATALOG: &[ModelEntry] = &[
    ModelEntry {
        id: "general-fp16",
        filename: "realesr-general-x4v3-fp16.onnx",
        display_name: "General v3 FP16 — Recommended",
        size_bytes: 2_444_980,
        purpose: "Best balance for photos and general video (~2.4 MB).",
        url: "https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model_fp16.onnx",
        sha256: "19e86172c2f4345a40ac5b3467bcaa6702623d24f3defdf9feceb7a070f28288",
    },
    ModelEntry {
        id: "general-dn50",
        filename: "realesr-general-x4v3-dn50.onnx",
        display_name: "General v3 dn50 — Natural / Less Smooth",
        size_bytes: 4_860_000,
        purpose: "Softer 50% denoise for realistic footage (~4.9 MB).",
        url: "https://huggingface.co/Danielmm78/realesrgan-general-x4v3/resolve/main/realesr-general-x4v3-dn50.onnx",
        sha256: "152a44621a7906878d0a580c0347e8bcce78bafeb949af99383fba13e81f253a",
    },
    ModelEntry {
        id: "anime-v3",
        filename: "realesr-animevideov3.onnx",
        display_name: "Anime v3 FP16 — Fast / 2D & Cartoons",
        size_bytes: 1_253_495,
        purpose: "Fastest preview and animation (~1.2 MB).",
        url: "https://huggingface.co/skillsafe-ai/realesr-animevideov3/resolve/main/model_fp16.onnx",
        sha256: "3e8ba0496441c428408c9b8f1192d956100095f4a978322aa93fcd630ce144c9",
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

fn agent() -> ureq::Agent {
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
        assert_eq!(MODEL_CATALOG.len(), 3);
        // Anime FP16 must point at the FP16 file, not the full-precision one.
        let anime = MODEL_CATALOG.iter().find(|e| e.id == "anime-v3").unwrap();
        assert!(anime.url.ends_with("model_fp16.onnx"));
        assert_eq!(anime.size_bytes, 1_253_495);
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
