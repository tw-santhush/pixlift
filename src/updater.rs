//! GitHub Releases auto-updater for PixLift.
//!
//! Pure helpers (version compare, SHA-256 sums parsing, safe zip entry names)
//! plus a short network probe against the GitHub Releases API and a verified
//! Windows swap of the exe-adjacent payload files. Never touches
//! `models/*.onnx` or `settings.json` and never requests UAC elevation.

use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const RELEASES_API_URL: &str =
    "https://api.github.com/repos/tw-santhush/pixlift/releases/latest";
pub const RELEASES_PAGE_URL: &str = "https://github.com/tw-santhush/pixlift/releases";
/// Minimum time between automatic startup update checks (12 hours).
pub const CHECK_COOLDOWN_SECS: u64 = 12 * 60 * 60;
pub const UPDATE_TEMP_DIR: &str = "pixlift_update";

/// Payload files allowed to be extracted and installed from the release zip.
pub const EXPECTED_PAYLOAD: [&str; 4] = [
    "pixlift.exe",
    "pixlift-cli.exe",
    "DirectML.dll",
    "models/README.md",
];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseAsset {
    pub name: String,
    #[serde(alias = "browser_download_url")]
    pub download_url: String,
    #[serde(default)]
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseInfo {
    #[serde(alias = "tag_name")]
    pub tag_name: String,
    #[serde(default)]
    pub body: Option<String>,
    #[serde(default)]
    pub html_url: Option<String>,
    #[serde(default)]
    pub assets: Vec<ReleaseAsset>,
}

impl ReleaseInfo {
    pub fn notes(&self) -> &str {
        self.body.as_deref().unwrap_or("")
    }

    pub fn page_url(&self) -> &str {
        self.html_url.as_deref().unwrap_or(RELEASES_PAGE_URL)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UpdateError {
    Cancelled,
    Other(String),
}

impl std::fmt::Display for UpdateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UpdateError::Cancelled => write!(f, "Update cancelled"),
            UpdateError::Other(msg) => write!(f, "{msg}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstallOutcome {
    /// New binaries were swapped in and the new `pixlift.exe` was launched.
    Installed { warning: Option<String> },
    /// The install folder is read-only; caller should open the releases page.
    ReadOnlyDir { releases_url: String },
}

pub fn user_agent() -> String {
    format!("PixLift/{}", env!("CARGO_PKG_VERSION"))
}

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// True when the 12-hour startup check cooldown has elapsed.
pub fn should_check(last_check_unix: Option<u64>, now: u64) -> bool {
    match last_check_unix {
        None => true,
        Some(last) => now >= last.saturating_add(CHECK_COOLDOWN_SECS),
    }
}

// ------------------------------------------------------- pure helpers

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedVersion {
    core: Vec<u64>,
    prerelease: Option<String>,
}

fn parse_version(raw: &str) -> Option<ParsedVersion> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let trimmed = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    // Drop build metadata.
    let trimmed = trimmed.split('+').next().unwrap_or(trimmed);
    let (core_str, pre) = match trimmed.split_once('-') {
        Some((c, p)) if !p.is_empty() => (c, Some(p.to_ascii_lowercase())),
        Some((c, _)) => (c, None),
        None => (trimmed, None),
    };
    if core_str.is_empty() {
        return None;
    }
    let mut core = Vec::new();
    for part in core_str.split('.') {
        if part.is_empty() || !part.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        core.push(part.parse::<u64>().ok()?);
    }
    if core.is_empty() {
        return None;
    }
    // Normalize to 3 components (major.minor.patch) for comparisons.
    while core.len() < 3 {
        core.push(0);
    }
    Some(ParsedVersion {
        core,
        prerelease: pre,
    })
}

/// True when `latest_tag` is a newer stable/valid version than `current`.
///
/// Handles leading `v`, multi-digit components (`v2.10.0 > v2.9.0`), equal
/// tags, and ignores prerelease tags when `current` is stable.
pub fn is_newer_version(current: &str, latest_tag: &str) -> bool {
    let Some(cur) = parse_version(current) else {
        return false;
    };
    let Some(latest) = parse_version(latest_tag) else {
        return false;
    };
    // A prerelease on the remote is ignored when the running build is stable.
    if latest.prerelease.is_some() && cur.prerelease.is_none() {
        return false;
    }
    match latest.core.cmp(&cur.core) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => match (&latest.prerelease, &cur.prerelease) {
            // Stable latest beats a running prerelease of the same core.
            (None, Some(_)) => true,
            // Both stable (equal tags) or both prerelease of equal core: not newer.
            _ => false,
        },
    }
}

/// Find the SHA-256 checksum for `asset_name` in the text of `SHA256SUMS.txt`.
/// Accepts `<hash>  <name>` and `<hash> *<name>` forms, including paths.
pub fn parse_sha256_for_asset(sums_txt: &str, asset_name: &str) -> Option<String> {
    let wanted = asset_name.trim();
    if wanted.is_empty() {
        return None;
    }
    for line in sums_txt.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(hash) = parts.next() else {
            continue;
        };
        if hash.len() != 64 || !hash.chars().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        let rest: Vec<&str> = parts.collect();
        if rest.is_empty() {
            continue;
        }
        let name_field = rest.join(" ");
        let name_field = name_field
            .trim_start_matches('*')
            .trim()
            .trim_matches('"');
        let file_name = name_field
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(name_field);
        if file_name.eq_ignore_ascii_case(wanted) || name_field.eq_ignore_ascii_case(wanted) {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

/// Reject zip entries that could escape the extraction directory:
/// `..` components, Windows drive prefixes, leading `/` or `\`, or NULs.
pub fn is_safe_zip_entry_name(name: &str) -> bool {
    if name.is_empty() || name.contains('\0') {
        return false;
    }
    if name.starts_with('/') || name.starts_with('\\') {
        return false;
    }
    if name.contains("..") {
        return false;
    }
    // Drive prefix like `C:` at the start (or after a separator).
    let bytes = name.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' {
        return false;
    }
    for part in name.split(['/', '\\']) {
        let b = part.as_bytes();
        if b.len() >= 2 && b[1] == b':' {
            return false;
        }
    }
    true
}

/// Pick the Windows release `.zip` asset: prefer names containing "windows".
pub fn pick_windows_zip_asset(assets: &[ReleaseAsset]) -> Option<&ReleaseAsset> {
    let is_zip = |a: &ReleaseAsset| a.name.to_ascii_lowercase().ends_with(".zip");
    assets
        .iter()
        .find(|a| is_zip(a) && a.name.to_ascii_lowercase().contains("windows"))
        .or_else(|| assets.iter().find(|a| is_zip(a)))
}

pub fn find_sums_asset(assets: &[ReleaseAsset]) -> Option<&ReleaseAsset> {
    assets
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case("SHA256SUMS.txt"))
        .or_else(|| {
            assets.iter().find(|a| {
                a.name.to_ascii_lowercase().ends_with("sha256sums.txt")
            })
        })
}

/// Map a zip entry name to one of the expected payload targets.
pub fn payload_target_for_entry(name: &str) -> Option<&'static str> {
    if !is_safe_zip_entry_name(name) {
        return None;
    }
    let normalized = name.replace('\\', "/");
    let lower = normalized.to_ascii_lowercase();
    if lower == "models/readme.md" || lower.ends_with("/models/readme.md") {
        return Some("models/README.md");
    }
    let file = lower.rsplit('/').next().unwrap_or("");
    match file {
        "pixlift.exe" => Some("pixlift.exe"),
        "pixlift-cli.exe" => Some("pixlift-cli.exe"),
        "directml.dll" => Some("DirectML.dll"),
        _ => None,
    }
}

// ------------------------------------------------------- network

pub fn fetch_latest_release() -> Result<ReleaseInfo, String> {
    let resp = crate::downloader::agent()
        .get(RELEASES_API_URL)
        .header("User-Agent", user_agent().as_str())
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| format!("{e}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(format!("GitHub API returned HTTP {}", status.as_u16()));
    }
    let mut text = String::new();
    resp.into_body()
        .into_reader()
        .read_to_string(&mut text)
        .map_err(|e| format!("read failed: {e}"))?;
    serde_json::from_str::<ReleaseInfo>(&text).map_err(|e| format!("invalid JSON: {e}"))
}

fn download_asset(
    url: &str,
    dest: &Path,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<String, UpdateError> {
    let resp = crate::downloader::agent()
        .get(url)
        .header("User-Agent", user_agent().as_str())
        .call()
        .map_err(|e| UpdateError::Other(format!("HTTP request failed: {e}")))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(UpdateError::Other(format!(
            "HTTP error {} while downloading update",
            status.as_u16()
        )));
    }
    let total = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());
    let mut reader = resp.into_body().into_reader();
    let mut file = fs::File::create(dest)
        .map_err(|e| UpdateError::Other(format!("create temp file failed: {e}")))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    let mut downloaded: u64 = 0;
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = fs::remove_file(dest);
            return Err(UpdateError::Cancelled);
        }
        let n = reader.read(&mut buf).map_err(|e| {
            let _ = fs::remove_file(dest);
            UpdateError::Other(format!("read failed: {e}"))
        })?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(|e| {
            let _ = fs::remove_file(dest);
            UpdateError::Other(format!("write failed: {e}"))
        })?;
        hasher.update(&buf[..n]);
        downloaded += n as u64;
        on_progress(downloaded, total);
    }
    file.flush()
        .map_err(|e| UpdateError::Other(format!("flush failed: {e}")))?;
    drop(file);
    if cancel.load(Ordering::Relaxed) {
        let _ = fs::remove_file(dest);
        return Err(UpdateError::Cancelled);
    }
    let finalized = hasher.finalize();
    Ok(finalized.iter().map(|b| format!("{:02x}", b)).collect())
}

fn fetch_text(url: &str) -> Result<String, UpdateError> {
    let resp = crate::downloader::agent()
        .get(url)
        .header("User-Agent", user_agent().as_str())
        .call()
        .map_err(|e| UpdateError::Other(format!("HTTP request failed: {e}")))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(UpdateError::Other(format!(
            "HTTP error {} while fetching checksums",
            status.as_u16()
        )));
    }
    let mut text = String::new();
    resp.into_body()
        .into_reader()
        .read_to_string(&mut text)
        .map_err(|e| UpdateError::Other(format!("read failed: {e}")))?;
    Ok(text)
}

// ------------------------------------------------------- install

/// Delete leftover `<exe_dir>\pixlift.exe.old` silently (ignores lock errors).
pub fn cleanup_old_exe() {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let _ = fs::remove_file(dir.join("pixlift.exe.old"));
        }
    }
}

/// Probe whether `dir` is writable by creating and removing a temp file.
pub fn dir_is_writable(dir: &Path) -> bool {
    let probe = dir.join(".pixlift_update_probe.tmp");
    match fs::write(&probe, b"") {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn copy_replace(src: &Path, dest: &Path) -> std::io::Result<()> {
    let tmp = dest.with_extension("pixlift_new");
    let _ = fs::remove_file(&tmp);
    fs::copy(src, &tmp)?;
    if dest.exists() {
        fs::remove_file(dest)?;
    }
    fs::rename(&tmp, dest).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        e
    })
}

/// Download, verify, and install the Windows release payload from `release`.
///
/// On success the new `pixlift.exe` is launched; the caller should close the
/// current process. Never touches `models/*.onnx` or `settings.json`.
pub fn run_install(
    release: &ReleaseInfo,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(u64, Option<u64>),
    on_status: &mut dyn FnMut(&str),
) -> Result<InstallOutcome, UpdateError> {
    let zip_asset = pick_windows_zip_asset(&release.assets).ok_or_else(|| {
        UpdateError::Other("This release has no Windows .zip asset".to_string())
    })?;
    let sums_asset = find_sums_asset(&release.assets).ok_or_else(|| {
        UpdateError::Other("Release is missing SHA256SUMS.txt; update aborted".to_string())
    })?;

    let exe_path = std::env::current_exe()
        .map_err(|e| UpdateError::Other(format!("cannot locate pixlift.exe: {e}")))?;
    let exe_dir = exe_path
        .parent()
        .ok_or_else(|| UpdateError::Other("cannot locate install folder".to_string()))?
        .to_path_buf();

    if !dir_is_writable(&exe_dir) {
        return Ok(InstallOutcome::ReadOnlyDir {
            releases_url: RELEASES_PAGE_URL.to_string(),
        });
    }

    let temp_dir = std::env::temp_dir().join(UPDATE_TEMP_DIR);
    if temp_dir.exists() {
        let _ = fs::remove_dir_all(&temp_dir);
    }
    fs::create_dir_all(&temp_dir)
        .map_err(|e| UpdateError::Other(format!("create temp dir failed: {e}")))?;

    let result = (|| -> Result<InstallOutcome, UpdateError> {
        on_status("Fetching SHA256SUMS.txt");
        let sums_text = fetch_text(&sums_asset.download_url)?;
        let expected_hash = parse_sha256_for_asset(&sums_text, &zip_asset.name).ok_or_else(
            || {
                UpdateError::Other(format!(
                    "SHA256SUMS.txt has no checksum for {}; update aborted",
                    zip_asset.name
                ))
            },
        )?;

        let safe_name = Path::new(&zip_asset.name)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("pixlift-update.zip");
        let zip_path = temp_dir.join(safe_name);

        on_status("Downloading update zip");
        let actual_hash = download_asset(&zip_asset.download_url, &zip_path, cancel, on_progress)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(UpdateError::Cancelled);
        }
        if !actual_hash.eq_ignore_ascii_case(&expected_hash) {
            return Err(UpdateError::Other(format!(
                "SHA-256 mismatch: expected {expected_hash}, got {actual_hash}"
            )));
        }

        on_status("Extracting update files");
        let extract_dir = temp_dir.join("extract");
        fs::create_dir_all(&extract_dir)
            .map_err(|e| UpdateError::Other(format!("create extract dir failed: {e}")))?;
        let file = fs::File::open(&zip_path)
            .map_err(|e| UpdateError::Other(format!("open zip failed: {e}")))?;
        let mut archive = zip::ZipArchive::new(file)
            .map_err(|e| UpdateError::Other(format!("open zip archive failed: {e}")))?;
        let mut found_main_exe = false;
        for i in 0..archive.len() {
            if cancel.load(Ordering::Relaxed) {
                return Err(UpdateError::Cancelled);
            }
            let mut entry = archive
                .by_index(i)
                .map_err(|e| UpdateError::Other(format!("read zip entry failed: {e}")))?;
            let name = entry.name().map(|c| c.into_owned()).unwrap_or_default();
            // Reject unsafe paths before doing anything with the entry.
            if !is_safe_zip_entry_name(&name) {
                continue;
            }
            let Some(target) = payload_target_for_entry(&name) else {
                continue;
            };
            if entry.is_dir() {
                continue;
            }
            let dest = extract_dir.join(target);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| {
                    UpdateError::Other(format!("create extract folder failed: {e}"))
                })?;
            }
            let mut out = fs::File::create(&dest)
                .map_err(|e| UpdateError::Other(format!("create extracted file failed: {e}")))?;
            std::io::copy(&mut entry, &mut out)
                .map_err(|e| UpdateError::Other(format!("extract failed: {e}")))?;
            out.flush().ok();
            drop(out);
            if target == "pixlift.exe" {
                found_main_exe = true;
            }
        }
        if !found_main_exe {
            return Err(UpdateError::Other(
                "pixlift.exe not found in the update zip".to_string(),
            ));
        }

        on_status("Installing update");
        let mut warnings: Vec<String> = Vec::new();
        let target_exe = exe_dir.join("pixlift.exe");
        let old_exe = exe_dir.join("pixlift.exe.old");
        let _ = fs::remove_file(&old_exe);
        fs::rename(&target_exe, &old_exe)
            .map_err(|e| UpdateError::Other(format!("could not move old pixlift.exe: {e}")))?;
        let new_exe_src = extract_dir.join("pixlift.exe");
        let moved = fs::rename(&new_exe_src, &target_exe)
            .or_else(|_| fs::copy(&new_exe_src, &target_exe).map(|_| ()));
        if let Err(e) = moved {
            // Best-effort restore of the previous exe.
            let _ = fs::rename(&old_exe, &target_exe);
            return Err(UpdateError::Other(format!(
                "could not install new pixlift.exe: {e}"
            )));
        }

        let optional: [(&str, &str); 3] = [
            ("pixlift-cli.exe", "pixlift-cli.exe"),
            ("DirectML.dll", "DirectML.dll"),
            ("models/README.md", "models\\README.md"),
        ];
        for (src_rel, dest_rel) in optional {
            let src = extract_dir.join(src_rel);
            if !src.exists() {
                continue;
            }
            let dest = exe_dir.join(dest_rel);
            if let Some(parent) = dest.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Err(e) = copy_replace(&src, &dest) {
                let fname = Path::new(dest_rel)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(dest_rel);
                warnings.push(format!("{fname} skipped: {e}"));
            }
        }

        on_status("Launching new version");
        std::process::Command::new(&target_exe)
            .spawn()
            .map_err(|e| UpdateError::Other(format!("installed, but launch failed: {e}")))?;

        let _ = fs::remove_dir_all(&temp_dir);
        let warning = if warnings.is_empty() {
            None
        } else {
            Some(warnings.join(" · "))
        };
        Ok(InstallOutcome::Installed { warning })
    })();

    if result.is_err() {
        let _ = fs::remove_dir_all(&temp_dir);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_compare_handles_v_prefix_and_multidigit() {
        assert!(is_newer_version("2.0.0", "v2.1.0"));
        assert!(is_newer_version("v2.9.0", "v2.10.0"));
        assert!(is_newer_version("2.0.0", "2.0.1"));
        assert!(is_newer_version("1.9.9", "v2.0.0"));
    }

    #[test]
    fn version_compare_equal_and_older() {
        assert!(!is_newer_version("v2.1.0", "v2.1.0"));
        assert!(!is_newer_version("2.1.0", "v2.1.0"));
        assert!(!is_newer_version("v2.10.0", "v2.9.0"));
        assert!(!is_newer_version("2.0.0", "v2.0.0"));
        assert!(!is_newer_version("2.0.0", "not-a-version"));
        assert!(!is_newer_version("2.0.0", ""));
    }

    #[test]
    fn version_compare_ignores_prerelease_for_stable_current() {
        assert!(!is_newer_version("2.0.0", "v2.1.0-beta.1"));
        assert!(!is_newer_version("2.0.0", "v2.0.0-rc.1"));
        assert!(is_newer_version("2.1.0-beta.1", "v2.1.0"));
        assert!(is_newer_version("2.0.0", "v3.0.0-rc.1") == false);
    }

    #[test]
    fn sha256_sums_parser_matches_asset_names() {
        let sums = "\
# comment
aaaa: not a hash
19e86172c2f4345a40ac5b3467bcaa6702623d24f3defdf9feceb7a070f28288  pixlift-windows-x64.zip
0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef *other.zip
";
        assert_eq!(
            parse_sha256_for_asset(sums, "pixlift-windows-x64.zip").as_deref(),
            Some("19e86172c2f4345a40ac5b3467bcaa6702623d24f3defdf9feceb7a070f28288")
        );
        assert_eq!(
            parse_sha256_for_asset(sums, "other.zip").as_deref(),
            Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
        );
        assert!(parse_sha256_for_asset(sums, "missing.zip").is_none());
        assert!(parse_sha256_for_asset("not checksums", "a.zip").is_none());
    }

    #[test]
    fn zip_entry_names_reject_escapes() {
        assert!(is_safe_zip_entry_name("pixlift.exe"));
        assert!(is_safe_zip_entry_name("pixlift-windows/pixlift.exe"));
        assert!(is_safe_zip_entry_name("models/README.md"));
        assert!(!is_safe_zip_entry_name("../pixlift.exe"));
        assert!(!is_safe_zip_entry_name("a/../../evil.exe"));
        assert!(!is_safe_zip_entry_name("/pixlift.exe"));
        assert!(!is_safe_zip_entry_name("\\pixlift.exe"));
        assert!(!is_safe_zip_entry_name("C:pixlift.exe"));
        assert!(!is_safe_zip_entry_name("C:/Windows/evil.exe"));
        assert!(!is_safe_zip_entry_name("models\\..\\evil.exe"));
        assert!(!is_safe_zip_entry_name(""));
    }

    #[test]
    fn payload_mapping_only_allows_expected_files() {
        assert_eq!(payload_target_for_entry("pixlift.exe"), Some("pixlift.exe"));
        assert_eq!(
            payload_target_for_entry("pixlift-v2/pixlift-cli.exe"),
            Some("pixlift-cli.exe")
        );
        assert_eq!(
            payload_target_for_entry("bin/DirectML.dll"),
            Some("DirectML.dll")
        );
        assert_eq!(
            payload_target_for_entry("models/README.md"),
            Some("models/README.md")
        );
        assert_eq!(
            payload_target_for_entry("pkg/models/readme.md"),
            Some("models/README.md")
        );
        assert_eq!(payload_target_for_entry("models/evil.onnx"), None);
        assert_eq!(payload_target_for_entry("../pixlift.exe"), None);
        assert_eq!(payload_target_for_entry("settings.json"), None);
    }

    #[test]
    fn windows_zip_asset_preference() {
        let assets = vec![
            ReleaseAsset {
                name: "pixlift-linux-x64.zip".to_string(),
                download_url: "https://example.com/l.zip".to_string(),
                size: 1,
            },
            ReleaseAsset {
                name: "pixlift-windows-x64.zip".to_string(),
                download_url: "https://example.com/w.zip".to_string(),
                size: 2,
            },
            ReleaseAsset {
                name: "SHA256SUMS.txt".to_string(),
                download_url: "https://example.com/s.txt".to_string(),
                size: 3,
            },
        ];
        let picked = pick_windows_zip_asset(&assets).unwrap();
        assert_eq!(picked.name, "pixlift-windows-x64.zip");
        assert_eq!(find_sums_asset(&assets).unwrap().name, "SHA256SUMS.txt");
        assert!(pick_windows_zip_asset(&assets[2..]).is_none());
    }

    #[test]
    fn cooldown_is_twelve_hours() {
        assert!(should_check(None, 1_000));
        assert!(!should_check(Some(1_000), 1_000 + CHECK_COOLDOWN_SECS - 1));
        assert!(should_check(Some(1_000), 1_000 + CHECK_COOLDOWN_SECS));
    }

    #[test]
    fn release_json_parses_github_shape() {
        let json = r#"{
            "tag_name": "v2.1.0",
            "body": "Notes here",
            "html_url": "https://github.com/tw-santhush/pixlift/releases/tag/v2.1.0",
            "assets": [
                {"name": "pixlift-windows-x64.zip", "browser_download_url": "https://example.com/a.zip", "size": 123}
            ]
        }"#;
        let info: ReleaseInfo = serde_json::from_str(json).unwrap();
        assert_eq!(info.tag_name, "v2.1.0");
        assert_eq!(info.notes(), "Notes here");
        assert_eq!(info.assets[0].download_url, "https://example.com/a.zip");
    }
}
