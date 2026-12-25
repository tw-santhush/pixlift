use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const VAE_SHA256: &str = "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1";
pub const GGUF_Q8_SHA256: &str = "be0d60083a2051a265eb4b77f28edf494e6db67ffc250216f32b72292e5cbd96";
pub const GGUF_Q4_SHA256: &str = "e665e3909de1a8c88a69c609bca9d43ff5a134647face2ce4497640cc3597f0e";

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HqModel {

    Q8,
    Q4,
}

impl Default for HqModel {
    fn default() -> Self {
        HqModel::Q8
    }
}

impl HqModel {
    pub fn filename(&self) -> &'static str {
        match self {
            HqModel::Q8 => "seedvr2_ema_3b-Q8_0.gguf",
            HqModel::Q4 => "seedvr2_ema_3b-Q4_K_M.gguf",
        }
    }
    pub fn label(&self) -> &'static str {
        match self {
            HqModel::Q8 => "Q8_0 (Best)",
            HqModel::Q4 => "Q4_K_M (Low VRAM)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HqStatus {
    NotInstalled,
    MissingVenv,
    MissingRepo,
    MissingVae,
    MissingModel(HqModel),
    Ready(HqModel),
}

#[derive(Debug, Clone)]
pub struct HqPaths {
    pub root: PathBuf,
    pub repo: PathBuf,
    pub python: PathBuf,
    pub models: PathBuf,
}

pub fn default_hq_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        PathBuf::from(local).join("PixLift").join("hq_engine")
    } else {
        PathBuf::from("hq_engine")
    }
}

pub fn hq_paths(dir: &Path) -> HqPaths {
    HqPaths {
        root: dir.to_path_buf(),
        repo: dir.join("repo"),
        python: dir.join(".venv").join("Scripts").join("python.exe"),
        models: dir.join("models"),
    }
}

fn try_python_candidate(program: &str, prefix: &[&str]) -> Option<String> {
    if program.trim().is_empty() {
        return None;
    }
    let lower = program.to_lowercase();
    if lower.contains("windowsapps") {
        return None;
    }
    let mut cmd = Command::new(program);
    for a in prefix {
        cmd.arg(a);
    }
    cmd.arg("-c")
        .arg("import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')");
    if let Ok(out) = cmd.output() {
        if out.status.success() {
            let v = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if v == "3.12" || v == "3.13" {
                if prefix.is_empty() {
                    return Some(program.to_string());
                }
                return Some(format!("{} {}", program, prefix.join(" ")));
            }
        }
    }
    None
}

fn detect_uv() -> Option<PathBuf> {
    // PATH first
    if let Ok(out) = Command::new("uv").arg("--version").output() {
        if out.status.success() {
            return Some(PathBuf::from("uv"));
        }
    }
    // where.exe uv
    if let Ok(out) = Command::new("where.exe").arg("uv").output() {
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let p = line.trim();
            if p.is_empty() {
                continue;
            }
            let path = PathBuf::from(p);
            if path.is_file() {
                if let Ok(o) = Command::new(&path).arg("--version").output() {
                    if o.status.success() {
                        return Some(path);
                    }
                }
            }
        }
    }
    // known user-local location
    if let Ok(up) = std::env::var("USERPROFILE") {
        let p = PathBuf::from(up).join(".local").join("bin").join("uv.exe");
        if p.is_file() {
            if let Ok(o) = Command::new(&p).arg("--version").output() {
                if o.status.success() {
                    return Some(p);
                }
            }
        }
    }
    None
}

pub fn detect_python312() -> Option<String> {
    // 1. py launcher (3.12 then 3.13)
    for ver in ["3.12", "3.13"] {
        let arg = format!("-{}", ver);
        if let Some(s) = try_python_candidate("py", &[&arg]) {
            return Some(s);
        }
    }

    // 2. where.exe python (skip WindowsApps stubs)
    if let Ok(out) = Command::new("where.exe").arg("python").output() {
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let p = line.trim();
            if p.is_empty() || p.to_lowercase().contains("windowsapps") {
                continue;
            }
            if let Some(s) = try_python_candidate(p, &[]) {
                return Some(s);
            }
        }
    }

    // 3. bare python / python3 on PATH
    for name in ["python", "python3"] {
        if let Some(s) = try_python_candidate(name, &[]) {
            return Some(s);
        }
    }

    // 4. standard Windows install locations
    let mut globs: Vec<PathBuf> = Vec::new();
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        globs.push(PathBuf::from(&local).join("Programs").join("Python").join("Python312").join("python.exe"));
        globs.push(PathBuf::from(&local).join("Programs").join("Python").join("Python313").join("python.exe"));
    }
    if let Ok(pf) = std::env::var("ProgramFiles") {
        globs.push(PathBuf::from(&pf).join("Python312").join("python.exe"));
        globs.push(PathBuf::from(&pf).join("Python313").join("python.exe"));
    }
    globs.push(PathBuf::from("C:\\Python312\\python.exe"));
    globs.push(PathBuf::from("C:\\Python313\\python.exe"));
    for p in &globs {
        if p.is_file() {
            if let Some(s) = try_python_candidate(&p.to_string_lossy(), &[]) {
                return Some(s);
            }
        }
    }

    // 5. uv fallback (auto-installs Python 3.12 into its own cache)
    if detect_uv().is_some() {
        return Some("uv (auto-installs Python 3.12)".to_string());
    }

    None
}

pub fn detect_hq_status(dir: &Path) -> HqStatus {
    let p = hq_paths(dir);
    if !p.python.is_file() {
        return HqStatus::MissingVenv;
    }
    if !p.repo.join("inference_cli.py").is_file() {
        return HqStatus::MissingRepo;
    }
    if !p.models.join("ema_vae_fp16.safetensors").is_file() {
        return HqStatus::MissingVae;
    }
    // ready if at least one gguf present
    let q8 = p.models.join(HqModel::Q8.filename()).is_file();
    let q4 = p.models.join(HqModel::Q4.filename()).is_file();
    if q8 {
        return HqStatus::Ready(HqModel::Q8);
    }
    if q4 {
        return HqStatus::Ready(HqModel::Q4);
    }
    HqStatus::MissingModel(HqModel::Q8)
}

pub fn hq_model_installed(dir: &Path, model: HqModel) -> bool {
    let p = hq_paths(dir);
    if !p.python.is_file()
        || !p.repo.join("inference_cli.py").is_file()
        || !p.models.join("ema_vae_fp16.safetensors").is_file()
    {
        return false;
    }
    p.models.join(model.filename()).is_file()
}

#[derive(Debug, Clone)]
pub struct HqCommandParams {
    pub python: PathBuf,
    pub script: PathBuf,
    pub model_dir: PathBuf,
    pub input: PathBuf,
    pub output: PathBuf,
    pub model: HqModel,
    pub vram_mb: u64,
    pub is_video: bool,
    pub video_frames: Option<u64>,
    pub target_resolution: u32,
}

pub fn build_hq_args(p: &HqCommandParams) -> Vec<String> {
    let mut args: Vec<String> = Vec::new();
    args.push(p.script.to_string_lossy().to_string());
    args.push(p.input.to_string_lossy().to_string());
    args.push("--output".to_string());
    args.push(p.output.to_string_lossy().to_string());
    args.push("--model_dir".to_string());
    args.push(p.model_dir.to_string_lossy().to_string());
    args.push("--dit_model".to_string());
    args.push(p.model.filename().to_string());
    args.push("--resolution".to_string());
    args.push(p.target_resolution.to_string());
    args.push("--output_format".to_string());
    args.push(if p.is_video { "mp4".to_string() } else { "png".to_string() });
    args.push("--color_correction".to_string());
    args.push("lab".to_string());
    args.push("--attention_mode".to_string());
    args.push("sdpa".to_string());

    let low_vram = p.vram_mb <= 9 * 1024;
    let mid_vram = p.vram_mb >= 12 * 1024 && p.vram_mb < 20 * 1024;

    if low_vram {
        args.push("--dit_offload_device".to_string());
        args.push("cpu".to_string());
        args.push("--vae_offload_device".to_string());
        args.push("cpu".to_string());
        args.push("--blocks_to_swap".to_string());
        args.push("32".to_string());
        args.push("--swap_io_components".to_string());
        args.push("--vae_encode_tiled".to_string());
        args.push("--vae_decode_tiled".to_string());
        args.push("--vae_encode_tile_size".to_string());
        args.push("768".to_string());
        args.push("--vae_decode_tile_size".to_string());
        args.push("768".to_string());
    } else if mid_vram {
        args.push("--dit_offload_device".to_string());
        args.push("cpu".to_string());
        args.push("--blocks_to_swap".to_string());
        args.push("16".to_string());
        args.push("--vae_encode_tiled".to_string());
        args.push("--vae_decode_tiled".to_string());
    } else {
        // high vram: no offload
    }

    args.push("--batch_size".to_string());
    if p.is_video {
        args.push("5".to_string());
    } else {
        args.push("1".to_string());
    }

    // Memory-bounded streaming for long videos on low VRAM. Verified flag
    // in inference_cli.py: --chunk_size N processes N frames per chunk and
    // clears memory between chunks instead of holding all frames at once.
    if p.is_video
        && p.vram_mb <= 9 * 1024
        && p.video_frames.map(|f| f > 120).unwrap_or(false)
    {
        args.push("--chunk_size".to_string());
        args.push("100".to_string());
    }

    args
}

pub fn build_hq_command(p: &HqCommandParams) -> Command {
    let mut cmd = Command::new(&p.python);
    cmd.arg(&p.script);
    // We'll rebuild args via build_hq_args but skip script duplicate:
    let args = build_hq_args(p);
    // args[0] is script already passed? We passed script separately; remove first
    for a in args.into_iter().skip(1) {
        cmd.arg(a);
    }
    cmd
}

/// Parse a progress fraction in `0.0..=1.0` from a single HQ engine output
/// line. Returns `None` when the line carries no numeric progress.
///
/// Recognised forms (case-insensitive):
/// - `Encoding batch 4/21`, `Upscaling batch 4/21`, `Post-processing batch 4/21`,
///   `chunk 4/21`, `Batch 4/21`;
/// - tqdm bars such as `EulerSampler: 50%|####| 1/2 [00:10<00:10]` (percentage used
///   only when no batch/chunk fraction is present on the same line);
/// - bare `X/Y` ratios.
pub fn parse_progress_line(line: &str) -> Option<f64> {
    let cleaned = strip_ansi_codes(line);
    let lower = cleaned.to_lowercase();

    // Phase weights derived from measured wall-clock on wonka_3s.mp4:
    // Phase 1 (encode) ~17%, Phase 2 (upscale) ~8%, Phase 3 (decode) ~75%.
    let (base, span) = if lower.contains("encod") {
        (0.02_f64, 0.16_f64)
    } else if lower.contains("upscal") {
        (0.18_f64, 0.10_f64)
    } else if lower.contains("decod") {
        (0.28_f64, 0.70_f64)
    } else if lower.contains("post")
        || lower.contains("saving")
        || lower.contains("mux")
        || lower.contains("phase 4")
    {
        (0.98_f64, 0.02_f64)
    } else if lower.contains("chunk") {
        (0.28_f64, 0.70_f64)
    } else {
        (0.0_f64, 1.0_f64)
    };

    // Prefer explicit batch/chunk numbering over tqdm percentages.
    let batch_re = regex_lite_find_batch(&cleaned);
    if let Some((a, b)) = batch_re {
        if b > 0 {
            let r = (a as f64 / b as f64).clamp(0.0, 1.0);
            return Some((base + r * span).clamp(0.0, 1.0));
        }
    }

    // tqdm percentage bar: scale within the detected phase when possible.
    if let Some(pct) = parse_percent(&cleaned) {
        return Some((base + (pct / 100.0) * span).clamp(0.0, 1.0));
    }

    // Generic X/Y ratio.
    if let Some((a, b)) = parse_xy_ratio(&cleaned) {
        if b > 0 {
            let r = (a as f64 / b as f64).clamp(0.0, 1.0);
            return Some((base + r * span).clamp(0.0, 1.0));
        }
    }

    let _ = lower;
    None
}

/// Alias kept for callers/tests that use the more explicit name.
pub fn parse_progress_fraction(line: &str) -> Option<f64> {
    parse_progress_line(line)
}

/// Alias kept for callers/tests that use the `hq_` prefix.
pub fn hq_progress_fraction(line: &str) -> Option<f64> {
    parse_progress_line(line)
}

fn parse_percent(input: &str) -> Option<f64> {
    // Find a number immediately followed by '%'.
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            // walk backwards to collect digits/dot
            let mut j = i;
            while j > 0 && (bytes[j - 1].is_ascii_digit() || bytes[j - 1] == b'.') {
                j -= 1;
            }
            if j < i {
                if let Ok(s) = std::str::from_utf8(&bytes[j..i]) {
                    if let Ok(v) = s.parse::<f64>() {
                        return Some(v);
                    }
                }
            }
        }
        i += 1;
    }
    None
}

fn regex_lite_find_batch(input: &str) -> Option<(u64, u64)> {
    let lower = input.to_lowercase();
    // Look for keywords followed (anywhere) by X/Y.
    let keywords = ["batch", "chunk", "encoding", "upscaling", "post-processing", "post processing"];
    let has_keyword = keywords.iter().any(|k| lower.contains(k));
    if !has_keyword {
        // Still allow a bare "X/Y" only if it looks like a ratio with small-ish
        // denominator? We handle generic separately; here require keyword.
        return None;
    }
    parse_xy_ratio(input)
}

fn parse_xy_ratio(input: &str) -> Option<(u64, u64)> {
    // Find first "digits / digits" occurrence.
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            // skip spaces
            let mut j = i;
            while j < bytes.len() && bytes[j] == b' ' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'/' {
                j += 1;
                while j < bytes.len() && bytes[j] == b' ' {
                    j += 1;
                }
                if j < bytes.len() && bytes[j].is_ascii_digit() {
                    let num_start = start;
                    let num_end = i;
                    let mut k = j;
                    while k < bytes.len() && bytes[k].is_ascii_digit() {
                        k += 1;
                    }
                    let a: u64 = input[num_start..num_end].parse().ok()?;
                    let b: u64 = input[j..k].parse().ok()?;
                    return Some((a, b));
                }
            }
        } else {
            i += 1;
        }
    }
    None
}

/// Strip ANSI escape sequences (CSI and simple ESC) from a string.
pub fn strip_ansi_codes(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{001b}' {
            if chars.peek() == Some(&'[') {
                chars.next();
                while let Some(&nc) = chars.peek() {
                    chars.next();
                    if nc.is_ascii_alphabetic() {
                        break;
                    }
                }
            } else {
                chars.next();
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Split text on both `\r` and `\n`, strip ANSI, trim, drop empties.
pub fn split_cr_lf_lines(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    for chunk in input.split(|c| c == '\r' || c == '\n') {
        let cleaned = strip_ansi_codes(chunk);
        let trimmed = cleaned.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out
}

/// Path of the rolling log file for an HQ engine directory.
pub fn hq_log_path(dir: &Path) -> PathBuf {
    dir.join("last_run.log")
}

fn pump_hq_stream<R: std::io::Read + Send + 'static>(
    reader: R,
    lines: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    progress: std::sync::mpsc::Sender<String>,
    log: std::sync::Arc<std::sync::Mutex<Option<std::fs::File>>>,
    tag: &str,
) {
    use std::io::Write;
    let mut r = reader;
    let mut buf = Vec::<u8>::new();
    let mut tmp = [0u8; 4096];
    loop {
        match r.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                while let Some(pos) = buf.iter().position(|&b| b == b'\r' || b == b'\n') {
                    let chunk_bytes = buf[..pos].to_vec();
                    buf.drain(..=pos);
                    let text = String::from_utf8_lossy(&chunk_bytes);
                    let cleaned = strip_ansi_codes(&text);
                    let trimmed = cleaned.trim().to_string();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(mut v) = lines.lock() {
                        v.push(trimmed.clone());
                    }
                    let _ = progress.send(trimmed.clone());
                    if let Ok(mut guard) = log.lock() {
                        if let Some(f) = guard.as_mut() {
                            let _ = writeln!(f, "[{}] {}", tag, trimmed);
                            let _ = f.flush();
                        }
                    }
                }
            }
            Err(_) => break,
        }
    }
    if !buf.is_empty() {
        let text = String::from_utf8_lossy(&buf);
        let cleaned = strip_ansi_codes(&text);
        let trimmed = cleaned.trim().to_string();
        if !trimmed.is_empty() {
            if let Ok(mut v) = lines.lock() {
                v.push(trimmed.clone());
            }
            let _ = progress.send(trimmed.clone());
            if let Ok(mut guard) = log.lock() {
                if let Some(f) = guard.as_mut() {
                    let _ = writeln!(f, "[{}] {}", tag, trimmed);
                    let _ = f.flush();
                }
            }
        }
    }
}

pub fn uninstall_hq_engine(dir: &Path) -> std::io::Result<()> {
    for sub in ["repo", ".venv", "models"] {
        let path = dir.join(sub);
        if path.exists() {
            fs::remove_dir_all(&path)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn params(vram: u64, is_video: bool, model: HqModel) -> HqCommandParams {
        HqCommandParams {
            python: PathBuf::from("python.exe"),
            script: PathBuf::from("repo/inference_cli.py"),
            model_dir: PathBuf::from("models"),
            input: PathBuf::from("images (1).jpg"),
            output: PathBuf::from("out dir/result.png"),
            model,
            vram_mb: vram,
            is_video,
            video_frames: None,
            target_resolution: 1080,
        }
    }

    #[test]
    fn args_image_q8_low_vram() {
        let a = build_hq_args(&params(8 * 1024, false, HqModel::Q8));
        assert!(a.contains(&"--dit_model".to_string()));
        assert!(a.contains(&"seedvr2_ema_3b-Q8_0.gguf".to_string()));
        assert!(a.contains(&"--batch_size".to_string()));
        // image batch size 1 follows --batch_size
        let idx = a.iter().position(|x| x == "--batch_size").unwrap();
        assert_eq!(a[idx + 1], "1");
        assert!(a.contains(&"--swap_io_components".to_string()));
        assert!(a.contains(&"--vae_encode_tiled".to_string()));
    }

    #[test]
    fn args_video_q4_high_vram() {
        let a = build_hq_args(&params(24 * 1024, true, HqModel::Q4));
        let idx = a.iter().position(|x| x == "--batch_size").unwrap();
        assert_eq!(a[idx + 1], "5");
        assert!(a.contains(&"seedvr2_ema_3b-Q4_K_M.gguf".to_string()));
        assert!(!a.contains(&"--swap_io_components".to_string()));
    }

    #[test]
    fn detect_status_empty() {
        let dir = std::env::temp_dir().join("pixlift_hq_empty_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert!(matches!(detect_hq_status(&dir), HqStatus::MissingVenv));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ready_q8_rejects_q4_selection() {
        let dir = std::env::temp_dir().join("pixlift_hq_ready_q8_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join(".venv").join("Scripts")).unwrap();
        fs::create_dir_all(dir.join("repo")).unwrap();
        fs::create_dir_all(dir.join("models")).unwrap();
        fs::write(dir.join(".venv").join("Scripts").join("python.exe"), b"").unwrap();
        fs::write(dir.join("repo").join("inference_cli.py"), b"").unwrap();
        fs::write(dir.join("models").join("ema_vae_fp16.safetensors"), b"").unwrap();
        fs::write(dir.join("models").join(HqModel::Q8.filename()), b"").unwrap();
        assert!(matches!(detect_hq_status(&dir), HqStatus::Ready(HqModel::Q8)));
        assert!(hq_model_installed(&dir, HqModel::Q8));
        assert!(!hq_model_installed(&dir, HqModel::Q4));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_progress_no_panic() {
        assert_eq!(parse_progress_line("  some line  "), None);
        assert_eq!(parse_progress_line(""), None);
    }

    #[test]
    fn parse_progress_phase_ordering() {
        let enc = parse_progress_line("Encoding batch 18/18").unwrap();
        let up = parse_progress_line("Upscaling batch 1/18").unwrap();
        let dec1 = parse_progress_line("Decoding batch 1/18").unwrap();
        let dec18 = parse_progress_line("Decoding batch 18/18").unwrap();
        assert!(enc < up, "enc {} up {}", enc, up);
        assert!(up < dec1, "up {} dec1 {}", up, dec1);
        assert!(dec1 < dec18, "dec1 {} dec18 {}", dec1, dec18);
        assert!(dec18 <= 1.0);
        assert!((enc - 0.18).abs() < 1e-6);
        assert!((up - 0.19).abs() < 1e-2);
        assert!((dec1 - 0.32).abs() < 1e-2);
        assert!((dec18 - 0.98).abs() < 1e-6);
    }

    #[test]
    fn parse_real_inference_cli_progress_lines() {
        // Real lines from last_run.log (inference_cli.py commit f736211).
        let enc = parse_progress_line("[20:02:46.896] 🎨 Encoding batch 1/21").unwrap();
        assert!((enc - (0.02 + 1.0 / 21.0 * 0.16)).abs() < 1e-9);
        let up = parse_progress_line("[20:13:48.471] 🎬 Upscaling batch 4/21").unwrap();
        assert!((up - (0.18 + 4.0 / 21.0 * 0.10)).abs() < 1e-9);
        let post = parse_progress_line("[22:13:31.511] 📹 Post-processing batch 8/21").unwrap();
        assert!((post - (0.98 + 8.0 / 21.0 * 0.02)).abs() < 1e-9);
        // tqdm bar lines (stderr) use percentage.
        let tq = parse_progress_line("EulerSampler:  50%|#####     | 1/2 [00:10<00:10, 10.0s/it]").unwrap();
        assert!((tq - 0.5).abs() < 1e-9);
        let tq100 = parse_progress_line("EulerSampler: 100%|##########| 1/1 [00:20<00:00, 20.69s/it]").unwrap();
        assert!((tq100 - 1.0).abs() < 1e-9);
        // Chunk lines.
        let chunk = parse_progress_line("chunk 2/5").unwrap();
        assert!((chunk - (0.28 + 2.0 / 5.0 * 0.70)).abs() < 1e-9);
        // Non-progress lines return None.
        assert_eq!(parse_progress_line("Loading model..."), None);
        assert_eq!(parse_progress_line("[20:02:46.181] 🎬   Batch size: 5, Seed: 42, Channels: RGB"), None);
    }

    #[test]
    fn hq_log_path_matches_run_hq_job_and_handles_spaces() {
        let dir = std::path::PathBuf::from("C:\\Users\\Some User\\AppData\\Local\\PixLift\\hq engine");
        let log = hq_log_path(&dir);
        assert_eq!(log, dir.join("last_run.log"));
        assert!(log.to_string_lossy().contains("hq engine"));
        // run_hq_job writes to model_dir.parent()/last_run.log; model_dir is hq_dir/models.
        let model_dir = dir.join("models");
        let write_path = model_dir.parent().unwrap().join("last_run.log");
        assert_eq!(log, write_path);
    }

    #[test]
    fn split_cr_lf_handles_tqdm_and_ansi() {
        let input = "Loading model...\r\u{001b}[32mBatch 1/10\u{001b}[0m\r\n50%|####|\rDone";
        let lines = split_cr_lf_lines(input);
        assert_eq!(lines, vec!["Loading model...", "Batch 1/10", "50%|####|", "Done"]);
    }
}
pub const CREATE_NO_WINDOW: u32 = 0x08000000;

#[cfg(windows)]
fn creation_flags(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

pub fn kill_tree(pid: u32) {
    let mut cmd = Command::new("taskkill");
    cmd.args(["/T", "/F", "/PID", &pid.to_string()]);
    #[cfg(windows)]
    creation_flags(&mut cmd);
    let _ = cmd.output();
}

pub fn run_hq_job(
    params: HqCommandParams,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    progress: std::sync::mpsc::Sender<String>,
) -> Result<PathBuf, String> {
    use std::process::Stdio;
    use std::sync::atomic::Ordering;

    // Rolling log file: truncate/create immediately at job start so Open Log
    // works even before the first output line. Create parent dirs if missing.
    let log_dir = params
        .model_dir
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    let _ = std::fs::create_dir_all(&log_dir);
    let log_path = log_dir.join("last_run.log");
    let log_file = std::fs::File::create(&log_path).ok();
    let log_shared = std::sync::Arc::new(std::sync::Mutex::new(log_file));

    let mut cmd = build_hq_command(&params);
    #[cfg(windows)]
    creation_flags(&mut cmd);
    cmd.env("PYTHONUTF8", "1");
    cmd.env("PYTHONUNBUFFERED", "1");
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| e.to_string())?;
    let pid = child.id();

    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();

    let stdout_lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let stderr_lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let so = stdout_lines.clone();
    let se = stderr_lines.clone();

    let tx1 = progress.clone();
    let log1 = log_shared.clone();
    let t1 = std::thread::spawn(move || {
        pump_hq_stream(stdout, so, tx1, log1, "stdout");
    });
    let tx2 = progress.clone();
    let log2 = log_shared.clone();
    let t2 = std::thread::spawn(move || {
        pump_hq_stream(stderr, se, tx2, log2, "stderr");
    });

    loop {
        if cancel.load(Ordering::Relaxed) {
            kill_tree(pid);
            let _ = child.wait();
            let _ = t1.join();
            let _ = t2.join();
            return Err("Cancelled".to_string());
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                let _ = t1.join();
                let _ = t2.join();
                let stdout_tail = {
                    let v = stdout_lines.lock().unwrap();
                    let start = v.len().saturating_sub(30);
                    v[start..].join("\n")
                };
                let stderr_tail = {
                    let v = stderr_lines.lock().unwrap();
                    let start = v.len().saturating_sub(30);
                    v[start..].join("\n")
                };
                let cmd_summary = build_hq_args(&params).join(" ");
                if !status.success() {
                    return Err(format!(
                        "HQ engine exited with status {} (exit code: {}).\nCommand: {}\n--- stdout (tail) ---\n{}\n--- stderr (tail) ---\n{}",
                        status,
                        status.code().unwrap_or(-1),
                        cmd_summary,
                        stdout_tail,
                        stderr_tail
                    ));
                }
                if !params.output.is_file() {
                    return Err(format!(
                        "HQ engine finished but output file was not created: {}.\nCommand: {}\n--- stdout (tail) ---\n{}\n--- stderr (tail) ---\n{}",
                        params.output.display(),
                        cmd_summary,
                        stdout_tail,
                        stderr_tail
                    ));
                }
                if params.is_video {
                    let _ = remux_audio(&params.input, &params.output);
                }
                return Ok(params.output.clone());
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(50)),
            Err(e) => {
                kill_tree(pid);
                return Err(e.to_string());
            }
        }
    }
}

pub fn remux_audio(input_video: &Path, video_no_audio: &Path) -> Result<(), String> {
    let tools = crate::video::resolve_tools().map_err(|e| e.to_string())?;
    let tmp = video_no_audio.with_file_name(format!(
        "{}.audio_tmp.mp4",
        video_no_audio.file_stem().unwrap_or_default().to_string_lossy()
    ));
    let mut cmd = crate::video::hidden_command(&tools.ffmpeg);
    cmd.args(["-y", "-i"])
        .arg(video_no_audio)
        .args(["-i"])
        .arg(input_video)
        .args(["-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k"]);
    #[cfg(windows)]
    creation_flags(&mut cmd);
    cmd.arg(&tmp);
    let status = cmd.status().map_err(|e| e.to_string())?;
    if status.success() && tmp.is_file() {
        let _ = std::fs::remove_file(video_no_audio);
        std::fs::rename(&tmp, video_no_audio).map_err(|e| e.to_string())?;
        Ok(())
    } else {
        let _ = std::fs::remove_file(&tmp);
        Err("audio remux failed".to_string())
    }
}

pub fn run_hq_installer(
    script_path: &Path,
    install_dir: &Path,
    model: HqModel,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    progress: std::sync::mpsc::Sender<String>,
) -> Result<(), String> {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    use std::sync::atomic::Ordering;

    let model_arg = if model == HqModel::Q8 { "q8" } else { "q4" };
    let mut cmd = Command::new("powershell.exe");
    cmd.args([
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
    ])
    .arg(script_path)
    .arg("-InstallDir")
    .arg(install_dir)
    .arg("-Model")
    .arg(model_arg);
    #[cfg(windows)]
    creation_flags(&mut cmd);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| e.to_string())?;
    let pid = child.id();
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();

    let tx1 = progress.clone();
    let t1 = std::thread::spawn(move || {
        let r = BufReader::new(stdout);
        for line in r.lines().flatten() {
            let _ = tx1.send(line);
        }
    });
    let tx2 = progress.clone();
    let t2 = std::thread::spawn(move || {
        let r = BufReader::new(stderr);
        for line in r.lines().flatten() {
            let _ = tx2.send(line);
        }
    });

    loop {
        if cancel.load(Ordering::Relaxed) {
            kill_tree(pid);
            let _ = child.wait();
            let _ = t1.join();
            let _ = t2.join();
            return Err("Cancelled".to_string());
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                let _ = t1.join();
                let _ = t2.join();
                if status.success() {
                    return Ok(());
                }
                return Err(format!("installer exited with status {}", status));
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(100)),
            Err(e) => {
                kill_tree(pid);
                return Err(e.to_string());
            }
        }
    }
}

#[cfg(test)]
mod sha_tests {
    use super::*;
    #[test]
    fn real_lfs_hashes() {
        assert_eq!(VAE_SHA256, "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1");
        assert_eq!(GGUF_Q8_SHA256, "be0d60083a2051a265eb4b77f28edf494e6db67ffc250216f32b72292e5cbd96");
        assert_eq!(GGUF_Q4_SHA256, "e665e3909de1a8c88a69c609bca9d43ff5a134647face2ce4497640cc3597f0e");
        assert_eq!(VAE_SHA256.len(), 64);
    }
}
