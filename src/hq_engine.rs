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

pub fn detect_python312() -> Option<String> {
    for candidate in ["py -3.12", "python", "python3"] {
        let mut parts = candidate.split_whitespace();
        let prog = parts.next()?;
        let mut cmd = Command::new(prog);
        for a in parts {
            cmd.arg(a);
        }
        cmd.arg("-c").arg("import sys; print(sys.version_info.major, sys.version_info.minor)");
        if let Ok(out) = cmd.output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                let mut it = s.split_whitespace();
                if let (Some(maj), Some(min)) = (it.next(), it.next()) {
                    if maj == "3" && min.parse::<u32>().unwrap_or(0) >= 12 {
                        return Some(candidate.to_string());
                    }
                }
            }
        }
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

pub fn parse_progress_line(line: &str) -> String {
    line.trim().to_string()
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
    fn parse_progress_no_panic() {
        let _ = parse_progress_line("  some line  ");
        let _ = parse_progress_line("");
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
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    use std::sync::atomic::Ordering;

    let mut cmd = build_hq_command(&params);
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
            let _ = tx1.send(parse_progress_line(&line));
        }
    });
    let tx2 = progress.clone();
    let t2 = std::thread::spawn(move || {
        let r = BufReader::new(stderr);
        for line in r.lines().flatten() {
            let _ = tx2.send(parse_progress_line(&line));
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
                    if params.is_video {
                        let _ = remux_audio(&params.input, &params.output);
                    }
                    return Ok(params.output.clone());
                }
                return Err(format!("HQ engine exited with status {}", status));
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
