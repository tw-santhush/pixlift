use pixlift::{downloader, gpu, upscaler, video};

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anyhow::{Context, Result};
use upscaler::Device;
use video::{ResolvedEncoder, VideoEncoder};

const USAGE: &str = "\
PixLift - fast native image and video upscaling with Real-ESRGAN ONNX models

USAGE:
  pixlift                     Open the desktop app (GUI)
  pixlift list-gpus [--json]
  pixlift check-ffmpeg
  pixlift upscale --input <path> --output <path> --model <onnx_path>
                  [--scale 2|4] [--tile 0|256] [--overlap 16] [--gpu <id|auto|cpu>]
                  [--strength 0..100] [--grain 0..12]
  pixlift upscale-video --input <path> --output <path> --model <onnx_path>
                  [--scale 2|4] [--tile 0|256] [--overlap 16] [--gpu <id|auto|cpu>]
                  [--encoder auto|nvenc|hevc|x264] [--crf 18]
                  [--strength 0..100] [--grain 0..12]
  pixlift models
  pixlift download-model <model-id>
  pixlift install-ffmpeg
  pixlift bench-video --input <path> --model <onnx_path>
                  [--frames 10] [--scale 2|4] [--tile 0|256|512] [--overlap 16]
                  [--gpu <id|auto|cpu>]
  pixlift help

COMMANDS:
  (no arguments) Open the desktop GUI
  list-gpus     List DXGI adapters and mark the recommended dedicated GPU
                (add --json for machine-readable output)
  check-ffmpeg  Show the resolved ffmpeg/ffprobe paths and versions, and
                whether the H.264 and HEVC NVENC self-tests pass
  upscale       Upscale one image with a Real-ESRGAN 4x ONNX model
  upscale-video Stream upscale a video (zero temp PNG files) and encode it
  bench-video   Print per-stage ms/frame (decode, pack, infer, unpack, resize,
                write) for upscaling video frames; encodes nothing
  help          Show this help

OPTIONS for upscale:
  --input <path>     Input image (png, jpeg, webp, bmp, tiff)
  --output <path>    Output image path
  --model <onnx>     Path to the Real-ESRGAN .onnx model
  --scale <2|4>      Output scale factor (default: 4)
  --tile <pixels>    Model tile size (default: 256). 0 = Whole Frame
  --overlap <pixels> Tile overlap margin (default: 16)
  --gpu <id|auto|cpu> GPU adapter id from list-gpus, auto, or cpu (default: auto)

OPTIONS for upscale-video:
  --input <path>     Input video (mp4, mkv, mov, webm, avi)
  --output <path>    Output video path (.mp4, .mkv, or .mov)
  --model <onnx>     Path to the Real-ESRGAN .onnx model
  --scale <2|4>      Output scale factor (default: 4)
  --tile <pixels>    Model tile size (default: 256). 0 = Whole Frame
  --overlap <pixels> Tile overlap margin (default: 16)
  --gpu <id|auto|cpu> GPU adapter id from list-gpus, auto, or cpu (default: auto)
  --encoder <auto|nvenc|hevc|x264>
                    Video encoder. Aliases: h264_nvenc, hevc_nvenc
                    (default: auto; outputs over 4096 px use hevc_nvenc
                    when available, otherwise libx264)
  --crf <0..51>      Quality: lower is better (default: 18)

OPTIONS for bench-video:
  --input <path>     Input video (mp4, mkv, mov, webm, avi)
  --model <onnx>     Path to the Real-ESRGAN .onnx model
  --frames <n>       Number of frames to time (default: 10)
  --scale <2|4>      Output scale factor (default: 2)
  --tile <pixels>    Model tile size (default: 0 = Whole Frame). 0 = Whole
                     Frame (one DirectML call per frame)
  --overlap <pixels> Tile overlap margin (default: 16)
  --gpu <id|auto|cpu> GPU adapter id from list-gpus, auto, or cpu (default: auto)
";

enum Command {
    Help,
    ListGpus { json: bool },
    CheckFfmpeg,
    Models,
    DownloadModel { name: String },
    InstallFfmpeg,
    Upscale(UpscaleArgs),
    UpscaleVideo(VideoArgs),
    BenchVideo(BenchArgs),
    HqStatus,
    TestSfx,
}

struct UpscaleArgs {
    input: PathBuf,
    output: PathBuf,
    model: Option<PathBuf>,
    scale: u32,
    tile: usize,
    overlap: usize,
    gpu: Device,
    strength: u32,
    grain: u32,
    engine: String,
    hq_model: String,
}

struct VideoArgs {
    input: PathBuf,
    output: PathBuf,
    model: Option<PathBuf>,
    scale: u32,
    tile: usize,
    overlap: usize,
    gpu: Device,
    encoder: VideoEncoder,
    crf: u32,
    strength: u32,
    grain: u32,
    engine: String,
    hq_model: String,
}

struct BenchArgs {
    input: PathBuf,
    model: PathBuf,
    frames: u64,
    scale: u32,
    tile: usize,
    overlap: usize,
    gpu: Device,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let command = match parse_args(&args) {
        Ok(command) => command,
        Err(message) => {
            eprintln!("Error: {message}\n");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };

    let result = match command {
        Command::Help => {
            print!("{USAGE}");
            Ok(())
        }
        Command::ListGpus { json } => run_list_gpus(json),
        Command::CheckFfmpeg => run_check_ffmpeg(),
        Command::Models => run_models(),
        Command::DownloadModel { name } => run_download_model(&name),
        Command::InstallFfmpeg => run_install_ffmpeg(),
        Command::Upscale(args) => run_upscale(args),
        Command::UpscaleVideo(args) => run_upscale_video(args),
        Command::BenchVideo(args) => run_bench_video(args),
        Command::HqStatus => run_hq_status(),
        Command::TestSfx => run_test_sfx(),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Error: {error:#}");
            ExitCode::from(1)
        }
    }
}

fn parse_args(args: &[String]) -> std::result::Result<Command, String> {
    let Some(first) = args.first() else {
        return Err("No command given.".to_string());
    };
    match first.as_str() {
        "help" | "-h" | "--help" => Ok(Command::Help),
        "list-gpus" => match args.get(1).map(String::as_str) {
            None => Ok(Command::ListGpus { json: false }),
            Some("--json") if args.len() == 2 => Ok(Command::ListGpus { json: true }),
            Some(other) => Err(format!("Unexpected argument for list-gpus: {other}")),
        },
        "check-ffmpeg" => match args.get(1) {
            None => Ok(Command::CheckFfmpeg),
            Some(other) => Err(format!("Unexpected argument for check-ffmpeg: {other}")),
        },
        "models" => {
            if args.len() != 1 {
                return Err(format!("Unexpected argument for models: {:?}", &args[1..]));
            }
            Ok(Command::Models)
        }
        "download-model" => {
            if args.len() != 2 {
                return Err("Usage: pixlift-cli download-model <model-id> (run `pixlift-cli models` for the list)".to_string());
            }
            Ok(Command::DownloadModel { name: args[1].clone() })
        }
        "install-ffmpeg" => {
            if args.len() != 1 {
                return Err(format!("Unexpected argument for install-ffmpeg: {:?}", &args[1..]));
            }
            Ok(Command::InstallFfmpeg)
        }
        "upscale" => parse_upscale_args(&args[1..]).map(Command::Upscale),
        "upscale-video" => parse_video_args(&args[1..]).map(Command::UpscaleVideo),
        "bench-video" => parse_bench_args(&args[1..]).map(Command::BenchVideo),
        "hq-status" => Ok(Command::HqStatus),
        "test-sfx" => Ok(Command::TestSfx),
        other => Err(format!("Unknown command: {other}")),
    }
}

fn parse_upscale_args(args: &[String]) -> std::result::Result<UpscaleArgs, String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut model: Option<PathBuf> = None;
    let mut scale: u32 = 4;
    let mut tile: usize = 256;
    let mut overlap: usize = 16;
    let mut gpu: Device = Device::Auto;
    let mut strength: u32 = 100;
    let mut grain: u32 = 0;
    let mut engine: String = "fast".to_string();
    let mut hq_model: String = "q8".to_string();

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "-h" || arg == "--help" {
            return Err("Use `pixlift help` to see usage.".to_string());
        }

        // Support both `--flag value` and `--flag=value`.
        let (flag, inline_value) = match arg.split_once('=') {
            Some((flag, value)) => (flag, Some(value.to_string())),
            None => (arg.as_str(), None),
        };
        let takes_value = matches!(
            flag,
            "--input"
                | "--output"
                | "--model"
                | "--scale"
                | "--tile"
                | "--overlap"
                | "--gpu"
                | "--strength"
                | "--grain"
                | "--engine"
                | "--hq-model"
        );
        if !takes_value {
            return Err(format!("Unknown argument: {arg}"));
        }

        let value = match inline_value {
            Some(value) => value,
            None => {
                i += 1;
                match args.get(i) {
                    Some(value) => value.clone(),
                    None => return Err(format!("Option {flag} needs a value")),
                }
            }
        };

        match flag {
            "--input" => input = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--model" => model = Some(PathBuf::from(value)),
            "--scale" => {
                scale = value
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid --scale value: {value} (expected 2 or 4)"))?;
                if scale != 2 && scale != 4 {
                    return Err(format!("Invalid --scale value: {value} (expected 2 or 4)"));
                }
            }
            "--tile" => {
                tile = value
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --tile value: {value} (expected 0 for Whole Frame or a positive integer)"))?;
            }
            "--overlap" => {
                overlap = value
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --overlap value: {value} (expected a non-negative integer)"))?;
            }
            "--gpu" => {
                gpu = match value.as_str() {
                    "auto" => Device::Auto,
                    "cpu" => Device::Cpu,
                    other => match other.parse::<i32>() {
                        Ok(id) if id >= 0 => Device::DirectMl(id),
                        _ => {
                            return Err(format!(
                                "Invalid --gpu value: {other} (expected a GPU id from list-gpus, auto, or cpu)"
                            ))
                        }
                    },
                };
            }
            "--strength" => {
                strength = value
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid --strength value: {value} (expected 0..100)"))?;
                if strength > 100 {
                    return Err(format!("Invalid --strength value: {value} (expected 0..100)"));
                }
            }
            "--grain" => {
                grain = value
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid --grain value: {value} (expected 0..12)"))?;
                if grain > 12 {
                    return Err(format!("Invalid --grain value: {value} (expected 0..12)"));
                }
            }
            "--engine" => {
                if value != "fast" && value != "hq" {
                    return Err(format!("Invalid --engine value: {value} (expected fast or hq)"));
                }
                engine = value;
            }
            "--hq-model" => {
                if value != "q8" && value != "q4" {
                    return Err(format!("Invalid --hq-model value: {value} (expected q8 or q4)"));
                }
                hq_model = value;
            }
            _ => unreachable!("flag list and match arms are kept in sync"),
        }
        i += 1;
    }

    if tile != 0 && overlap * 2 >= tile {
        return Err(format!(
            "--overlap ({overlap}) must be less than half of --tile ({tile})"
        ));
    }

    let input = input.ok_or_else(|| "Missing required option --input".to_string())?;
    let output = output.ok_or_else(|| "Missing required option --output".to_string())?;
    if engine == "fast" && model.is_none() {
        return Err("Missing required option --model".to_string());
    }

    Ok(UpscaleArgs {
        input,
        output,
        model,
        scale,
        tile,
        overlap,
        gpu,
        strength,
        grain,
        engine,
        hq_model,
    })
}

fn parse_video_args(args: &[String]) -> std::result::Result<VideoArgs, String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut model: Option<PathBuf> = None;
    let mut scale: u32 = 4;
    let mut tile: usize = 256;
    let mut overlap: usize = 16;
    let mut gpu: Device = Device::Auto;
    let mut encoder: VideoEncoder = VideoEncoder::Auto;
    let mut crf: u32 = 18;
    let mut strength: u32 = 100;
    let mut grain: u32 = 0;
    let mut engine: String = "fast".to_string();
    let mut hq_model: String = "q8".to_string();

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "-h" || arg == "--help" {
            return Err("Use `pixlift help` to see usage.".to_string());
        }

        // Support both `--flag value` and `--flag=value`.
        let (flag, inline_value) = match arg.split_once('=') {
            Some((flag, value)) => (flag, Some(value.to_string())),
            None => (arg.as_str(), None),
        };
        let takes_value = matches!(
            flag,
            "--input"
                | "--output"
                | "--model"
                | "--scale"
                | "--tile"
                | "--overlap"
                | "--gpu"
                | "--encoder"
                | "--crf"
                | "--strength"
                | "--grain"
                | "--engine"
                | "--hq-model"
        );
        if !takes_value {
            return Err(format!("Unknown argument: {arg}"));
        }

        let value = match inline_value {
            Some(value) => value,
            None => {
                i += 1;
                match args.get(i) {
                    Some(value) => value.clone(),
                    None => return Err(format!("Option {flag} needs a value")),
                }
            }
        };

        match flag {
            "--input" => input = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--model" => model = Some(PathBuf::from(value)),
            "--scale" => {
                scale = value
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid --scale value: {value} (expected 2 or 4)"))?;
                if scale != 2 && scale != 4 {
                    return Err(format!("Invalid --scale value: {value} (expected 2 or 4)"));
                }
            }
            "--tile" => {
                tile = value
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --tile value: {value} (expected 0 for Whole Frame or a positive integer)"))?;
            }
            "--overlap" => {
                overlap = value
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --overlap value: {value} (expected a non-negative integer)"))?;
            }
            "--gpu" => {
                gpu = match value.as_str() {
                    "auto" => Device::Auto,
                    "cpu" => Device::Cpu,
                    other => match other.parse::<i32>() {
                        Ok(id) if id >= 0 => Device::DirectMl(id),
                        _ => {
                            return Err(format!(
                                "Invalid --gpu value: {other} (expected a GPU id from list-gpus, auto, or cpu)"
                            ))
                        }
                    },
                };
            }
            "--encoder" => {
                encoder = match value.to_ascii_lowercase().as_str() {
                    "auto" => VideoEncoder::Auto,
                    "nvenc" | "h264_nvenc" => VideoEncoder::Nvenc,
                    "hevc" | "hevc_nvenc" => VideoEncoder::HevcNvenc,
                    "x264" => VideoEncoder::X264,
                    other => {
                        return Err(format!(
                            "Invalid --encoder value: {other} (expected auto, nvenc, hevc, or x264)"
                        ))
                    }
                };
            }
            "--crf" => {
                crf = value
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid --crf value: {value} (expected 0..51)"))?;
                if crf > 51 {
                    return Err(format!("Invalid --crf value: {value} (expected 0..51)"));
                }
            }
            "--strength" => {
                strength = value
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid --strength value: {value} (expected 0..100)"))?;
                if strength > 100 {
                    return Err(format!("Invalid --strength value: {value} (expected 0..100)"));
                }
            }
            "--grain" => {
                grain = value
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid --grain value: {value} (expected 0..12)"))?;
                if grain > 12 {
                    return Err(format!("Invalid --grain value: {value} (expected 0..12)"));
                }
            }
            "--engine" => {
                if value != "fast" && value != "hq" {
                    return Err(format!("Invalid --engine value: {value} (expected fast or hq)"));
                }
                engine = value;
            }
            "--hq-model" => {
                if value != "q8" && value != "q4" {
                    return Err(format!("Invalid --hq-model value: {value} (expected q8 or q4)"));
                }
                hq_model = value;
            }
            _ => unreachable!("flag list and match arms are kept in sync"),
        }
        i += 1;
    }

    if tile != 0 && overlap * 2 >= tile {
        return Err(format!(
            "--overlap ({overlap}) must be less than half of --tile ({tile})"
        ));
    }

    let input = input.ok_or_else(|| "Missing required option --input".to_string())?;
    let output = output.ok_or_else(|| "Missing required option --output".to_string())?;
    if engine == "fast" && model.is_none() {
        return Err("Missing required option --model".to_string());
    }

    Ok(VideoArgs {
        input,
        output,
        model,
        scale,
        tile,
        overlap,
        gpu,
        encoder,
        crf,
        strength,
        grain,
        engine,
        hq_model,
    })
}

fn parse_bench_args(args: &[String]) -> std::result::Result<BenchArgs, String> {
    let mut input: Option<PathBuf> = None;
    let mut model: Option<PathBuf> = None;
    let mut frames: u64 = 10;
    let mut scale: u32 = 2;
    let mut tile: usize = 0;
    let mut overlap: usize = 16;
    let mut gpu: Device = Device::Auto;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "-h" || arg == "--help" {
            return Err("Use `pixlift help` to see usage.".to_string());
        }

        // Support both `--flag value` and `--flag=value`.
        let (flag, inline_value) = match arg.split_once('=') {
            Some((flag, value)) => (flag, Some(value.to_string())),
            None => (arg.as_str(), None),
        };
        let takes_value = matches!(
            flag,
            "--input" | "--model" | "--frames" | "--scale" | "--tile" | "--overlap" | "--gpu"
        );
        if !takes_value {
            return Err(format!("Unknown argument: {arg}"));
        }

        let value = match inline_value {
            Some(value) => value,
            None => {
                i += 1;
                match args.get(i) {
                    Some(value) => value.clone(),
                    None => return Err(format!("Option {flag} needs a value")),
                }
            }
        };

        match flag {
            "--input" => input = Some(PathBuf::from(value)),
            "--model" => model = Some(PathBuf::from(value)),
            "--frames" => {
                frames = value
                    .parse::<u64>()
                    .map_err(|_| format!("Invalid --frames value: {value} (expected a positive integer)"))?;
                if frames == 0 {
                    return Err("--frames must be at least 1".to_string());
                }
            }
            "--scale" => {
                scale = value
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid --scale value: {value} (expected 2 or 4)"))?;
                if scale != 2 && scale != 4 {
                    return Err(format!("Invalid --scale value: {value} (expected 2 or 4)"));
                }
            }
            "--tile" => {
                tile = value
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --tile value: {value} (expected 0 for Whole Frame or a positive integer)"))?;
            }
            "--overlap" => {
                overlap = value
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --overlap value: {value} (expected a non-negative integer)"))?;
            }
            "--gpu" => {
                gpu = match value.as_str() {
                    "auto" => Device::Auto,
                    "cpu" => Device::Cpu,
                    other => match other.parse::<i32>() {
                        Ok(id) if id >= 0 => Device::DirectMl(id),
                        _ => {
                            return Err(format!(
                                "Invalid --gpu value: {other} (expected a GPU id from list-gpus, auto, or cpu)"
                            ))
                        }
                    },
                };
            }
            _ => unreachable!("flag list and match arms are kept in sync"),
        }
        i += 1;
    }

    let input = input.ok_or_else(|| "Missing required option --input".to_string())?;
    let model = model.ok_or_else(|| "Missing required option --model".to_string())?;
    Ok(BenchArgs {
        input,
        model,
        frames,
        scale,
        tile,
        overlap,
        gpu,
    })
}

fn run_bench_video(args: BenchArgs) -> Result<()> {
    if !args.input.is_file() {
        return Err(anyhow::anyhow!(
            "Input video not found: {}",
            args.input.display()
        ));
    }
    let model = crate::downloader::resolve_model_arg(&args.model.to_string_lossy())
        .map_err(|e| anyhow::anyhow!(e))?;
    if !model.is_file() {
        return Err(anyhow::anyhow!(
            "Model file not found: {}",
            model.display()
        ));
    }
    // keep args.model consistent for downstream calls
    let mut args = args;
    args.model = model;
    let tools = video::resolve_tools().context("FFmpeg is required for video benchmarking")?;
    let info = video::probe_video(&tools, &args.input)?;
    let tile_label = if args.tile == 0 {
        "Whole Frame (no tiling)".to_string()
    } else {
        format!("{} px tiles", args.tile)
    };
    println!(
        "Benchmark: {} ({}x{} -> {}x{}, scale {}x, {}, {} frames, model {})",
        args.input.display(),
        info.width,
        info.height,
        info.width * args.scale,
        info.height * args.scale,
        args.scale,
        tile_label,
        args.frames,
        args.model.display()
    );
    let mut engine = upscaler::Engine::load(&args.model, args.gpu)?;
    println!("Device: {}", engine.device_label());
    let report = video::bench_video(
        &mut engine,
        &tools,
        &info,
        &args.input,
        args.scale,
        args.tile,
        args.overlap,
        args.frames,
    )?;
    println!("Frames timed: {}", report.frames);
    println!("  decode_ms      {:8.2}", report.decode_ms);
    println!("  pack_ms        {:8.2}", report.pack_ms);
    println!("  infer_ms       {:8.2}", report.infer_ms);
    println!("  unpack_ms      {:8.2}", report.unpack_ms);
    println!("  resize_ms      {:8.2}", report.resize_ms);
    println!("  write_ms       {:8.2}", report.write_ms);
    println!("  total_ms       {:8.2}", report.total_ms);
    println!("  effective_fps  {:8.2}", report.effective_fps);
    Ok(())
}

fn run_check_ffmpeg() -> Result<()> {
    let report = video::check_ffmpeg()?;
    println!("FFmpeg:  {}", report.tools.ffmpeg.display());
    println!("  {}", report.ffmpeg_version);
    println!("FFprobe: {}", report.tools.ffprobe.display());
    println!("  {}", report.ffprobe_version);
    if report.nvenc_ok {
        println!("H.264 NVENC: available (h264_nvenc self-test passed)");
    } else {
        println!("H.264 NVENC: unavailable (h264_nvenc self-test failed; Auto will use libx264)");
    }
    if report.hevc_nvenc_ok {
        println!("HEVC NVENC:  available (hevc_nvenc self-test passed)");
    } else {
        println!("HEVC NVENC:  unavailable (hevc_nvenc self-test failed; Auto will use libx264 for outputs over 4096 px)");
    }
    Ok(())
}

fn run_models() -> Result<()> {
    for entry in downloader::MODEL_CATALOG {
        let installed = downloader::is_model_installed(entry);
        println!(
            "{}  {}  {}  — {} ({})",
            if installed { "Installed" } else { "Missing   " },
            entry.id,
            entry.display_name,
            entry.best_for,
            entry.filename
        );
    }
    Ok(())
}

fn run_download_model(name: &str) -> Result<()> {
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let entry = downloader::MODEL_CATALOG
        .iter()
        .find(|e| e.id == name)
        .ok_or_else(|| anyhow::anyhow!("Unknown model id: {name}"))?;
    let result = downloader::download_model(entry, &cancel, |d, t| {
        match t {
            Some(total) if total > 0 => {
                let pct = d as f64 / total as f64 * 100.0;
                eprint!("\rDownloading {} ... {:.1}%", entry.filename, pct);
            }
            _ => {
                eprint!("\rDownloading {} ... {} bytes", entry.filename, d);
            }
        }
    });
    eprintln!();
    let result = match result {
        Ok(v) => v,
        Err(e) => return Err(anyhow::anyhow!("{e:?}")),
    };
    match result {
        downloader::DownloadOutcome::Completed(path) => {
            println!("Saved: {}", path.display());
            Ok(())
        }
        downloader::DownloadOutcome::Cancelled => {
            Err(anyhow::anyhow!("Download cancelled"))
        }
    }
}

fn run_install_ffmpeg() -> Result<()> {
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let result = downloader::install_ffmpeg(&cancel, |d, t| {
        match t {
            Some(total) if total > 0 => {
                let pct = d as f64 / total as f64 * 100.0;
                eprint!("\rDownloading FFmpeg ... {:.1}%", pct);
            }
            _ => {
                eprint!("\rDownloading FFmpeg ... {} bytes", d);
            }
        }
    });
    eprintln!();
    let dir = match result {
        Ok(v) => v,
        Err(e) => return Err(anyhow::anyhow!("{e:?}")),
    };
    println!("FFmpeg installed to: {}", dir.display());
    Ok(())
}

fn run_list_gpus(json: bool) -> Result<()> {
    let gpus = gpu::enumerate_gpus().context("Failed to enumerate DXGI adapters")?;
    let recommended = gpu::recommended_gpu(&gpus);

    if json {
        let out = serde_json::json!({
            "gpus": gpus,
            "recommended_device_id": recommended.map(|r| r.device_id),
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    if gpus.is_empty() {
        println!("No DXGI adapters found.");
        return Ok(());
    }

    println!(
        "{:<4} {:<44} {:>10}  {:<8} {}",
        "ID", "NAME", "VRAM (MB)", "SOFTWARE", "RECOMMENDED"
    );
    for adapter in &gpus {
        let is_recommended = recommended
            .map(|r| r.device_id == adapter.device_id)
            .unwrap_or(false);
        println!(
            "{:<4} {:<44} {:>10}  {:<8} {}",
            adapter.device_id,
            truncate(&adapter.name, 44),
            adapter.dedicated_vram_mb,
            if adapter.is_software { "yes" } else { "no" },
            if is_recommended { "* yes" } else { "" }
        );
    }
    if let Some(rec) = recommended {
        println!(
            "\nRecommended: device {} - {} ({} MB VRAM)",
            rec.device_id, rec.name, rec.dedicated_vram_mb
        );
    }
    Ok(())
}

fn truncate(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_string()
    } else {
        let mut out: String = text.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

fn run_upscale(args: UpscaleArgs) -> Result<()> {
    let started = Instant::now();

    if args.engine == "hq" {
        let hq_model = match args.hq_model.as_str() {
            "q4" => pixlift::hq_engine::HqModel::Q4,
            _ => pixlift::hq_engine::HqModel::Q8,
        };
        let dir = pixlift::hq_engine::default_hq_dir();
        if !pixlift::hq_engine::hq_model_installed(&dir, hq_model) {
            return Err(anyhow::anyhow!(
                "HQ model {} is not installed. Run `pixlift hq-status` for details.",
                hq_model.label()
            ));
        }
        if !args.input.is_file() {
            return Err(anyhow::anyhow!("Input image not found: {}", args.input.display()));
        }
        let img = image::open(&args.input).with_context(|| format!("Failed to open input image {}", args.input.display()))?;
        let target = (img.height() as u32).saturating_mul(args.scale).max(720);
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let params = pixlift::hq_engine::HqCommandParams {
            python: dir.join(".venv").join("Scripts").join("python.exe"),
            script: dir.join("repo").join("inference_cli.py"),
            model_dir: dir.join("models"),
            input: args.input.clone(),
            output: args.output.clone(),
            model: hq_model,
            vram_mb: 8192,
            is_video: false,
            video_frames: None,
            target_resolution: target,
        };
        let handle = std::thread::spawn(move || {
            pixlift::hq_engine::run_hq_job(params, cancel.clone(), tx)
        });
        while let Ok(line) = rx.recv() {
            if !line.trim().is_empty() {
                println!("{}", line);
            }
        }
        let res = handle.join().unwrap();
        let out = res.map_err(|e| anyhow::anyhow!("{}", e))?;
        println!("Output: {}", out.display());
        println!("Done in {:.2}s", started.elapsed().as_secs_f64());
        return Ok(());
    }

    if !args.input.is_file() {
        return Err(anyhow::anyhow!(
            "Input image not found: {}",
            args.input.display()
        ));
    }
    let model_arg = args.model.as_ref().ok_or_else(|| anyhow::anyhow!("Missing --model"))?;
    let model = crate::downloader::resolve_model_arg(&model_arg.to_string_lossy())
        .map_err(|e| anyhow::anyhow!(e))?;
    if !model.is_file() {
        return Err(anyhow::anyhow!(
            "Model file not found: {}",
            model.display()
        ));
    }

    let input = image::open(&args.input)
        .with_context(|| format!("Failed to open input image '{}'", args.input.display()))?;
    println!(
        "Input:  {} ({}x{})",
        args.input.display(),
        input.width(),
        input.height()
    );

    let mut engine = upscaler::Engine::load(&model, args.gpu)?;
    println!("Device: {}", engine.device_label());
    let result = {
        let mut progress = |done: usize, total: usize| {
            eprint!("\rProcessing tile {done}/{total}");
        };
        engine.upscale(
            &input,
            args.scale,
            args.tile,
            args.overlap,
            &mut progress,
            args.strength as f32 / 100.0,
            args.grain,
        )
    };
    eprintln!();
    let output = result?;

    upscaler::save_image(&output, &args.output)
        .with_context(|| format!("Failed to save output image '{}'", args.output.display()))?;
    println!(
        "Output: {} ({}x{})",
        args.output.display(),
        output.width(),
        output.height()
    );
    println!("Done in {:.2}s", started.elapsed().as_secs_f64());
    Ok(())
}

fn run_upscale_video(args: VideoArgs) -> Result<()> {
    let started = Instant::now();

    if args.engine == "hq" {
        let hq_model = match args.hq_model.as_str() {
            "q4" => pixlift::hq_engine::HqModel::Q4,
            _ => pixlift::hq_engine::HqModel::Q8,
        };
        let dir = pixlift::hq_engine::default_hq_dir();
        if !pixlift::hq_engine::hq_model_installed(&dir, hq_model) {
            return Err(anyhow::anyhow!(
                "HQ model {} is not installed. Run `pixlift hq-status` for details.",
                hq_model.label()
            ));
        }
        if !args.input.is_file() {
            return Err(anyhow::anyhow!("Input video not found: {}", args.input.display()));
        }
        video::output_container(&args.output)
            .with_context(|| format!("Invalid --output path {}", args.output.display()))?;
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let params = pixlift::hq_engine::HqCommandParams {
            python: dir.join(".venv").join("Scripts").join("python.exe"),
            script: dir.join("repo").join("inference_cli.py"),
            model_dir: dir.join("models"),
            input: args.input.clone(),
            output: args.output.clone(),
            model: hq_model,
            vram_mb: 8192,
            is_video: true,
            video_frames: None,
            target_resolution: 1080u32 * args.scale,
        };
        let handle = std::thread::spawn(move || {
            pixlift::hq_engine::run_hq_job(params, cancel.clone(), tx)
        });
        while let Ok(line) = rx.recv() {
            if !line.trim().is_empty() {
                println!("{}", line);
            }
        }
        let res = handle.join().unwrap();
        let out = res.map_err(|e| anyhow::anyhow!("{}", e))?;
        println!("Output: {}", out.display());
        println!("Done in {:.2}s", started.elapsed().as_secs_f64());
        return Ok(());
    }

    if !args.input.is_file() {
        return Err(anyhow::anyhow!(
            "Input video not found: {}",
            args.input.display()
        ));
    }
    let model_arg = args.model.as_ref().ok_or_else(|| anyhow::anyhow!("Missing --model"))?;
    let model = crate::downloader::resolve_model_arg(&model_arg.to_string_lossy())
        .map_err(|e| anyhow::anyhow!(e))?;
    if !model.is_file() {
        return Err(anyhow::anyhow!(
            "Model file not found: {}",
            model.display()
        ));
    }
    video::output_container(&args.output)
        .with_context(|| format!("Invalid --output path '{}'", args.output.display()))?;
    if args.input == args.output {
        return Err(anyhow::anyhow!(
            "--output must be different from --input"
        ));
    }

    let tools = video::resolve_tools().context("FFmpeg is required for video upscaling")?;
    let info = video::probe_video(&tools, &args.input)?;
    println!(
        "Input:  {} ({}x{}, {} fps, {})",
        args.input.display(),
        info.width,
        info.height,
        info.r_frame_rate,
        video::format_eta(info.duration_secs)
    );
    println!(
        "Frames: {}",
        info.estimated_frames
            .map(|frames| frames.to_string())
            .unwrap_or_else(|| "unknown".to_string())
    );
    println!(
        "Audio:  {}",
        match (&info.audio_codec, info.has_audio) {
            (Some(codec), true) => codec.clone(),
            (None, true) => "yes".to_string(),
            (_, false) => "none".to_string(),
        }
    );

    // Pick the encoder BEFORE loading the model or starting FFmpeg, so
    // unsupported sizes fail fast with a clear message.
    let out_w = info.width.saturating_mul(args.scale);
    let out_h = info.height.saturating_mul(args.scale);
    let resolved = match args.encoder {
        VideoEncoder::X264 => {
            video::check_encoder_dimensions(ResolvedEncoder::X264, out_w, out_h)?;
            ResolvedEncoder::X264
        }
        choice => video::resolve_encoder(
            choice,
            out_w,
            out_h,
            video::probe_nvenc(&tools.ffmpeg),
            video::probe_hevc_nvenc(&tools.ffmpeg),
        )?,
    };
    println!(
        "Encoder: {} ({}), CRF {}",
        resolved.label(),
        resolved.codec_name(),
        args.crf
    );

    let mut engine = upscaler::Engine::load(&model, args.gpu)?;
    println!("Device: {}", engine.device_label());
    let cancel = AtomicBool::new(false);
    let mut on_progress = |progress: video::VideoProgress| {
        let total = progress
            .total_frames
            .map(|total| total.to_string())
            .unwrap_or_else(|| "?".to_string());
        eprint!(
            "\rFrame {}/{} | {:.1} fps | eta {}",
            progress.frame,
            total,
            progress.fps,
            video::format_eta(progress.eta_secs)
        );
    };
    let outcome = video::upscale_video(
        &mut engine,
        &tools,
        &info,
        &args.input,
        &args.output,
        args.scale,
        out_w,
        out_h,
        args.tile,
        args.overlap,
        video::VideoEncodeSettings {
            encoder: resolved,
            crf: args.crf,
            blend_strength: args.strength as f32 / 100.0,
            grain: args.grain,
        },
        &cancel,
        &mut on_progress,
    );
    eprintln!();

    match outcome? {
        video::VideoOutcome::Completed(result) => {
            println!(
                "Output: {} ({}x{}, {} frames)",
                result.output_path.display(),
                out_w,
                out_h,
                result.frames
            );
            println!("Done in {:.2}s", started.elapsed().as_secs_f64());
            Ok(())
        }
        video::VideoOutcome::Cancelled => {
            Err(anyhow::anyhow!("Video upscaling was cancelled"))
        }
    }
}

fn run_hq_status() -> Result<()> {
    let dir = pixlift::hq_engine::default_hq_dir();
    let status = pixlift::hq_engine::detect_hq_status(&dir);
    println!("HQ dir: {}", dir.display());
    println!("Status: {:?}", status);
    if let Some(py) = pixlift::hq_engine::detect_python312() {
        println!("Python: {}", py);
    } else {
        println!("Python: missing (need 3.12 or 3.13, or uv)");
    }
    Ok(())
}

#[cfg(test)]
mod cli_parse_tests {
    use super::*;
    #[test]
    fn parse_engine_flags_video() {
        let args = vec![
            "--input".to_string(),
            "in.mp4".to_string(),
            "--output".to_string(),
            "out.mp4".to_string(),
            "--engine".to_string(),
            "hq".to_string(),
            "--hq-model".to_string(),
            "q4".to_string(),
        ];
        let parsed = parse_video_args(&args).unwrap();
        assert_eq!(parsed.engine, "hq");
        assert_eq!(parsed.hq_model, "q4");
    }
    #[test]
    fn parse_engine_flags_image() {
        let args = vec![
            "--input".to_string(),
            "in.jpg".to_string(),
            "--output".to_string(),
            "out.png".to_string(),
            "--engine".to_string(),
            "hq".to_string(),
            "--hq-model".to_string(),
            "q8".to_string(),
        ];
        let parsed = parse_upscale_args(&args).unwrap();
        assert_eq!(parsed.engine, "hq");
        assert_eq!(parsed.hq_model, "q8");
    }
}

fn run_test_sfx() -> Result<()> {
    use pixlift::audio::{self, Sfx};
    let path = std::env::temp_dir().join("pixlift_coin_test.wav");
    // Prefer TEMP env var exact path if set.
    let path = std::env::var("TEMP")
        .map(|t| std::path::PathBuf::from(t).join("pixlift_coin_test.wav"))
        .unwrap_or(path);
    let bytes = audio::synth_wav_with_volume(Sfx::CoinInsert, 0.30);
    std::fs::write(&path, &bytes).context("write test wav")?;
    println!("Wrote {} ({} bytes)", path.display(), bytes.len());
    Ok(())
}
