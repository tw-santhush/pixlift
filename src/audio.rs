//! Lightweight synthesized retro SFX for PixLift.
//!
//! Zero audio files on disk and zero audio crates: every sound is a 16-bit
//! mono 22050 Hz RIFF/WAVE buffer synthesized purely in memory with soft
//! attack/decay envelopes (warm triangle/sine tones, never harsh clipping).
//! Each WAV is generated once into a `'static` [`OnceLock`] so the Windows
//! `SND_ASYNC | SND_MEMORY` playback never reads freed memory.

use std::sync::OnceLock;

pub const SAMPLE_RATE: u32 = 22050;
pub const CHANNELS: u16 = 1;
pub const BITS_PER_SAMPLE: u16 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sfx {
    /// Classic bright arcade double-ping (B5 -> E6).
    CoinInsert,
    /// Tiny soft tactile tick (~25 ms).
    Click,
    /// Alias for click.
    UiClick,
    /// Light two-tone arcade blip for tab/engine switches.
    TabSwitch,
    /// Warm short chime when media is loaded.
    MediaLoad,
    /// Crisp rising mini-arpeggio when a model finishes downloading.
    ModelDownload,
    /// Energetic ascending 2-note blip when an upscale starts.
    UpscaleStart,
    /// Alias for upscale start.
    StartGame,
    /// Soft quick single ding for an intermediate pass.
    PassComplete,
    /// Alias for pass complete.
    PostPass,
    /// Warm 4-note victory arpeggio (C5 -> E5 -> G5 -> C6).
    UpscaleComplete,
    /// Alias for upscale complete.
    JobDone,
    /// Calm short descending 2-note boop on cancel.
    Cancel,
    /// Alias for cancel.
    CancelError,
    /// Distinct low two-tone buzzer on error.
    Error,
}

impl Sfx {
    /// The 10 distinct cues (aliases excluded).
    pub const ALL: [Sfx; 10] = [
        Sfx::CoinInsert,
        Sfx::Click,
        Sfx::TabSwitch,
        Sfx::MediaLoad,
        Sfx::ModelDownload,
        Sfx::UpscaleStart,
        Sfx::PassComplete,
        Sfx::UpscaleComplete,
        Sfx::Cancel,
        Sfx::Error,
    ];

    fn index(self) -> usize {
        match self {
            Sfx::CoinInsert => 0,
            Sfx::Click | Sfx::UiClick => 1,
            Sfx::TabSwitch => 2,
            Sfx::MediaLoad => 3,
            Sfx::ModelDownload => 4,
            Sfx::UpscaleStart | Sfx::StartGame => 5,
            Sfx::PassComplete | Sfx::PostPass => 6,
            Sfx::UpscaleComplete | Sfx::JobDone => 7,
            Sfx::Cancel | Sfx::CancelError => 8,
            Sfx::Error => 9,
        }
    }
}

struct Tone {
    start_s: f32,
    dur_s: f32,
    freq_start: f32,
    freq_end: f32,
    amp: f32,
}

impl Tone {
    const fn new(start_s: f32, dur_s: f32, freq_start: f32, freq_end: f32, amp: f32) -> Self {
        Self {
            start_s,
            dur_s,
            freq_start,
            freq_end,
            amp,
        }
    }
}

const NOTE_C5: f32 = 523.25;
const NOTE_E5: f32 = 659.25;
const NOTE_G5: f32 = 783.99;
const NOTE_C6: f32 = 1046.50;
const NOTE_B5: f32 = 987.77;
const NOTE_E6: f32 = 1318.51;

const COIN_TONES: [Tone; 2] = [
    Tone::new(0.0, 0.10, NOTE_B5, NOTE_B5, 0.52),
    Tone::new(0.10, 0.18, NOTE_E6, NOTE_E6, 0.56),
];
const CLICK_TONES: [Tone; 1] = [Tone::new(0.0, 0.025, 1300.0, 1300.0, 0.50)];
const TAB_TONES: [Tone; 2] = [
    Tone::new(0.0, 0.03, 700.0, 700.0, 0.45),
    Tone::new(0.025, 0.035, 1050.0, 1050.0, 0.48),
];
const MEDIA_TONES: [Tone; 1] = [Tone::new(0.0, 0.12, 660.0, 660.0, 0.52)];
const DOWNLOAD_TONES: [Tone; 3] = [
    Tone::new(0.0, 0.04, 784.0, 784.0, 0.48),
    Tone::new(0.035, 0.04, 988.0, 988.0, 0.50),
    Tone::new(0.07, 0.06, 1318.0, 1318.0, 0.52),
];
const START_TONES: [Tone; 2] = [
    Tone::new(0.0, 0.05, 660.0, 660.0, 0.72),
    Tone::new(0.05, 0.06, 990.0, 990.0, 0.76),
];
const PASS_TONES: [Tone; 1] = [Tone::new(0.0, 0.08, 880.0, 880.0, 0.50)];
const DONE_TONES: [Tone; 4] = [
    Tone::new(0.0, 0.09, NOTE_C5, NOTE_C5, 0.70),
    Tone::new(0.08, 0.09, NOTE_E5, NOTE_E5, 0.70),
    Tone::new(0.16, 0.09, NOTE_G5, NOTE_G5, 0.70),
    Tone::new(0.24, 0.14, NOTE_C6, NOTE_C6, 0.74),
];
const CANCEL_TONES: [Tone; 2] = [
    Tone::new(0.0, 0.10, 220.0, 220.0, 0.68),
    Tone::new(0.09, 0.11, 165.0, 165.0, 0.64),
];
const ERROR_TONES: [Tone; 2] = [
    Tone::new(0.0, 0.10, 180.0, 180.0, 0.62),
    Tone::new(0.09, 0.12, 130.0, 130.0, 0.60),
];

fn tones_for(sfx: Sfx) -> &'static [Tone] {
    match sfx {
        Sfx::CoinInsert => &COIN_TONES,
        Sfx::Click | Sfx::UiClick => &CLICK_TONES,
        Sfx::TabSwitch => &TAB_TONES,
        Sfx::MediaLoad => &MEDIA_TONES,
        Sfx::ModelDownload => &DOWNLOAD_TONES,
        Sfx::UpscaleStart | Sfx::StartGame => &START_TONES,
        Sfx::PassComplete | Sfx::PostPass => &PASS_TONES,
        Sfx::UpscaleComplete | Sfx::JobDone => &DONE_TONES,
        Sfx::Cancel | Sfx::CancelError => &CANCEL_TONES,
        Sfx::Error => &ERROR_TONES,
    }
}

/// Warm retro waveform: mostly sine with a little triangle edge, never harsh.
fn warm_wave(phase: f32) -> f32 {
    let sine = phase.sin();
    // Triangle from phase: 2/pi * asin(sin(x)) is smooth and cheap here.
    let tri = (2.0 / std::f32::consts::PI) * sine.clamp(-1.0, 1.0).asin();
    0.72 * sine + 0.28 * tri
}

/// Synthesize the 16-bit mono WAV buffer for `sfx`.
pub fn synth_wav(sfx: Sfx) -> Vec<u8> {
    let tones = tones_for(sfx);
    let total_s = tones
        .iter()
        .map(|t| t.start_s + t.dur_s)
        .fold(0.0_f32, f32::max)
        .max(0.02);
    let sample_count = ((total_s * SAMPLE_RATE as f32).ceil() as usize).max(1);
    let mut pcm = Vec::with_capacity(sample_count);
    let two_pi = std::f32::consts::TAU;

    for i in 0..sample_count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let mut sample = 0.0_f32;
        for tone in tones {
            let local = t - tone.start_s;
            if local < 0.0 || local >= tone.dur_s {
                continue;
            }
            let frac = (local / tone.dur_s).clamp(0.0, 1.0);
            // Phase integral of a linear frequency sweep.
            let phase = two_pi
                * (tone.freq_start * local
                    + 0.5 * (tone.freq_end - tone.freq_start) * local * local / tone.dur_s);
            // Soft attack, gentle decay and release (no clicks, no clipping).
            let attack_s = 0.006_f32.min(tone.dur_s * 0.25);
            let release_s = 0.030_f32.min(tone.dur_s * 0.40);
            let attack = if attack_s > 0.0 {
                (local / attack_s).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let remaining = tone.dur_s - local;
            let release = if release_s > 0.0 {
                (remaining / release_s).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let decay = 1.0 - 0.28 * frac;
            // Quarter-sine edges for a rounded envelope.
            let env = (attack * (std::f32::consts::FRAC_PI_2)).sin()
                * (release * (std::f32::consts::FRAC_PI_2)).sin()
                * decay;
            sample += warm_wave(phase) * env * tone.amp;
        }
        let clamped = sample.clamp(-0.92, 0.92);
        let value = (clamped * i16::MAX as f32).round() as i16;
        pcm.push(value);
    }

    encode_wav(&pcm)
}

/// Wrap 16-bit mono PCM samples in a standard 44-byte RIFF/WAVE header.
fn encode_wav(pcm: &[i16]) -> Vec<u8> {
    let data_len = (pcm.len() * 2) as u32;
    let riff_len = 36 + data_len;
    let byte_rate = SAMPLE_RATE * CHANNELS as u32 * (BITS_PER_SAMPLE as u32 / 8);
    let block_align = CHANNELS * (BITS_PER_SAMPLE / 8);
    let mut out = Vec::with_capacity(44 + pcm.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&CHANNELS.to_le_bytes());
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&BITS_PER_SAMPLE.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for sample in pcm {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

static WAV_CACHE: [OnceLock<Vec<u8>>; 10] = [
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
];

/// Borrow the cached `'static` WAV bytes for `sfx`, generating them once.
pub fn wav_bytes(sfx: Sfx) -> &'static [u8] {
    WAV_CACHE[sfx.index()]
        .get_or_init(|| synth_wav(sfx))
        .as_slice()
}

/// Synthesize the WAV for `sfx` scaled by `volume` (0.0..=1.0).
pub fn synth_wav_with_volume(sfx: Sfx, volume: f32) -> Vec<u8> {
    let base = synth_wav(sfx);
    if base.len() <= 44 || volume >= 0.999 {
        return base;
    }
    let mut out = base.clone();
    let v = volume.clamp(0.0, 1.0);
    for chunk in out[44..].chunks_exact_mut(2) {
        let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
        let scaled = (sample as f32 * v).round() as i16;
        chunk.copy_from_slice(&scaled.to_le_bytes());
    }
    out
}

/// Alias kept for compatibility with callers/tests using `synth_wav` with a
/// volume argument spelling.
pub fn synth_wav_volume(sfx: Sfx, volume: f32) -> Vec<u8> {
    synth_wav_with_volume(sfx, volume)
}

#[cfg(windows)]
mod win {
    use super::Sfx;
    use core::ffi::c_void;
    use std::sync::OnceLock;

    const SND_NODEFAULT: u32 = 0x0002;
    const SND_MEMORY: u32 = 0x0004;
    const SND_SYNC: u32 = 0x0000;
    const SND_FILENAME: u32 = 0x00020000;

    #[link(name = "winmm")]
    extern "system" {
        fn PlaySoundW(psz_sound: *const u16, hmod: *mut c_void, fdw_sound: u32) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetLastError() -> u32;
    }

    static QUEUE: OnceLock<std::sync::mpsc::Sender<Vec<u8>>> = OnceLock::new();

    fn debug_log(msg: &str) {
        let base = std::env::var("LOCALAPPDATA").ok();
        let path = base
            .map(|b| std::path::PathBuf::from(b).join("PixLift").join("audio_debug.log"))
            .unwrap_or_else(|| std::path::PathBuf::from("audio_debug.log"));
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            let _ = writeln!(f, "{}", msg);
            let _ = f.flush();
        }
    }

    pub fn play(sfx: Sfx, volume: f32) {
        if volume <= 0.0 {
            debug_log(&format!("play called sfx={:?} volume={} (skipped: volume<=0)", sfx, volume));
            return;
        }
        debug_log(&format!("play called sfx={:?} volume={}", sfx, volume));
        let wav = super::synth_wav_with_volume(sfx, volume);
        QUEUE.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
            std::thread::spawn(move || {
                while let Ok(buf) = rx.recv() {
                    // SAFETY: `buf` lives until PlaySoundW returns.
                    let rc = unsafe {
                        PlaySoundW(
                            buf.as_ptr() as *const u16,
                            std::ptr::null_mut(),
                            SND_MEMORY | SND_SYNC | SND_NODEFAULT,
                        )
                    };
                    let last_err = unsafe { GetLastError() };
                    debug_log(&format!("PlaySoundW rc={} last_error={} buf_len={}", rc, last_err, buf.len()));
                    if rc == 0 {
                        eprintln!("[pixlift audio] PlaySoundW returned 0 (err {})", last_err);
                        debug_log("ENTER FALLBACK");
                        // Fallback: write a temp WAV and play by filename.
                        let tmp = std::env::temp_dir().join("pixlift_sfx_tmp.wav");
                        debug_log(&format!("tmp path: {}", tmp.display()));
                        match std::fs::write(&tmp, &buf) {
                            Ok(()) => {
                                let wide: Vec<u16> = tmp.to_string_lossy().encode_utf16().chain(std::iter::once(0)).collect();
                                let rc2 = unsafe {
                                    PlaySoundW(wide.as_ptr(), std::ptr::null_mut(), SND_FILENAME | SND_SYNC | SND_NODEFAULT)
                                };
                                let err2 = unsafe { GetLastError() };
                                debug_log(&format!("fallback write ok PlaySoundW rc={} err={} tmp={}", rc2, err2, tmp.display()));
                            }
                            Err(e) => {
                                debug_log(&format!("fallback write failed: {}", e));
                            }
                        }
                    }
                }
            });
            tx
        });
        if let Some(tx) = QUEUE.get() {
            let _ = tx.send(wav);
        }
    }
}

/// Play a synthesized sound at the given volume (0.0..=1.0). Non-Windows
/// builds are a no-op.
pub fn play_volume(sfx: Sfx, volume: f32) {
    if volume <= 0.0 {
        return;
    }
    #[cfg(windows)]
    {
        win::play(sfx, volume);
    }
    #[cfg(not(windows))]
    {
        let _ = (sfx, volume);
    }
}

/// Play a synthesized sound at full volume. Non-Windows builds are a no-op.
pub fn play(sfx: Sfx) {
    play_volume(sfx, 1.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u16_at(b: &[u8], off: usize) -> u16 {
        u16::from_le_bytes([b[off], b[off + 1]])
    }

    fn u32_at(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }

    #[test]
    fn all_sfx_have_valid_riff_wave_headers() {
        for sfx in Sfx::ALL {
            let wav = wav_bytes(sfx);
            assert!(wav.len() > 44, "{sfx:?} has no PCM data");
            assert_eq!(&wav[0..4], b"RIFF");
            assert_eq!(&wav[8..12], b"WAVE");
            assert_eq!(&wav[12..16], b"fmt ");
            assert_eq!(u32_at(wav, 16), 16);
            assert_eq!(u16_at(wav, 20), 1, "must be PCM");
            assert_eq!(u16_at(wav, 22), 1, "must be mono");
            assert_eq!(u32_at(wav, 24), SAMPLE_RATE);
            assert_eq!(u16_at(wav, 34), 16);
            assert_eq!(&wav[36..40], b"data");

            let riff_len = u32_at(wav, 4) as usize;
            let data_len = u32_at(wav, 40) as usize;
            assert_eq!(riff_len, wav.len() - 8, "RIFF chunk length must match file");
            assert_eq!(data_len, wav.len() - 44, "data chunk length must match payload");
            assert!(data_len > 0 && data_len % 2 == 0);
            assert_eq!(u32_at(wav, 28), SAMPLE_RATE * 2, "byte rate");
            assert_eq!(u16_at(wav, 32), 2, "block align");
        }
    }

    #[test]
    fn pcm_data_is_non_empty_and_has_no_overflow_or_silence() {
        for sfx in Sfx::ALL {
            let wav = wav_bytes(sfx);
            let data = &wav[44..];
            let mut peak: i32 = 0;
            let mut nonzero = 0usize;
            for chunk in data.chunks_exact(2) {
                let sample = i16::from_le_bytes([chunk[0], chunk[1]]) as i32;
                assert!(sample > i16::MIN as i32 && sample < i16::MAX as i32);
                assert!(sample.abs() <= 31000);
                peak = peak.max(sample.abs());
                if sample != 0 {
                    nonzero += 1;
                }
            }
            assert!(peak > 1000, "{sfx:?} is unexpectedly quiet (peak {peak})");
            assert!(nonzero > 100, "{sfx:?} should contain real tone data");
        }
    }

    #[test]
    fn durations_match_design() {
        let secs = |sfx: Sfx| (wav_bytes(sfx).len() - 44) as f32 / 2.0 / SAMPLE_RATE as f32;
        assert!((secs(Sfx::CoinInsert) - 0.28).abs() < 0.04);
        assert!((secs(Sfx::UpscaleStart) - 0.11).abs() < 0.04);
        assert!((secs(Sfx::PostPass) - 0.09).abs() < 0.04);
        assert!((secs(Sfx::UpscaleComplete) - 0.38).abs() < 0.04);
        assert!((secs(Sfx::CancelError) - 0.20).abs() < 0.04);
        assert!((secs(Sfx::Click) - 0.03).abs() < 0.02);
    }

    #[test]
    fn wav_header_exact_and_peak_audible() {
        let wav = synth_wav_with_volume(Sfx::CoinInsert, 0.30);
        assert_eq!(&wav[0..4], b"RIFF");
        let riff_len = u32::from_le_bytes([wav[4], wav[5], wav[6], wav[7]]) as usize;
        assert_eq!(riff_len, wav.len() - 8);
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes([wav[16], wav[17], wav[18], wav[19]]), 16);
        assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1);
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1);
        assert_eq!(u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]), SAMPLE_RATE);
        assert_eq!(u32::from_le_bytes([wav[28], wav[29], wav[30], wav[31]]), SAMPLE_RATE * 2);
        assert_eq!(u16::from_le_bytes([wav[32], wav[33]]), 2);
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16);
        assert_eq!(&wav[36..40], b"data");
        let data_len = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]) as usize;
        assert_eq!(data_len, wav.len() - 44);

        let peak = wav[44..]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]).abs() as i32)
            .max()
            .unwrap_or(0);
        assert!(peak >= 4000, "CoinInsert peak {peak} too quiet at 0.30");

        let silent = synth_wav_with_volume(Sfx::CoinInsert, 0.0);
        for c in silent[44..].chunks_exact(2) {
            assert_eq!(i16::from_le_bytes([c[0], c[1]]), 0);
        }
    }

    #[test]
    fn volume_scaling_bounds() {
        for sfx in Sfx::ALL {
            let full = synth_wav_with_volume(sfx, 1.0);
            let quiet = synth_wav_with_volume(sfx, 0.3);
            let silent = synth_wav_with_volume(sfx, 0.0);
            assert_eq!(full.len(), quiet.len());
            assert_eq!(full.len(), silent.len());
            // Silent buffer has zero PCM samples.
            for chunk in silent[44..].chunks_exact(2) {
                assert_eq!(i16::from_le_bytes([chunk[0], chunk[1]]), 0);
            }
            // Quiet peak should not exceed full peak.
            let peak = |buf: &[u8]| {
                buf[44..]
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]).abs() as i32)
                    .max()
                    .unwrap_or(0)
            };
            assert!(peak(&quiet) <= peak(&full));
            assert!(peak(&quiet) > 0);
        }
    }

    #[test]
    fn cached_buffers_are_stable_static_ptrs() {
        for sfx in Sfx::ALL {
            let a = wav_bytes(sfx);
            let b = wav_bytes(sfx);
            assert!(std::ptr::eq(a, b));
        }
    }
}
