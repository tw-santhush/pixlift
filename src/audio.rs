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
    /// Soft two-note arcade coin chime (~0.18 s, B5 -> E6).
    CoinInsert,
    /// Quick crisp ascending chirp (~0.20 s).
    StartGame,
    /// Quiet short confirmation blip (~0.09 s).
    PostPass,
    /// Gentle warm 3-note chime (~0.28 s).
    JobDone,
}

impl Sfx {
    pub const ALL: [Sfx; 4] = [
        Sfx::CoinInsert,
        Sfx::StartGame,
        Sfx::PostPass,
        Sfx::JobDone,
    ];

    fn index(self) -> usize {
        match self {
            Sfx::CoinInsert => 0,
            Sfx::StartGame => 1,
            Sfx::PostPass => 2,
            Sfx::JobDone => 3,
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

const NOTE_B5: f32 = 987.77;
const NOTE_E6: f32 = 1318.51;
const NOTE_C6: f32 = 1046.50;
const NOTE_G6: f32 = 1567.98;

const COIN_TONES: [Tone; 2] = [
    Tone::new(0.0, 0.075, NOTE_B5, NOTE_B5, 0.42),
    Tone::new(0.065, 0.115, NOTE_E6, NOTE_E6, 0.46),
];
const START_TONES: [Tone; 1] = [Tone::new(0.0, 0.20, 440.0, 1320.0, 0.38)];
const PASS_TONES: [Tone; 1] = [Tone::new(0.0, 0.09, 880.0, 880.0, 0.24)];
const DONE_TONES: [Tone; 3] = [
    Tone::new(0.0, 0.12, NOTE_C6, NOTE_C6, 0.34),
    Tone::new(0.085, 0.13, NOTE_E6, NOTE_E6, 0.34),
    Tone::new(0.17, 0.14, NOTE_G6, NOTE_G6, 0.34),
];

fn tones_for(sfx: Sfx) -> &'static [Tone] {
    match sfx {
        Sfx::CoinInsert => &COIN_TONES,
        Sfx::StartGame => &START_TONES,
        Sfx::PostPass => &PASS_TONES,
        Sfx::JobDone => &DONE_TONES,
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

static WAV_CACHE: [OnceLock<Vec<u8>>; 4] = [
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

#[cfg(windows)]
mod win {
    use super::Sfx;
    use core::ffi::c_void;

    const SND_ASYNC: u32 = 0x0001;
    const SND_NODEFAULT: u32 = 0x0008;
    const SND_MEMORY: u32 = 0x0002;

    #[link(name = "winmm")]
    extern "system" {
        fn PlaySoundW(psz_sound: *const u16, hmod: *mut c_void, fdw_sound: u32) -> i32;
    }

    pub fn play(sfx: Sfx) {
        let bytes = super::wav_bytes(sfx);
        // SAFETY: `bytes` is a `'static` buffer from a `OnceLock`, so the
        // asynchronous playback never reads freed memory.
        unsafe {
            PlaySoundW(
                bytes.as_ptr() as *const u16,
                std::ptr::null_mut(),
                SND_MEMORY | SND_ASYNC | SND_NODEFAULT,
            );
        }
    }
}

/// Play a synthesized sound asynchronously. Non-Windows builds are a no-op.
pub fn play(sfx: Sfx) {
    #[cfg(windows)]
    {
        win::play(sfx);
    }
    #[cfg(not(windows))]
    {
        let _ = sfx;
    }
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
        assert!((secs(Sfx::CoinInsert) - 0.18).abs() < 0.03);
        assert!((secs(Sfx::StartGame) - 0.20).abs() < 0.03);
        assert!((secs(Sfx::PostPass) - 0.09).abs() < 0.03);
        assert!((secs(Sfx::JobDone) - 0.28).abs() < 0.04);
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
