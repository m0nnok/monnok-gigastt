//! Audio decoding, resampling, and buffer management utilities.

use anyhow::{Context, Result};
use bytes::Bytes;
use rubato::Resampler;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use super::{HOP_LENGTH, N_FFT};

const MAX_BUFFER_SAMPLES: usize = 16000 * 5; // 5 seconds at 16kHz

/// Default maximum accepted audio duration, in seconds (65 minutes).
///
/// Slightly above a round hour so a nominally "60 minute" recording carrying a
/// few seconds of leader or trailer is not rejected on a rounding technicality.
pub const DEFAULT_MAX_DURATION_S: f64 = 3900.0;

// CallCenter sends phone calls of up to an hour; a default below that brings
// back the 422s the old fixed 600 s cap produced on every call over 10 minutes.
const _: () = assert!(
    DEFAULT_MAX_DURATION_S >= 3600.0,
    "the default duration cap must cover an hour-long call"
);

/// Hard ceiling on the configured cap. Guards against a typo in the env var or
/// CLI flag turning the incremental duration check into a no-op.
pub const ABSOLUTE_MAX_DURATION_S: f64 = 6.0 * 3600.0;

/// Process-wide duration cap, installed once at startup by
/// [`set_max_audio_duration_s`].
static MAX_DURATION_OVERRIDE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();

/// Install the process-wide audio duration cap. Later calls are ignored.
///
/// Called once from `main` before the engine loads. A `OnceLock` rather than
/// `std::env::set_var` because the latter is `unsafe` in Rust 2024 and racy
/// against the thread pool; tests take the explicit `*_with_limit` entry points
/// instead of mutating global state.
pub fn set_max_audio_duration_s(secs: f64) {
    let clamped = if secs.is_finite() && secs > 0.0 {
        secs.min(ABSOLUTE_MAX_DURATION_S)
    } else {
        DEFAULT_MAX_DURATION_S
    };
    let _ = MAX_DURATION_OVERRIDE.set(clamped);
}

/// Effective duration cap: the value installed by [`set_max_audio_duration_s`],
/// else `GIGASTT_MAX_AUDIO_DURATION_S`, else [`DEFAULT_MAX_DURATION_S`].
pub fn max_audio_duration_s() -> f64 {
    match MAX_DURATION_OVERRIDE.get() {
        Some(&secs) => secs,
        None => parse_max_duration_s(
            std::env::var("GIGASTT_MAX_AUDIO_DURATION_S")
                .ok()
                .as_deref(),
        ),
    }
}

/// Pure, env-free parser — the unit-testable half, mirroring the
/// `parse_env_flag` / `parse_ort_intra_threads` pattern in `inference::mod`.
fn parse_max_duration_s(value: Option<&str>) -> f64 {
    match value.and_then(|v| v.trim().parse::<f64>().ok()) {
        Some(secs) if secs.is_finite() && secs > 0.0 => secs.min(ABSOLUTE_MAX_DURATION_S),
        _ => DEFAULT_MAX_DURATION_S,
    }
}

/// Source-rate window handed to the resampler during decode.
///
/// The decode path used to accumulate the whole file at its source sample rate
/// and then resample it in a single call, which built a `SincFixedIn` whose
/// `chunk_size` was the entire file and allocated several full-length copies on
/// the way (a 60-minute 48 kHz stereo upload peaked around 2.7 GB). Resampling
/// in fixed windows instead keeps only the 16 kHz result in memory, so peak
/// usage no longer depends on the source sample rate.
///
/// 32768 samples is ~0.68 s at 48 kHz — 128 KiB per buffer, small enough that
/// the per-window allocations are noise next to the output vector.
const RESAMPLE_WINDOW_SAMPLES: usize = 32_768;

/// Audio decoded correctly but is longer than the configured cap.
///
/// A typed carrier rather than a bare `anyhow!` string so the HTTP layer can
/// classify the failure by `downcast_ref` instead of matching on message text,
/// which would silently break the moment a context string is reworded.
#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error("Audio file too long ({observed_s:.0}s). Maximum supported: {limit_s:.0}s.")]
pub struct AudioTooLong {
    /// Length of the upload, in seconds: the container-declared length when
    /// the header carries one, otherwise what was decoded before the abort
    /// (a lower bound, about the cap itself).
    pub observed_s: f64,
    /// Audio actually decoded before the abort, in seconds — about the cap,
    /// because the check runs on every packet.
    pub decoded_s: f64,
    /// The cap that was exceeded, in seconds.
    pub limit_s: f64,
}

/// Sample rate in Hz. Invariant: `rate > 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SampleRate(pub u32);

impl SampleRate {
    /// { rate > 0 }
    /// fn new(rate: u32) -> Result<SampleRate, String>
    /// { ret.as_ref().map(|r| r.0 > 0).unwrap_or(true) }
    pub fn new(rate: u32) -> Result<Self, String> {
        if rate == 0 {
            return Err("sample rate must be > 0".into());
        }
        Ok(SampleRate(rate))
    }

    /// { true }
    /// fn get(self) -> u32
    /// { ret > 0 }
    pub fn get(self) -> u32 {
        self.0
    }
}

/// A [`MediaSource`] that borrows its data from a reference-counted [`Bytes`]
/// buffer instead of cloning into a `Vec<u8>`.
///
/// Axum delivers REST upload bodies as `axum::body::Bytes`, which re-exports
/// `bytes::Bytes`. Before this type the decode path called `body.to_vec()` and
/// then wrapped the clone in `std::io::Cursor`, doubling the transient
/// memory footprint for every upload (a 50 MiB body briefly held 100 MiB in
/// RAM, plus another symphonia-side clone). `Bytes::clone` is a refcount bump,
/// so the shared variant decodes the original axum buffer in place.
///
/// The type is deliberately small and crate-private: it only needs to satisfy
/// `Read + Seek + Send + Sync` so symphonia's `MediaSourceStream` can drive it.
pub(crate) struct BytesMediaSource {
    data: Bytes,
    pos: u64,
}

impl BytesMediaSource {
    pub(crate) fn new(data: Bytes) -> Self {
        Self { data, pos: 0 }
    }
}

impl std::io::Read for BytesMediaSource {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let len = self.data.len() as u64;
        if self.pos >= len {
            return Ok(0);
        }
        let start = self.pos as usize;
        let available = self.data.len() - start;
        let n = available.min(buf.len());
        buf[..n].copy_from_slice(&self.data[start..start + n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl std::io::Seek for BytesMediaSource {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        let len = self.data.len() as u64;
        // `std::io::Seek` semantics: seeking past the end is allowed; the next
        // read returns 0. Seeking to a negative offset is an error.
        let new_pos: i128 = match pos {
            std::io::SeekFrom::Start(n) => n as i128,
            std::io::SeekFrom::End(off) => len as i128 + off as i128,
            std::io::SeekFrom::Current(off) => self.pos as i128 + off as i128,
        };
        if new_pos < 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "seek before start of buffer",
            ));
        }
        self.pos = new_pos as u64;
        Ok(self.pos)
    }
}

impl MediaSource for BytesMediaSource {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        Some(self.data.len() as u64)
    }
}

/// Decode any supported audio file to mono f32 samples at 16kHz.
///
/// Supports WAV, MP3, M4A/AAC, OGG/Vorbis, and FLAC via symphonia.
/// Multi-channel audio is mixed to mono. Files longer than
/// [`max_audio_duration_s`] are rejected.
///
/// # Errors
///
/// Returns an error if the file cannot be opened, decoded, or exceeds the duration limit.
///
/// { !path.is_empty() }
/// fn decode_audio_file(path: &str) -> Result<Vec<f32>>
/// { ret.as_ref().map(|v| !v.is_empty() || path.is_empty()).unwrap_or(true) }
pub fn decode_audio_file(path: &str) -> Result<Vec<f32>> {
    let file =
        std::fs::File::open(path).with_context(|| format!("Failed to open audio file: {path}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
    {
        hint.with_extension(ext);
    }

    let source_label = format!(
        "format={}",
        std::path::Path::new(path)
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
    );

    decode_audio_inner(mss, hint, &source_label, max_audio_duration_s())
}

/// Decode audio from raw bytes in memory (no temp file needed).
///
/// Backwards-compatible shim: clones `data` into a [`Bytes`] and delegates
/// to [`decode_audio_bytes_shared`]. New call sites should pass a
/// `bytes::Bytes` (or `axum::body::Bytes`) directly to avoid the copy.
///
/// # Errors
///
/// Returns an error if the bytes cannot be decoded or the audio exceeds the duration limit.
///
/// { true }
/// fn decode_audio_bytes(data: &[u8]) -> Result<Vec<f32>>
/// { ret.as_ref().map(|v| !v.is_empty()).unwrap_or(true) }
pub fn decode_audio_bytes(data: &[u8]) -> Result<Vec<f32>> {
    decode_audio_bytes_shared(Bytes::copy_from_slice(data))
}

/// Decode audio from a shared [`Bytes`] buffer in place — no `to_vec()` clone.
///
/// Same logic as [`decode_audio_file`] but reads from a reference-counted
/// in-memory buffer. Supports WAV, MP3, M4A/AAC, OGG/Vorbis, and FLAC via
/// symphonia. Multi-channel audio is mixed to mono. The [`max_audio_duration_s`]
/// cap is enforced **incrementally** on each decoded packet: a malicious or
/// malformed upload is aborted before its decoded samples blow up RAM.
///
/// # Errors
///
/// Returns an error if the bytes cannot be decoded or the audio exceeds the
/// duration limit.
///
/// { true }
/// fn decode_audio_bytes_shared(data: Bytes) -> Result<Vec<f32>>
/// { ret.as_ref().map(|v| !v.is_empty()).unwrap_or(true) }
pub fn decode_audio_bytes_shared(data: Bytes) -> Result<Vec<f32>> {
    decode_audio_bytes_shared_with_limit(data, max_audio_duration_s())
}

/// [`decode_audio_bytes_shared`] with an explicit duration cap.
///
/// Lets a caller that already holds a configured limit (the server's
/// `RuntimeLimits`, or a test) bypass the process-wide default instead of
/// reaching for global state.
///
/// # Errors
///
/// Returns an error if the bytes cannot be decoded or the audio is longer than
/// `max_duration_s`.
pub fn decode_audio_bytes_shared_with_limit(data: Bytes, max_duration_s: f64) -> Result<Vec<f32>> {
    let source = BytesMediaSource::new(data);
    let mss = MediaSourceStream::new(Box::new(source), Default::default());
    let hint = Hint::new();
    decode_audio_inner(mss, hint, "bytes", max_duration_s)
}

/// Shared decode logic: probe → format → decode → mono mix → duration check → resample.
///
/// Resampling happens **incrementally**, in [`RESAMPLE_WINDOW_SAMPLES`] windows
/// drained from the packet loop, so only the 16 kHz result is ever held whole.
fn decode_audio_inner(
    mss: MediaSourceStream,
    hint: Hint,
    source_label: &str,
    max_duration_s: f64,
) -> Result<Vec<f32>> {
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .context("Unsupported audio format")?;

    let mut format = probed.format;

    let track = format.default_track().context("No audio track found")?;
    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .context("Unknown sample rate")?;
    let channels = track.codec_params.channels.map(|c| c.count()).unwrap_or(1);
    // Some formats (WAV, FLAC) publish the total frame count in codec_params;
    // reserve up-front to avoid `Vec` reallocation thrash for large uploads.
    // Streaming codecs (MP3) leave this as None and we fall back to the
    // default growth strategy.
    let n_frames_hint = track.codec_params.n_frames;

    tracing::info!("Audio ({source_label}): {sample_rate}Hz, {channels}ch");

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("Unsupported audio codec")?;

    let needs_resample = sample_rate != 16000;

    // Reserve for the *16 kHz output*, and clamp rather than discard. The old
    // code threw the hint away entirely for any file longer than the cap, so a
    // long WAV grew by doubling — with a transient `old + new` peak on the
    // final realloc that dwarfed the buffer itself. Clamping still bounds a
    // hostile or wrong `n_frames` header.
    let cap_16k = (max_duration_s * 16000.0) as usize + 16000;
    let mut out16k: Vec<f32> = match n_frames_hint {
        Some(n) if n > 0 => {
            let out_len = ((n as u128 * 16000) / sample_rate as u128) as usize;
            Vec::with_capacity(out_len.min(cap_16k))
        }
        _ => Vec::new(),
    };

    // Staging buffer for source-rate samples awaiting a full resample window.
    // Unused (and unallocated) when the source is already 16 kHz.
    let mut pending: Vec<f32> = if needs_resample {
        Vec::with_capacity(RESAMPLE_WINDOW_SAMPLES * 2)
    } else {
        Vec::new()
    };
    let mut resampler: Option<rubato::SincFixedIn<f32>> = None;

    // Precompute the sample budget so the check is a single comparison per
    // packet rather than a floating-point divide. Kept at the *source* rate:
    // it is exact per packet and aborts as early as possible.
    let mut src_total: u64 = 0;
    let max_src_samples = (max_duration_s * sample_rate as f64) as u64;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => return Err(anyhow::anyhow!("Error reading packet: {e}")),
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = decoder.decode(&packet).context("Decode error")?;
        let spec = *decoded.spec();
        let num_frames = decoded.frames();

        let mut sample_buf = SampleBuffer::<f32>::new(num_frames as u64, spec);
        sample_buf.copy_interleaved_ref(decoded);
        let samples = sample_buf.samples();

        // Mix to mono if multi-channel. When the source needs resampling the
        // samples land in `pending` and are drained a window at a time below;
        // at 16 kHz they go straight to the output.
        let sink = if needs_resample {
            &mut pending
        } else {
            &mut out16k
        };
        if spec.channels.count() > 1 {
            let ch = spec.channels.count();
            for frame in 0..num_frames {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    sum += samples[frame * ch + c];
                }
                sink.push(sum / ch as f32);
            }
        } else {
            sink.extend_from_slice(samples);
        }
        src_total += num_frames as u64;

        // Incremental duration cap: abort before the next packet is decoded
        // if the accumulated audio already exceeds the budget. This prevents a
        // crafted upload from allocating hundreds of MiB of PCM before the
        // post-loop guard gets a chance to run.
        if src_total > max_src_samples {
            // The loop stops right past the cap, so `src_total` alone would
            // report the limit itself as the file length (a 660 s upload came
            // back as "600 s long"). When the container declares its length
            // (WAV, FLAC, MP3 with a Xing/Info header) report that instead;
            // it is never taken below what was actually decoded.
            let observed_frames = n_frames_hint.unwrap_or(0).max(src_total);
            anyhow::bail!(AudioTooLong {
                observed_s: observed_frames as f64 / sample_rate as f64,
                decoded_s: src_total as f64 / sample_rate as f64,
                limit_s: max_duration_s,
            });
        }

        if needs_resample {
            let full_windows = pending.len() / RESAMPLE_WINDOW_SAMPLES;
            for i in 0..full_windows {
                let window =
                    &pending[i * RESAMPLE_WINDOW_SAMPLES..(i + 1) * RESAMPLE_WINDOW_SAMPLES];
                let out = resample_with_cache(
                    window,
                    SampleRate(sample_rate),
                    SampleRate(16000),
                    &mut resampler,
                )
                .context("Resampling failed")?;
                out16k.extend_from_slice(&out);
            }
            if full_windows > 0 {
                let consumed = full_windows * RESAMPLE_WINDOW_SAMPLES;
                pending.copy_within(consumed.., 0);
                pending.truncate(pending.len() - consumed);
            }
        }
    }

    // Flush the tail. Zero-pad to a full window rather than shrinking the
    // resampler: `SincFixedIn::process` carries its FIR history by copying
    // `[chunk_size .. chunk_size + 2*sinc_len]` to the front of its buffer, so
    // the carry is indexed by the *current* `chunk_size` and assumes it matches
    // the previous call's. Calling `set_chunk_size` with a shorter tail makes
    // that read the wrong history window and produces a real discontinuity at
    // the very end of the file. Holding `chunk_size` constant and trimming the
    // resampled padding afterwards costs one window of silence and nothing else.
    if needs_resample && !pending.is_empty() {
        pending.resize(RESAMPLE_WINDOW_SAMPLES, 0.0);
        let out = resample_with_cache(
            &pending,
            SampleRate(sample_rate),
            SampleRate(16000),
            &mut resampler,
        )
        .context("Resampling failed")?;
        out16k.extend_from_slice(&out);

        // Drop the resampled padding. `min` guards the case where the tail
        // nearly filled a window: the resampler's group delay then leaves the
        // output slightly *shorter* than the ideal length and there is nothing
        // to trim.
        let expected = (src_total * 16000 / sample_rate as u64) as usize;
        out16k.truncate(expected.min(out16k.len()));
    }

    let duration_s = src_total as f64 / sample_rate as f64;
    tracing::info!(
        "Decoded {} samples at {}Hz ({:.1}s) -> {} samples at 16kHz",
        src_total,
        sample_rate,
        duration_s,
        out16k.len()
    );

    Ok(out16k)
}

/// High-quality polyphase FIR resampler (rubato SincFixedIn).
///
/// Non-finite samples (NaN, infinity) are replaced with `0.0` before resampling.
///
/// { from_rate.0 > 0 && to_rate.0 > 0 }
/// fn resample(samples: &[f32], from_rate: SampleRate, to_rate: SampleRate) -> Result<Vec<f32>>
/// { ret.as_ref().map(|v| !v.is_empty() || samples.is_empty() || from_rate == to_rate).unwrap_or(true) }
pub fn resample(samples: &[f32], from_rate: SampleRate, to_rate: SampleRate) -> Result<Vec<f32>> {
    if samples.is_empty() || from_rate.0 == 0 || to_rate.0 == 0 {
        return Ok(Vec::new());
    }
    if from_rate == to_rate {
        return Ok(samples.to_vec());
    }

    // Sanitize non-finite values
    let samples: Vec<f32> = samples
        .iter()
        .map(|&s| if s.is_finite() { s } else { 0.0 })
        .collect();

    use rubato::{
        Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
    };

    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };

    let ratio = to_rate.0 as f64 / from_rate.0 as f64;
    let mut resampler = SincFixedIn::<f32>::new(
        ratio,
        2.0,
        params,
        samples.len(),
        1, // mono
    )
    .map_err(|e| anyhow::anyhow!("Resampler init failed: {e}"))?;

    let waves_in = vec![samples];
    let mut waves_out = resampler
        .process(&waves_in, None)
        .map_err(|e| anyhow::anyhow!("Resampling failed: {e}"))?;
    Ok(waves_out.remove(0))
}

/// Resample audio using an optional cached resampler.
///
/// The cached resampler is created on first call and reused when the input
/// chunk size matches. If the chunk size changes, the cache is recreated.
///
/// { from_rate.0 > 0 && to_rate.0 > 0 }
/// fn resample_with_cache(samples: &[f32], from_rate: SampleRate, to_rate: SampleRate, cache: &mut Option<rubato::SincFixedIn<f32>>) -> anyhow::Result<Vec<f32>>
/// { ret.as_ref().map(|v| !v.is_empty() || samples.is_empty() || from_rate == to_rate).unwrap_or(true) }
pub fn resample_with_cache(
    samples: &[f32],
    from_rate: SampleRate,
    to_rate: SampleRate,
    cache: &mut Option<rubato::SincFixedIn<f32>>,
) -> anyhow::Result<Vec<f32>> {
    if samples.is_empty() || from_rate.0 == 0 || to_rate.0 == 0 {
        return Ok(Vec::new());
    }
    if from_rate == to_rate {
        return Ok(samples.to_vec());
    }

    // Sanitize non-finite values
    let samples: Vec<f32> = samples
        .iter()
        .map(|&s| if s.is_finite() { s } else { 0.0 })
        .collect();

    let ratio = to_rate.0 as f64 / from_rate.0 as f64;

    let needs_new = match cache {
        Some(r) => r.set_chunk_size(samples.len()).is_err(),
        None => true,
    };

    if needs_new {
        use rubato::{
            SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
        };
        let params = SincInterpolationParameters {
            sinc_len: 256,
            f_cutoff: 0.95,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 256,
            window: WindowFunction::BlackmanHarris2,
        };
        let r = SincFixedIn::<f32>::new(ratio, 2.0, params, samples.len(), 1)
            .map_err(|e| anyhow::anyhow!("Resampler init failed: {e}"))?;
        *cache = Some(r);
    }

    let resampler = cache.as_mut().unwrap_or_else(|| unreachable!());
    let out = resampler
        .process(&[samples], None)
        .map_err(|e| anyhow::anyhow!("Resampling failed: {e}"))?;
    Ok(out.into_iter().next().unwrap_or_default())
}

/// Prepare audio buffer for processing: merge new samples with leftover,
/// truncate if too long, split into usable samples and new leftover.
///
/// Returns `Some(usable_samples)` if enough data for at least one frame,
/// `None` if all data was buffered for the next call.
/// Updates `buffer` in-place with leftover samples.
///
/// { true }
/// fn prepare_audio_buffer(new_samples: &[f32], buffer: &mut Vec<f32>) -> Option<Vec<f32>>
/// { ret.is_none() == (buffer.len() < N_FFT) }
pub(crate) fn prepare_audio_buffer(new_samples: &[f32], buffer: &mut Vec<f32>) -> Option<Vec<f32>> {
    buffer.extend_from_slice(new_samples);

    if buffer.len() > MAX_BUFFER_SAMPLES {
        tracing::warn!("Audio buffer exceeded 5s limit, truncating");
        let excess = buffer.len() - MAX_BUFFER_SAMPLES;
        buffer.copy_within(excess.., 0);
        buffer.truncate(MAX_BUFFER_SAMPLES);
    }

    let hop_length = HOP_LENGTH;
    let n_fft = N_FFT;
    let usable = if buffer.len() >= n_fft {
        let num_frames = (buffer.len() - n_fft) / hop_length + 1;
        (num_frames - 1) * hop_length + n_fft
    } else {
        0
    };

    if usable == 0 {
        return None;
    }

    let mut result = Vec::with_capacity(usable);
    result.extend_from_slice(&buffer[..usable]);
    buffer.copy_within(usable.., 0);
    buffer.truncate(buffer.len() - usable);
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- resample tests ---

    #[test]
    fn test_resample_downsample_length() {
        let input: Vec<f32> = (0..4800).map(|i| (i as f32).sin()).collect();
        let output = resample(&input, SampleRate(48000), SampleRate(16000)).unwrap();
        // Rubato FIR filter has sinc_len/2 delay; output is shorter than ideal ratio.
        // For 4800 samples at 3:1 ratio, expect ~1556 (not exact 1600).
        assert!(!output.is_empty());
        assert!(
            output.len() > 1400 && output.len() < 1700,
            "Unexpected output length: {}",
            output.len()
        );
    }

    #[test]
    fn test_resample_upsample_length() {
        let input: Vec<f32> = (0..800).map(|i| (i as f32).sin()).collect();
        let output = resample(&input, SampleRate(8000), SampleRate(16000)).unwrap();
        // Rubato FIR delay reduces output; expect ~1340 (not exact 1600).
        assert!(!output.is_empty());
        assert!(
            output.len() > 1200 && output.len() < 1700,
            "Unexpected output length: {}",
            output.len()
        );
    }

    #[test]
    fn test_resample_preserves_dc() {
        // Constant signal should remain approximately constant after resampling.
        // Rubato FIR filter may cause transients at edges; check the middle 80%.
        let input = vec![0.5_f32; 4800];
        let output = resample(&input, SampleRate(48000), SampleRate(16000)).unwrap();
        let start = output.len() / 10;
        let end = output.len() - start;
        for &sample in &output[start..end] {
            assert!(
                (sample - 0.5).abs() < 0.05,
                "DC signal not preserved: {sample}"
            );
        }
    }

    #[test]
    fn test_resample_empty() {
        let output = resample(&[], SampleRate(48000), SampleRate(16000)).unwrap();
        assert!(output.is_empty());
    }

    #[test]
    fn test_resample_zero_rate_returns_empty() {
        let input = vec![1.0, 2.0, 3.0];
        assert!(
            resample(&input, SampleRate(0), SampleRate(16000))
                .unwrap()
                .is_empty()
        );
        assert!(
            resample(&input, SampleRate(16000), SampleRate(0))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn test_resample_same_rate() {
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let output = resample(&input, SampleRate(16000), SampleRate(16000)).unwrap();
        assert_eq!(output.len(), input.len());
        for (a, b) in input.iter().zip(output.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    // --- prepare_audio_buffer tests ---

    #[test]
    fn test_buffer_short_input_returns_none() {
        // Less than N_FFT (320) samples → buffer everything
        let new_samples = vec![0.0; 100];
        let mut buffer = Vec::new();
        let result = prepare_audio_buffer(&new_samples, &mut buffer);
        assert!(result.is_none());
        assert_eq!(buffer.len(), 100);
    }

    #[test]
    fn test_buffer_exact_frame() {
        // Exactly N_FFT (320) samples → one frame, no leftover
        let new_samples = vec![1.0; N_FFT];
        let mut buffer = Vec::new();
        let result = prepare_audio_buffer(&new_samples, &mut buffer);
        assert!(result.is_some());
        assert_eq!(result.unwrap().len(), N_FFT);
        assert!(buffer.is_empty());
    }

    #[test]
    fn test_buffer_leftover_correct() {
        // N_FFT + 50 samples → one frame usable, 50 leftover
        let new_samples = vec![1.0; N_FFT + 50];
        let mut buffer = Vec::new();
        let result = prepare_audio_buffer(&new_samples, &mut buffer);
        assert!(result.is_some());
        let usable = result.unwrap();
        assert_eq!(usable.len(), N_FFT); // one frame
        assert_eq!(buffer.len(), 50);
    }

    #[test]
    fn test_buffer_accumulates_across_calls() {
        let mut buffer = Vec::new();
        // First call: 200 samples (< 320) → buffered
        let result = prepare_audio_buffer(&vec![1.0; 200], &mut buffer);
        assert!(result.is_none());
        assert_eq!(buffer.len(), 200);

        // Second call: 200 more → total 400, enough for 1 frame (320), leftover 80
        let result = prepare_audio_buffer(&vec![2.0; 200], &mut buffer);
        assert!(result.is_some());
        let usable = result.unwrap();
        assert_eq!(usable.len(), 320);
        assert_eq!(buffer.len(), 80);
    }

    #[test]
    fn test_buffer_truncation_at_5s() {
        // More than 80000 samples (5s at 16kHz) → truncate to last 80000
        let mut buffer = vec![0.0; 90000];
        let new_samples = vec![1.0; 1000];
        let result = prepare_audio_buffer(&new_samples, &mut buffer);
        // Total was 91000, truncated to 80000, then split into usable + leftover
        assert!(result.is_some());
        let usable = result.unwrap();
        assert!(usable.len() + buffer.len() <= MAX_BUFFER_SAMPLES);
    }

    #[test]
    fn test_buffer_multi_frame() {
        // N_FFT + HOP_LENGTH = 480 → 2 frames, no leftover
        let new_samples = vec![1.0; N_FFT + HOP_LENGTH];
        let mut buffer = Vec::new();
        let result = prepare_audio_buffer(&new_samples, &mut buffer);
        assert!(result.is_some());
        // 2 frames: usable = (2-1)*160 + 320 = 480
        assert_eq!(result.unwrap().len(), N_FFT + HOP_LENGTH);
        assert!(buffer.is_empty());
    }

    // --- stress tests: robustness edge cases ---

    #[test]
    fn test_resample_nan_input() {
        let input = vec![f32::NAN; 1000];
        let output = resample(&input, SampleRate(48000), SampleRate(16000)).unwrap();
        // NaN should be replaced with zeros
        assert!(!output.is_empty());
        for &s in &output {
            assert!(s.is_finite(), "NaN should be sanitized to zero, got {s}");
        }
    }

    #[test]
    fn test_resample_infinity_input() {
        let input = vec![f32::INFINITY; 500];
        let output = resample(&input, SampleRate(48000), SampleRate(16000)).unwrap();
        assert!(!output.is_empty());
        for &s in &output {
            assert!(
                s.is_finite(),
                "Infinity should be sanitized to zero, got {s}"
            );
        }
    }

    #[test]
    fn test_resample_mixed_nan_normal() {
        let mut input = vec![0.5_f32; 480];
        input[100] = f32::NAN;
        input[200] = f32::NEG_INFINITY;
        let output = resample(&input, SampleRate(48000), SampleRate(16000)).unwrap();
        assert!(!output.is_empty());
        for &s in &output {
            assert!(s.is_finite(), "Non-finite values should be sanitized");
        }
    }

    #[test]
    fn test_prepare_buffer_empty_input() {
        let mut buffer = vec![1.0; 100];
        let result = prepare_audio_buffer(&[], &mut buffer);
        // Empty new samples: buffer should retain its contents
        assert!(result.is_none());
        assert_eq!(buffer.len(), 100);
    }

    #[test]
    fn test_prepare_buffer_exactly_max() {
        // Exactly MAX_BUFFER_SAMPLES — should not trigger truncation warning
        let new_samples = vec![1.0; MAX_BUFFER_SAMPLES];
        let mut buffer = Vec::new();
        let result = prepare_audio_buffer(&new_samples, &mut buffer);
        assert!(result.is_some());
        let usable = result.unwrap();
        assert!(usable.len() + buffer.len() <= MAX_BUFFER_SAMPLES);
    }

    #[test]
    fn test_prepare_buffer_one_over_max() {
        // MAX_BUFFER_SAMPLES + 1 — triggers truncation
        let new_samples = vec![1.0; MAX_BUFFER_SAMPLES + 1];
        let mut buffer = Vec::new();
        let result = prepare_audio_buffer(&new_samples, &mut buffer);
        assert!(result.is_some());
        let usable = result.unwrap();
        assert!(usable.len() + buffer.len() <= MAX_BUFFER_SAMPLES);
    }

    // --- decode_audio_bytes tests ---

    fn make_wav_bytes(samples: &[i16], sample_rate: u32) -> Vec<u8> {
        make_wav_bytes_channels(samples, sample_rate, 1)
    }

    /// Interleaved stereo WAV. `samples` holds L,R pairs.
    fn make_wav_bytes_stereo(samples: &[i16], sample_rate: u32) -> Vec<u8> {
        make_wav_bytes_channels(samples, sample_rate, 2)
    }

    fn make_wav_bytes_channels(samples: &[i16], sample_rate: u32, channels: u16) -> Vec<u8> {
        let block_align = channels * 2;
        let data_size = (samples.len() * 2) as u32;
        let file_size = 36 + data_size;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&file_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes()); // chunk size
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&(sample_rate * block_align as u32).to_le_bytes()); // byte rate
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_size.to_le_bytes());
        for &s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf
    }

    #[test]
    fn test_decode_audio_bytes_empty() {
        // Empty slice must return an error, not panic
        let result = decode_audio_bytes(&[]);
        assert!(result.is_err(), "Expected error for empty input, got Ok");
    }

    #[test]
    fn test_decode_audio_bytes_invalid_data() {
        // Random bytes that are not a valid audio file must return an error, not panic
        let garbage: Vec<u8> = (0u8..128).collect();
        let result = decode_audio_bytes(&garbage);
        assert!(
            result.is_err(),
            "Expected error for invalid audio data, got Ok"
        );
    }

    #[test]
    fn test_decode_audio_bytes_wav() {
        let silence: Vec<i16> = vec![0; 16000]; // 1 second at 16kHz
        let wav = make_wav_bytes(&silence, 16000);
        let samples = decode_audio_bytes(&wav).unwrap();
        assert!(!samples.is_empty());
        // Should be ~16000 samples (1 second at 16kHz)
        assert!((samples.len() as i64 - 16000).unsigned_abs() <= 100);
    }

    // --- BytesMediaSource tests ---

    use std::io::{Read, Seek, SeekFrom};

    #[test]
    fn bytes_media_source_read_full() {
        let data = Bytes::from_static(b"hello world");
        let mut src = BytesMediaSource::new(data.clone());
        let mut buf = vec![0u8; data.len()];
        let n = src.read(&mut buf).unwrap();
        assert_eq!(n, data.len());
        assert_eq!(buf, data.as_ref());
        // Next read returns 0 (EOF).
        let mut more = [0u8; 4];
        assert_eq!(src.read(&mut more).unwrap(), 0);
    }

    #[test]
    fn bytes_media_source_seek_end() {
        let data = Bytes::from_static(b"abcdefgh");
        let mut src = BytesMediaSource::new(data);
        let pos = src.seek(SeekFrom::End(0)).unwrap();
        assert_eq!(pos, 8);
        let mut buf = [0u8; 4];
        // Reading at EOF returns 0 bytes.
        assert_eq!(src.read(&mut buf).unwrap(), 0);
    }

    #[test]
    fn bytes_media_source_seek_past_end_ok() {
        let data = Bytes::from_static(b"abc");
        let mut src = BytesMediaSource::new(data);
        // std::io::Seek explicitly allows seeking past the end; the next read
        // returns 0. We mirror that behavior so symphonia's seek-then-read
        // dance on truncated files doesn't panic.
        let pos = src.seek(SeekFrom::Start(42)).unwrap();
        assert_eq!(pos, 42);
        let mut buf = [0u8; 4];
        assert_eq!(src.read(&mut buf).unwrap(), 0);
    }

    #[test]
    fn bytes_media_source_seek_before_start_err() {
        let data = Bytes::from_static(b"abc");
        let mut src = BytesMediaSource::new(data);
        let err = src.seek(SeekFrom::Start(2)).unwrap();
        assert_eq!(err, 2);
        // Relative seek that would land before byte 0 is an InvalidInput error.
        let result = src.seek(SeekFrom::Current(-100));
        assert!(result.is_err(), "seek before start should error");
    }

    #[test]
    fn bytes_media_source_partial_read_progress() {
        // Multiple partial reads must advance the cursor and stitch back to
        // the full buffer — protects against an off-by-one in the read loop.
        let data = Bytes::from_static(b"abcdefghij");
        let mut src = BytesMediaSource::new(data.clone());
        let mut out = Vec::new();
        let mut chunk = [0u8; 3];
        loop {
            let n = src.read(&mut chunk).unwrap();
            if n == 0 {
                break;
            }
            out.extend_from_slice(&chunk[..n]);
        }
        assert_eq!(out, data.as_ref());
    }

    #[test]
    fn bytes_media_source_byte_len_matches() {
        use symphonia::core::io::MediaSource as _;
        let data = Bytes::from_static(b"0123456789");
        let src = BytesMediaSource::new(data.clone());
        assert_eq!(src.byte_len(), Some(data.len() as u64));
        assert!(src.is_seekable());
    }

    // --- decode_audio_bytes_shared tests ---

    #[test]
    fn decode_audio_shim_matches_shared() {
        // Equivalence oracle: the &[u8] shim and the Bytes entry point must
        // produce byte-identical sample vectors for the same input. Protects
        // against the shim drifting from the shared implementation.
        let silence: Vec<i16> = vec![0; 16000];
        let wav = make_wav_bytes(&silence, 16000);
        let via_shim = decode_audio_bytes(&wav).unwrap();
        let via_shared = decode_audio_bytes_shared(Bytes::copy_from_slice(&wav)).unwrap();
        assert_eq!(via_shim.len(), via_shared.len());
        for (a, b) in via_shim.iter().zip(via_shared.iter()) {
            assert!((a - b).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_decode_duration_cap_streaming() {
        // The incremental check inside the decode loop must abort before the
        // full PCM buffer is realized. Driven through the explicit-limit entry
        // point with a 5s cap and 10s of audio so the test neither depends on
        // the process-wide default nor allocates minutes of silence.
        let silence: Vec<i16> = vec![0; 10 * 16000];
        let wav = make_wav_bytes(&silence, 16000);
        let result = decode_audio_bytes_shared_with_limit(Bytes::from(wav), 5.0);
        let err = result.expect_err("audio over the cap must be rejected");
        let msg = format!("{err:#}");
        assert!(
            msg.to_lowercase().contains("too long"),
            "error should mention 'too long', got: {msg}"
        );
    }

    #[test]
    fn test_decode_respects_custom_duration_limit() {
        let silence: Vec<i16> = vec![0; 3 * 16000]; // 3 seconds
        let wav = make_wav_bytes(&silence, 16000);
        assert!(
            decode_audio_bytes_shared_with_limit(Bytes::from(wav.clone()), 1.0).is_err(),
            "3s audio must be rejected under a 1s cap"
        );
        assert!(
            decode_audio_bytes_shared_with_limit(Bytes::from(wav), 10.0).is_ok(),
            "3s audio must be accepted under a 10s cap"
        );
    }

    #[test]
    fn test_duration_cap_checked_at_source_rate() {
        // The budget scales with the source rate, so the cap means real
        // seconds. The discriminating case is a 48 kHz file *under* the cap:
        // 0.9 s is 43200 source samples, which a budget mistakenly computed
        // against 16 kHz (16000 samples) would reject.
        let under: Vec<i16> = vec![0; 43_200]; // 0.9s at 48kHz
        let wav = make_wav_bytes(&under, 48000);
        assert!(
            decode_audio_bytes_shared_with_limit(Bytes::from(wav), 1.0).is_ok(),
            "0.9s of 48kHz audio must be accepted under a 1s cap"
        );

        // And the overrun aborts as soon as the budget is crossed — the decoded
        // amount is ~the cap, not the full file length, because the decode
        // loop never gets that far.
        let over: Vec<i16> = vec![0; 3 * 48000]; // 3 seconds at 48kHz
        let wav = make_wav_bytes(&over, 48000);
        let err = decode_audio_bytes_shared_with_limit(Bytes::from(wav), 1.0)
            .expect_err("3s of 48kHz audio must be rejected under a 1s cap");
        let too_long = err
            .downcast_ref::<AudioTooLong>()
            .expect("must be a typed AudioTooLong so callers can classify it");
        assert_eq!(too_long.limit_s, 1.0);
        assert!(
            too_long.decoded_s >= 1.0 && too_long.decoded_s < 1.5,
            "abort should fire just past the cap, got {}s decoded",
            too_long.decoded_s
        );
        // The WAV header declares its length, so the client is told the real
        // one rather than the cap.
        assert!(
            (too_long.observed_s - 3.0).abs() < 0.01,
            "observed length should come from the header, got {}s",
            too_long.observed_s
        );
    }

    #[test]
    fn test_eleven_minute_call_passes_default_cap_and_fails_ten_minute_one() {
        // Regression for CallCenter: an 11-minute phone call (8 kHz mono, as
        // Primatel and Mango record them) came back 422 under the old fixed
        // 600 s cap. The default must take it and a 600 s cap must refuse it
        // as a typed AudioTooLong with the real length. (That the default
        // covers a whole hour is a compile-time assertion next to it.)
        const CALL_S: usize = 660;
        let call: Vec<i16> = vec![0; CALL_S * 8000];
        let wav = Bytes::from(make_wav_bytes(&call, 8000));

        let pcm = decode_audio_bytes_shared_with_limit(wav.clone(), DEFAULT_MAX_DURATION_S)
            .expect("an 11-minute call must decode under the default cap");
        // The resampler's group delay may leave the output a little short of
        // the ideal length, never longer.
        let ideal = CALL_S * 16000;
        assert!(
            pcm.len() <= ideal && pcm.len() > ideal - 16000,
            "8 kHz must resample to ~16 kHz: {} samples for {ideal}",
            pcm.len()
        );

        let err = decode_audio_bytes_shared_with_limit(wav, 600.0)
            .expect_err("an 11-minute call must be refused under a 600 s cap");
        let too_long = err
            .downcast_ref::<AudioTooLong>()
            .expect("must be a typed AudioTooLong so callers can classify it");
        assert_eq!(too_long.limit_s, 600.0);
        assert!(
            (too_long.observed_s - CALL_S as f64).abs() < 0.01,
            "client must be told the call's length, got {}s",
            too_long.observed_s
        );
    }

    #[test]
    fn test_parse_max_audio_duration_s_defaults_and_clamps() {
        assert_eq!(parse_max_duration_s(None), DEFAULT_MAX_DURATION_S);
        assert_eq!(parse_max_duration_s(Some("")), DEFAULT_MAX_DURATION_S);
        assert_eq!(parse_max_duration_s(Some("0")), DEFAULT_MAX_DURATION_S);
        assert_eq!(parse_max_duration_s(Some("-5")), DEFAULT_MAX_DURATION_S);
        assert_eq!(parse_max_duration_s(Some("nope")), DEFAULT_MAX_DURATION_S);
        assert_eq!(parse_max_duration_s(Some("nan")), DEFAULT_MAX_DURATION_S);
        assert_eq!(parse_max_duration_s(Some("120")), 120.0);
        assert_eq!(parse_max_duration_s(Some(" 3600 ")), 3600.0);
        assert_eq!(
            parse_max_duration_s(Some("999999")),
            ABSOLUTE_MAX_DURATION_S
        );
    }

    // --- windowed resampling (long-audio memory fix) ---

    #[test]
    fn test_windowed_resample_matches_one_shot() {
        // The load-bearing guard for the incremental resample path: decoding a
        // 48 kHz file window-by-window must produce the same samples as the
        // untouched one-shot `resample()` reference. A swept sine exposes
        // filter-history discontinuities that silence or a pure tone would hide,
        // and the length is deliberately not a multiple of the window so the
        // zero-padded tail is exercised.
        let n = 200_000;
        let pcm: Vec<i16> = (0..n)
            .map(|i| {
                let t = i as f32 / 48000.0;
                let freq = 200.0 + 3000.0 * (i as f32 / n as f32);
                ((t * freq * std::f32::consts::TAU).sin() * 12000.0) as i16
            })
            .collect();
        let wav = make_wav_bytes(&pcm, 48000);

        let via_decode = decode_audio_bytes_shared_with_limit(Bytes::from(wav), 60.0).unwrap();

        let floats: Vec<f32> = pcm.iter().map(|&s| s as f32 / 32768.0).collect();
        let via_one_shot = resample(&floats, SampleRate(48000), SampleRate(16000)).unwrap();

        let common = via_decode.len().min(via_one_shot.len());
        assert!(common > 60_000, "unexpectedly short output: {common}");
        let max_diff = via_decode[..common]
            .iter()
            .zip(&via_one_shot[..common])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "windowed resample diverged from one-shot by {max_diff}"
        );
    }

    #[test]
    fn test_decode_non_window_multiple_tail() {
        // Length deliberately just past two full windows so the tail is tiny
        // and the zero-padding trim is the only thing keeping the output honest.
        let n = RESAMPLE_WINDOW_SAMPLES * 2 + 7;
        let pcm: Vec<i16> = (0..n).map(|i| ((i % 400) as i16 - 200) * 40).collect();
        let wav = make_wav_bytes(&pcm, 48000);
        let out = decode_audio_bytes_shared_with_limit(Bytes::from(wav), 60.0).unwrap();
        let expected = n / 3;
        assert!(
            out.len() <= expected,
            "output {} must not exceed the ideal {expected} (padding not trimmed)",
            out.len()
        );
        assert!(
            expected - out.len() < 200,
            "output {} is too far below the ideal {expected}",
            out.len()
        );
        assert!(out.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn test_decode_16k_passthrough_unchanged() {
        // No resampler is constructed at 16 kHz, so the decoded samples must
        // survive bit-for-bit.
        let pcm: Vec<i16> = (0..16000).map(|i| ((i % 300) as i16 - 150) * 100).collect();
        let wav = make_wav_bytes(&pcm, 16000);
        let out = decode_audio_bytes_shared_with_limit(Bytes::from(wav), 60.0).unwrap();
        assert_eq!(out.len(), pcm.len());
        for (i, (&got, &want)) in out.iter().zip(&pcm).enumerate() {
            let expected = want as f32 / 32768.0;
            assert!(
                (got - expected).abs() < 1e-6,
                "sample {i}: got {got}, want {expected}"
            );
        }
    }

    #[test]
    fn test_decode_48k_stereo_output_length() {
        // 3 seconds of 48 kHz stereo -> ~48000 mono samples at 16 kHz.
        let frames = 3 * 48000;
        let mut pcm: Vec<i16> = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let v = ((i % 500) as i16 - 250) * 50;
            pcm.push(v);
            pcm.push(-v); // opposite channel; mono mix should cancel toward 0
        }
        let wav = make_wav_bytes_stereo(&pcm, 48000);
        let out = decode_audio_bytes_shared_with_limit(Bytes::from(wav), 60.0).unwrap();
        let expected = 48000_usize;
        assert!(
            out.len().abs_diff(expected) < expected / 100,
            "expected ~{expected} samples, got {}",
            out.len()
        );
        assert!(out.iter().all(|s| s.is_finite()));
    }
}
