/** LV native automatic-tuning estimator, ported from librosa 0.11.0 (ISC).
 * Reuses the existing audiorective-derived FFT (MIT), without DOM or providers.
 * Reads: spectral.mjs; no tuning or fixture metadata supplied by the caller.
 */
import { fft, windowFunction } from './spectral.js';
const F = Math.fround;
const FFT_SIZE = 2048;
const HOP = 512;
const HANN = windowFunction('hann', FFT_SIZE);
const EDGES = Float64Array.from({ length: 101 }, (_, i) => -0.5 + i * 0.01);

/** Return native 100-bin tuning decision for canonical mono float32 PCM.
 * Empty/no-peak input yields tuning zero, matching native empty-frequency fallback.
 * Audio frame padding is centered constant zero, rather than reflected padding.
 */
export function estimateTuning(pcm, sr = 22050) {
  if (!(pcm instanceof Float32Array)) throw new TypeError('PCM must be Float32Array');
  if (!Number.isFinite(sr) || sr <= 0) throw new RangeError('Sample rate must be positive');
  const peaks = [];
  const frame = new Float64Array(FFT_SIZE);
  const magnitude = new Float32Array(FFT_SIZE / 2 + 1);
  const frames = 1 + Math.floor(pcm.length / HOP);
  for (let t = 0; t < frames; t++) {
    const begin = t * HOP - FFT_SIZE / 2;
    for (let i = 0; i < FFT_SIZE; i++) {
      const index = begin + i;
      const sample = index < 0 || index >= pcm.length ? 0 : pcm[index];
      if (!Number.isFinite(sample)) throw new RangeError('PCM contains a nonfinite sample');
      frame[i] = sample * HANN[i];
    }
    const { real, imag } = fft(frame);
    let maximum = 0;
    for (let i = 0; i < magnitude.length; i++) {
      magnitude[i] = Math.hypot(real[i], imag[i]);
      maximum = Math.max(maximum, magnitude[i]);
    }
    collectFramePeaks(magnitude, sr, peaks, maximum);
  }
  return summarizePeaks(peaks, frames);
}

function collectFramePeaks(magnitude, sr, peaks, maximum) {
  const first = Math.ceil(150 * FFT_SIZE / sr);
  const end = Math.min(magnitude.length - 1, Math.ceil(Math.min(4000, sr / 2) * FFT_SIZE / sr));
  const threshold = F(0.1 * maximum);
  for (let k = first; k < end; k++) {
    const left = magnitude[k - 1], mid = magnitude[k], right = magnitude[k + 1];
    // librosa localmax: strict left, nonstrict right after thresholding.
    if (!(mid > threshold && mid > left && mid >= right)) continue;
    // Numba's float32 stencil performs the neighboring sum/difference in
    // float32, then literal division/multiplication in double, before cast.
    const a = F(right + left) - 2 * mid;
    const b = F(right - left) / 2;
    const shift = Math.abs(b) >= Math.abs(a) ? 0 : F(-b / a);
    const avg = F(F(right - left) / 2);
    const skew = F(F(0.5 * avg) * shift);
    const pitch = F((k + shift) * sr / FFT_SIZE);
    const mag = F(mid + skew);
    if (pitch > 0) peaks.push([pitch, mag]);
  }
}

function summarizePeaks(peaks, frames) {
  if (peaks.length === 0) return { tuning: 0, binIndex: 50, peakCount: 0, selectedPeakCount: 0, histogram: Array(100).fill(0), frames };
  const ordered = peaks.map(x => x[1]).sort((a, b) => a - b);
  const middle = Math.floor(ordered.length / 2);
  const median = ordered.length % 2 ? ordered[middle] : F(F(ordered[middle - 1] + ordered[middle]) / 2);
  const histogram = Array(100).fill(0);
  let selected = 0;
  for (const [pitch, mag] of peaks) {
    if (mag < median) continue;
    selected++;
    const octave = F(Math.log2(F(pitch / 27.5)));
    const scaled = F(36 * octave);
    let residual = F(scaled % 1);
    if (residual >= 0.5) residual = F(residual - 1);
    let lo = 0, hi = EDGES.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (residual < EDGES[mid]) hi = mid; else lo = mid + 1;
    }
    const index = residual === EDGES[100] ? 99 : lo - 1;
    if (index >= 0 && index < 100) histogram[index]++;
  }
  let binIndex = 0;
  for (let i = 1; i < histogram.length; i++) if (histogram[i] > histogram[binIndex]) binIndex = i;
  return { tuning: EDGES[binIndex], binIndex, peakCount: peaks.length, selectedPeakCount: selected, histogram, frames };
}

/** Diagnostic seam: isolate FFT roundoff using independently captured magnitudes. */
export function estimateTuningFromMagnitudeFrames(magnitudes, sr = 22050) {
  const bins = FFT_SIZE / 2 + 1;
  if (!(magnitudes instanceof Float32Array) || magnitudes.length % bins) throw new TypeError("Expected frame-major float32 magnitudes");
  const peaks = [], frames = magnitudes.length / bins;
  for (let t = 0; t < frames; t++) {
    const frame = magnitudes.subarray(t * bins, (t + 1) * bins);
    let maximum = 0; for (const value of frame) maximum = Math.max(maximum, value);
    collectFramePeaks(frame, sr, peaks, maximum);
  }
  return summarizePeaks(peaks, frames);
}
