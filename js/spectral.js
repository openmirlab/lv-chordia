/** Reference numeric implementation extracted from audiorective, MIT.
 * Source: 399872077ae2800f98a53885e8662cb24c38da12; see THIRD_PARTY_NOTICES.md.
 */
class SpectrumArgumentError extends RangeError {
  /** The name of the offending argument, for example `fftSize` or `hop`. */
  argument;
  constructor(argument, message) {
    super(message);
    this.name = "SpectrumArgumentError";
    this.argument = argument;
  }
}
const isPowerOfTwo = (n) => Number.isInteger(n) && n >= 2 && (n & n - 1) === 0;
function assertSize(name, size) {
  if (!isPowerOfTwo(size) || size > 65536) throw new SpectrumArgumentError(name, `${name} must be a power of two from 2 to 65536, got ${size}.`);
}
function windowFunction(kind, length, periodic = true) {
  if (!Number.isInteger(length) || length < 1)
    throw new SpectrumArgumentError("length", `length must be a whole number of at least 1, got ${length}.`);
  const out = new Float64Array(length);
  const period = periodic ? length : Math.max(length - 1, 1);
  for (let i = 0; i < length; i++) {
    const x = 2 * Math.PI * i / period;
    switch (kind) {
      case "hann":
        out[i] = 0.5 - 0.5 * Math.cos(x);
        break;
      case "hamming":
        out[i] = 0.54 - 0.46 * Math.cos(x);
        break;
      case "blackman":
        out[i] = 0.42 - 0.5 * Math.cos(x) + 0.08 * Math.cos(2 * x);
        break;
      case "rectangular":
        out[i] = 1;
        break;
    }
  }
  return out;
}
const plans = /* @__PURE__ */ new Map();
function planFor(size) {
  let plan = plans.get(size);
  if (plan) return plan;
  const reverse = new Uint32Array(size);
  const cos = new Float64Array(size / 2);
  const sin = new Float64Array(size / 2);
  const bits = Math.log2(size);
  for (let i = 0; i < size; i++) {
    let r = 0;
    for (let b = 0; b < bits; b++) if (i & 1 << b) r |= 1 << bits - 1 - b;
    reverse[i] = r;
  }
  for (let i = 0; i < size / 2; i++) {
    cos[i] = Math.cos(2 * Math.PI * i / size);
    sin[i] = -Math.sin(2 * Math.PI * i / size);
  }
  plan = { size, reverse, cos, sin };
  plans.set(size, plan);
  return plan;
}
function transform(plan, re, im) {
  const n = plan.size;
  for (let i = 0; i < n; i++) {
    const j = plan.reverse[i];
    if (j > i) {
      let tmp = re[i];
      re[i] = re[j];
      re[j] = tmp;
      tmp = im[i];
      im[i] = im[j];
      im[j] = tmp;
    }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = n / size;
    for (let start = 0; start < n; start += size) {
      for (let k = 0; k < half; k++) {
        const a = start + k;
        const b = a + half;
        const c = plan.cos[k * step];
        const d = plan.sin[k * step];
        const tr = re[b] * c - im[b] * d;
        const ti = re[b] * d + im[b] * c;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
      }
    }
  }
}
function fft(frame) {
  const size = frame.length;
  assertSize("frame.length", size);
  const re = new Float64Array(size);
  const im = new Float64Array(size);
  for (let i = 0; i < size; i++) re[i] = frame[i];
  transform(planFor(size), re, im);
  const bins = size / 2 + 1;
  const real = new Float32Array(bins);
  const imag = new Float32Array(bins);
  const magnitude = new Float32Array(bins);
  for (let k = 0; k < bins; k++) {
    real[k] = re[k];
    imag[k] = im[k];
    magnitude[k] = Math.hypot(re[k], im[k]);
  }
  return { real, imag, magnitude };
}
function reflect(index, length) {
  if (length === 1) return 0;
  const period = 2 * (length - 1);
  const i = (index % period + period) % period;
  return i < length ? i : period - i;
}
function createStft(size, hop, window) {
  assertSize("fftSize", size);
  if (!Number.isInteger(hop) || hop < 1) throw new SpectrumArgumentError("hop", `hop must be a whole number of samples of at least 1, got ${hop}.`);
  const weights = typeof window === "string" ? windowFunction(window, size) : window;
  const plan = planFor(size);
  const re = new Float64Array(size);
  const im = new Float64Array(size);
  const bins = size / 2 + 1;
  return {
    size,
    bins,
    frameCount: (samples) => samples === 0 ? 0 : 1 + Math.floor(samples / hop),
    magnitudes(signal, frame, out) {
      const start = frame * hop - size / 2;
      for (let i = 0; i < size; i++) {
        const index = start + i;
        re[i] = (index >= 0 && index < signal.length ? signal[index] : signal[reflect(index, signal.length)]) * weights[i];
        im[i] = 0;
      }
      transform(plan, re, im);
      for (let k = 0; k < bins; k++) out[k] = Math.hypot(re[k], im[k]);
    }
  };
}
const hzToMel = (hz) => hz < 1e3 ? hz / (200 / 3) : 15 + Math.log(hz / 1e3) / (Math.log(6.4) / 27);
const melToHz = (mel) => mel < 15 ? mel * (200 / 3) : 1e3 * Math.exp(Math.log(6.4) / 27 * (mel - 15));
function melFilters(bins, bands, sampleRate, minHz, maxHz) {
  const lo = hzToMel(minHz);
  const hi = hzToMel(maxHz);
  const edges = [];
  for (let i = 0; i < bands + 2; i++) edges.push(melToHz(lo + (hi - lo) * i / (bands + 1)));
  const filters = [];
  for (let m = 0; m < bands; m++) {
    const [left, centre, right] = [edges[m], edges[m + 1], edges[m + 2]];
    const weights = [];
    let first = -1;
    for (let k = 0; k < bins; k++) {
      const hz = k * sampleRate / 2 / (bins - 1);
      const w = Math.max(0, Math.min((hz - left) / (centre - left), (right - hz) / (right - centre)));
      if (w > 0) {
        if (first < 0) first = k;
        weights.push(w);
      } else if (first >= 0) break;
    }
    filters.push({ first: Math.max(first, 0), weights: Float64Array.from(weights), centre });
  }
  return filters;
}
export {
  SpectrumArgumentError,
  createStft,
  fft,
  hzToMel,
  melFilters,
  melToHz,
  windowFunction
};
