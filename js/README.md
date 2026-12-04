# LV-Chordia JavaScript entry

Analyze canonical audio directly in a browser with the original five-model
ensemble and default `submission` chord dictionary. JavaScript owns automatic
tuning, hybrid CQT preprocessing, ONNX inference and native-style HMM decoding.
The Python package and its bundled original checkpoints are separate and unchanged.

## Install from source

There is no published LV-Chordia npm package and no build of this runtime is
required. Clone this repository, then copy the runtime files into an application's
public assets. Use a source revision from the delivery/model-card handoff when
reproducing a release; the model metadata itself always pins an immutable HF
revision and verifies downloaded bytes.

```sh
git clone https://github.com/openmirlab/lv-chordia.git
cd lv-chordia
# Install these existing dependencies in your application, not a fictional LV npm package.
npm install --prefix /path/to/app onnxruntime-web@1.23.2 wasm-audio-resampler@2.0.0
mkdir -p /path/to/app/public/vendor/lv-chordia
cp js/*.js js/*.d.ts js/package.json js/THIRD_PARTY_NOTICES.md /path/to/app/public/vendor/lv-chordia/
cp LICENSE /path/to/app/public/vendor/lv-chordia/
node js/tools/prepare-assets.mjs \
  --package /path/to/app/node_modules/wasm-audio-resampler \
  --output /path/to/app/public/vendor/lv-chordia/assets
mkdir -p /path/to/app/public/ort
cp -R /path/to/app/node_modules/onnxruntime-web/dist/. /path/to/app/public/ort/
```

Serve the application over HTTPS or localhost. `prepare-assets.mjs` checks the
verified upstream Soxr WASM digest and adapts its loader to an ES module in the
application's assets; it does not upload a binary or change Python dependencies.
Keep the generated dependency notices with those assets. Static hosting must serve
`.mjs` as JavaScript and `.wasm` as WebAssembly. ORT loads its matching files from
`/ort/`; the Soxr files are relative to the copied LV module unless overridden.

## Analyze audio

```js
import * as ort from '/ort/ort.min.mjs';
import { createLVChordia } from '/vendor/lv-chordia/index.js';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = '/ort/';
const chords = createLVChordia({ ort });

// pcm22050 is a finite, mono Float32Array at exactly 22050 Hz.
// Decode files, downmix and resample in the host before this call.
const result = await chords.analyze(pcm22050, {
  onProgress: ({ stage, fraction }) => console.log(stage, fraction),
});
console.log(result.chords); // [{ start_time, end_time, chord }, ...]
console.log(result.probabilities.triad); // Native per-frame probabilities, not chord confidence.
await chords.dispose();
```

Models and universal DSP tables download lazily, with SHA-256 checked before use.
One analyzer reuses its loaded model, Soxr instance and selected DSP tables across
calls. `dispose()` releases the model session and drops owned runtime references;
it is idempotent and a later `analyze()` reloads. Garbage-collection timing is
host-controlled. Serialize `analyze()` and `dispose()` on each analyzer: overlapping
operations reject. Failed model/table downloads and loads can be retried.

A caller may pass `artifacts: { model, dspIndex, chords }`; every asset descriptor
requires both `url` and matching `sha256`. Lazy table metadata and kernels are
verified from the checked index. A custom `fetch`, `executionProviders`,
`soxrFactory`, `soxrWasmUrl` and matching `soxrWasmSha256` are also supported.
Overrides change the verified runtime/artifact selection and need their own
parity checks. Only the reported Chromium CPU WASM route is verified.

## Results and limits

- Input is canonical finite mono float32 PCM at 22,050 Hz, with at least two
  samples. Raw arrays do not carry a sample rate: the host must supply the right
  rate. No browser file decoder, downmixer or input resampler is provided here.
- `chords` uses the Python-compatible fields `start_time`, `end_time`, `chord`,
  rounding native interval times to two decimals. `rawChords` retains
  `[startSeconds, endSeconds, label]` before rounding. Coordinates are relative to
  the supplied input, using frame-boundary steps of `512 / 22050` seconds. The
  final interval may extend slightly beyond input duration; no extra half-window
  shift, clipping or beat snapping is applied. The grid is not accuracy evidence.
- `probabilities` holds six frame-major Float32Arrays in order triad, bass,
  seventh, ninth, eleventh and thirteenth, with widths 73/13/4/4/3/3. These are
  native ensemble-averaged head probabilities, not calibrated final-chord
  confidence. Default dictionary is 301 states including N, basic, seventh,
  suspended/extended and slash-bass chords. Other Python dictionaries were not
  newly qualified for this JS entry.
- `frames`, `frameDurationSeconds`, `durationSeconds`, `analyzedDurationSeconds`,
  `sampleRate`, `tuning` and `dictionary` state actual interpretation. Automatic
  tuning is computed from the audio, then selects one of 100 fixture-independent
  generated CQT plans; no native feature server or per-track tuning oracle is used.
- Ordinary-music validation covers seven cases from three source recordings,
  including duration variants and a repeated-source five-minute case. Silence
  and extreme low volume still differ numerically from native Torch; their final
  chord lists matching does not turn those cases into passes. No runtime
  silence/volume classifier is added. A flat-spectrum synthetic impulse also
  retains a known automatic-tuning FFT/magnitude-roundoff mismatch. Do not widen
  numerical gates or replace reference outputs to hide these limitations.
- No arbitrary chunking/streaming, mobile, WebGPU, other-browser or model-accuracy
  ranking claim follows from the measured desktop WASM evidence.

## Cancellation and execution

`analyze(audio, { signal })` accepts an AbortSignal and checks it around downloads,
tuning, CQT, inference and decoding. Asset fetches receive it. Cancellation rejects
with `AbortError`; an accepted cancellation suppresses the result and the analyzer
can be reused. Synchronous tuning/CQT/HMM work and an already running ORT call
cannot be interrupted mid-operation by this API. The Promise alone does not make
all preprocessing nonblocking. A host may isolate work in a Worker, but Worker
execution is not a verified route until its own release receipt says so.

## Verification and reproduction

Run `node --test js/tests/*.test.js` for public-entry validation, integrity,
retry, session ownership, disposal and cooperative cancellation tests. TypeScript
consumers are exercised by `js/tests/types.ts` with the actual ORT declaration.

For the declaration check in an application with the dependencies above, copy the
small test into the copied runtime so TypeScript resolves the application's actual
ORT declaration, then run:

```sh
mkdir -p /path/to/app/public/vendor/lv-chordia/tests
cp js/tests/types.ts /path/to/app/public/vendor/lv-chordia/tests/
npx --yes --package typescript@7.0.2 tsc --noEmit --strict --target ES2022 \
  --module NodeNext --moduleResolution NodeNext --lib ES2022,DOM \
  /path/to/app/public/vendor/lv-chordia/tests/types.ts
```

The optional Python exporter uses tool-only ONNX dependencies, a separate export
copy and fresh unpatched native CQTV2/five-model/HMM references. Its output graph
still accepts CQT float32 `[frames,288]`, while the JS entry supplies that CQT.
The only model rewrite is native-style InstanceNorm arithmetic in the export copy;
ordinary Python inference/checkpoints are untouched. A failed numeric gate leaves
the previous destination intact. The complete selected verification requires the
two documented licensed source files in the fixture cache; they are not published
with model assets.

```sh
uv run --extra onnx python tools/export_onnx.py /path/to/artifacts \
  --fixture-cache /path/to/licensed-librosa-cache \
  --verification-dir /path/to/native-reference-arrays
node tools/prepare_js_consumer.mjs --output /path/to/consumer \
  --artifacts /path/to/artifacts --verification /path/to/native-reference-arrays \
  --ort-dist /path/to/app/node_modules/onnxruntime-web/dist \
  --soxr-package /path/to/app/node_modules/wasm-audio-resampler
uv run --no-project --python 3.12 python tools/browser/serve.py \
  --root /path/to/consumer --port 8814
```

Open `http://localhost:8814/` with the installed browser tooling. The page loads
the copied library from PCM through final results, compares independent native
arrays/intervals, then checks reuse, disposal/reload, pre-abort, corrupted model
refusal and retry. `?hosted=1` exercises the library's pinned published defaults
instead of the local staged artifact descriptors. Native arrays are comparison
inputs only. The server writes `entry-verification.json` in the disposable
consumer directory; do not repeatedly reload a running long case after a CDP
command timeout.

## Published browser verification

The fresh source-copy Chromium/ORT-Web 1.23.2 CPU-WASM run uses the default
[OpenMIRLab HF artifacts](https://huggingface.co/openmirlab/lv-chordia-onnx)
and independently loaded unpatched native references: all seven approved music
cases pass, all six head argmax decisions agree, and all 190 raw/public chord
intervals match exactly. Maximum probability difference is 1.91e-6 (gate 1e-4).
The suite also passes reuse, dispose/reload, pre-abort, corrupt-model refusal
before ORT creation and successful retry. Corruption modifies one byte only after
verifying the actual HF model download against its pinned SHA-256.

The repeated-source 300-second case took 32.30 seconds in that single desktop
Chromium/WASM run; this is an observed workload time, not a platform performance
guarantee. Browser receipts retain requested/final origin and path, response
status/type and per-case timing; redirected CDN query strings are omitted.
Silence/very quiet numerical parity and synthetic impulse tuning remain the
separate known limits above. This delivery hosts model files, not an HTTP
inference service.

## Licenses

Original model/code: Music X Lab, MIT. Frontend orchestration: librosa ISC.
FFT adaptation: audiorective MIT. The separately installed Soxr wrapper is MIT;
its compiled libsoxr dependency is LGPL-2.1-or-later. These are separate licenses,
not a blanket MIT grant for the complete runtime. See `THIRD_PARTY_NOTICES.md`
and generated dependency notices. If redistributing prepared LGPL binaries,
preserve required notices and the corresponding-source/rebuild/replacement route.
No new npm package, hosted inference endpoint or Python weight-migration promise
is made by the JS entry.
