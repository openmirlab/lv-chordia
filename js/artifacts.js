/** Immutable published artifact metadata. Reads: verified HF publication receipt. */
const REPOSITORY = 'openmirlab/lv-chordia-onnx';
const REVISION = '30ca3b290eeed981539a6c8a757da18613972b21';
const asset = (file, sha256) => Object.freeze({
  url: `https://huggingface.co/${REPOSITORY}/resolve/${REVISION}/${file}`, sha256,
});
export const ARTIFACTS = Object.freeze({
  model: asset('lv_chordia.onnx', '3ab5f4ca5c2a9434e7acba195ba268b9d6e3c6bd6fe801f3fb5351b42358bfc0'),
  dspIndex: asset('dsp/manifest.json', 'a3b8a5b7043c757e8718192ee974d63dd3c458b36b1b7263dbf9f416bb8cad9c'),
  chords: asset('chords.json', '8f5d25b694fc4e581e6a0d6cd9f07648dae2a2e1926a9d3287baaa4a76b62b0b'),
});
export const HEADS = Object.freeze([
  ['triad', 73], ['bass', 13], ['seventh', 4], ['ninth', 4], ['eleventh', 3], ['thirteenth', 3],
]);
