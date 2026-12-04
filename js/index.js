/** Reusable canonical-PCM LV-Chordia inference with lazy, verified model ownership.
 * The host supplies ORT and serves a separately installed Soxr runtime dependency.
 * Reads: pinned artifacts, native frontend/decoder, asset verification and Soxr C API.
 */
import {ARTIFACTS,HEADS} from './artifacts.js';
import {descriptor,verifiedBytes,parseJson,planLoader,checkAbort} from './assets.js';
import {estimateTuning} from './tuning.js';
import {hybridCqt} from './cqt.js';
import {decodeRaw} from './decoder.js';
import {createSoxr,SOXR_WASM_SHA256} from './soxr.js';
export {ARTIFACTS} from './artifacts.js';
export const SAMPLE_RATE=22050;
const FRAME_SECONDS=512/SAMPLE_RATE;
const nextTask=()=>new Promise(resolve=>setTimeout(resolve,0));

export function createLVChordia({ort,artifacts=ARTIFACTS,fetch:fetchAsset=globalThis.fetch,
  executionProviders=['wasm'],soxrFactory,soxrWasmUrl=new URL('./assets/soxr.wasm',import.meta.url).href,
  soxrWasmSha256=SOXR_WASM_SHA256,onProgress}={}) {
  if(!ort?.InferenceSession?.create||typeof ort.Tensor!=='function') throw new TypeError('Supply an ONNX Runtime instance');
  if(typeof fetchAsset!=='function') throw new TypeError('Supply fetch for model/runtime assets');
  const sources={model:descriptor(artifacts?.model,'Model'),dspIndex:descriptor(artifacts?.dspIndex,'DSP index'),
    chords:descriptor(artifacts?.chords,'Chord dictionary'),soxr:descriptor({url:soxrWasmUrl,sha256:soxrWasmSha256},'Soxr WASM')};
  const factory=soxrFactory??(async options=>{
    const module=await import('./assets/soxr-factory.mjs');
    return module.default(options);
  });
  if(typeof factory!=='function') throw new TypeError('soxrFactory must be a function');
  if(!Array.isArray(executionProviders)||executionProviders.length===0||!executionProviders.every(x=>typeof x==='string'&&x.length)) throw new TypeError('executionProviders must contain provider names');
  if(onProgress!==undefined&&typeof onProgress!=='function') throw new TypeError('onProgress must be a function');
  let ready,busy=false;
  async function load(signal,progress) {
    progress?.({stage:'model',fraction:0});
    const [model,indexBytes,chordBytes,wasm]=await Promise.all(Object.values(sources).map(asset=>verifiedBytes(asset,fetchAsset,signal)));
    checkAbort(signal);
    const index=parseJson(indexBytes),template=parseJson(chordBytes);
    if(!Array.isArray(template)||template.length!==301||template.some(x=>!Array.isArray(x.array)||x.array.length!==6||typeof x.name!=='string'))
      throw new Error('Expected the native submission chord dictionary');
    const session=await ort.InferenceSession.create(new Uint8Array(model),{executionProviders});
    try {
      if(JSON.stringify(session.inputNames)!=='["cqt"]'||JSON.stringify(session.outputNames)!==JSON.stringify(HEADS.map(x=>x[0])))
        throw new Error('LV tensor contract must expose cqt and the six native probability heads');
      const resample=await createSoxr(factory,wasm,{expectedSha256:sources.soxr.sha256});
      const plan=planLoader(index,sources.dspIndex.url,fetchAsset);
      checkAbort(signal);
      progress?.({stage:'model',fraction:1});
      return {session,resample,plan,template};
    } catch(error) {await session.release();throw error;}
  }
  return {
    async analyze(audio,{signal,onProgress:progress=onProgress}={}) {
      if(busy) throw new Error('LV-Chordia is busy; serialize analyze and dispose calls');
      if(progress!==undefined&&typeof progress!=='function') throw new TypeError('onProgress must be a function');
      if(!(audio instanceof Float32Array)||audio.length<2) throw new TypeError('Expected nonempty mono float32 PCM at 22050 Hz');
      checkAbort(signal);
      for(const value of audio) if(!Number.isFinite(value)) throw new TypeError('PCM must be finite');
      busy=true;
      let input,outputs;
      try {
        if(!ready) ready=await load(signal,progress);
        checkAbort(signal);
        progress?.({stage:'tuning',fraction:0});
        checkAbort(signal);
        const tuning=estimateTuning(audio);
        const plan=await ready.plan(tuning.binIndex,signal);
        await nextTask();checkAbort(signal);
        progress?.({stage:'cqt',fraction:0});
        checkAbort(signal);
        const features=hybridCqt(audio,plan,ready.resample);
        await nextTask();checkAbort(signal);
        progress?.({stage:'inference',fraction:0});
        checkAbort(signal);
        input=new ort.Tensor('float32',features.data,features.shape);
        outputs=await ready.session.run({cqt:input});
        checkAbort(signal);
        const rows=features.shape[0],heads=HEADS.map(([name,width])=>{
          const tensor=outputs[name];
          if(tensor?.type!=='float32'||!(tensor.data instanceof Float32Array)||
             JSON.stringify(tensor.dims)!==JSON.stringify([rows,width])||tensor.data.length!==rows*width)
            throw new Error(`Invalid LV ${name} output`);
          for(const value of tensor.data) if(!Number.isFinite(value)||value<0||value>1) throw new Error('Invalid LV probability');
          return new Float32Array(tensor.data);
        });
        await nextTask();checkAbort(signal);
        progress?.({stage:'decoding',fraction:0});
        checkAbort(signal);
        const rawChords=decodeRaw(heads,HEADS.map(([,width])=>[rows,width]),ready.template);
        const chords=rawChords.map(([s,e,chord])=>({start_time:Number(s.toFixed(2)),end_time:Number(e.toFixed(2)),chord}));
        checkAbort(signal);
        progress?.({stage:'complete',fraction:1});
        return {chords,rawChords,probabilities:Object.fromEntries(HEADS.map(([name],i)=>[name,heads[i]])),
          frames:rows,frameDurationSeconds:FRAME_SECONDS,durationSeconds:audio.length/SAMPLE_RATE,
          analyzedDurationSeconds:rows*FRAME_SECONDS,sampleRate:SAMPLE_RATE,tuning:tuning.tuning,dictionary:'submission'};
      } finally {
        input?.dispose?.();
        for(const tensor of new Set(Object.values(outputs??{}))) tensor.dispose?.();
        busy=false;
      }
    },
    async dispose() {
      if(busy) throw new Error('LV-Chordia is busy; await the current operation first');
      busy=true;
      const previous=ready;ready=undefined;
      try {await previous?.session.release();} finally {busy=false;}
    },
  };
}
