/** Exercise the public entry's ownership/failure boundaries with isolated assets.
 * Actual native parity is tested separately through the published browser assets.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createLVChordia} from '../index.js';
import {HEADS} from '../artifacts.js';
const enc=new TextEncoder();
const bytes=value=>enc.encode(JSON.stringify(value));
const hash=value=>createHash('sha256').update(value).digest('hex');
function setup(){
 const blobs=new Map(),counts={fetch:0,create:0,run:0,release:0,inputDisposed:0,outputDisposed:0,factory:0};
 const binary=new Uint8Array(1160+288*8);new Float64Array(binary.buffer,1160,288).fill(1);
 const dataSha=hash(binary),edges=Array.from({length:101},(_,i)=>-.5+.01*i),entries=[];
 const put=(name,data)=>{const url='https://lv.test/'+name;blobs.set(url,data);return {url,sha256:hash(data)};};
 const kernels=put('dsp/plan.bin',binary);
 for(let i=0;i<100;i++){
  const zero={offset:0,length:0,dtype:'<f4'};
  const plan={sampleRate:22050,hop:512,bins:288,binIndex:i,tuning:edges[i],dataFile:'plan.bin',dataBytes:binary.byteLength,dataSha256:dataSha,
   branches:[{n_fft:2,hop:512,rows:288,window:'ones',phase:false,stage:0,startBin:0,indices:{...zero,dtype:'<u2'},indptr:{offset:0,length:289,dtype:'<u4'},real:zero,imag:zero,denominator:{offset:1160,length:288,dtype:'<f8'}}]};
  const asset=put(`dsp/plan-${i}.json`,bytes(plan));entries.push({index:i,tuning:edges[i],file:`plan-${i}.json`,metadataSha256:asset.sha256,sha256:dataSha});
 }
 const template=Array.from({length:301},()=>({array:[0,-1,-1,-1,-1,-1],name:'N'}));
 const artifacts={model:put('model.onnx',new Uint8Array([1,2,3])),dspIndex:put('dsp/manifest.json',bytes({entries,tuningEdges:edges})),chords:put('chords.json',bytes(template))};
 const wasm=put('soxr.wasm',new Uint8Array([8,9]));
 let corrupt,failCreate=false,wrongNames=false,waitFetch;
 class Tensor{constructor(type,data,dims){this.type=type;this.data=data;this.dims=dims;}dispose(){counts.inputDisposed++;}}
 const ort={Tensor,InferenceSession:{async create(){counts.create++;if(failCreate){failCreate=false;throw Error('load failed');}
  return {inputNames:['cqt'],outputNames:wrongNames?['incorrect']:HEADS.map(x=>x[0]),async run({cqt}){counts.run++;return Object.fromEntries(HEADS.map(([name,width])=>[name,{type:'float32',dims:[cqt.dims[0],width],data:new Float32Array(cqt.dims[0]*width).fill(1/width),dispose(){counts.outputDisposed++;}}]));},async release(){counts.release++;}};
 }}};
 const options={ort,artifacts,soxrWasmUrl:wasm.url,soxrWasmSha256:wasm.sha256,soxrFactory:async()=>{counts.factory++;return {};},fetch:async url=>{
  counts.fetch++;if(waitFetch&&url===artifacts.model.url)await waitFetch;
  const data=url===corrupt?new Uint8Array([0]):blobs.get(url);if(!data)return {ok:false,status:404};
  return {ok:true,arrayBuffer:async()=>Uint8Array.from(data).buffer};
 }};
 return {options,counts,artifacts,blobs,corrupt:url=>{corrupt=url;},failCreate:()=>{failCreate=true;},wrongNames:value=>{wrongNames=value;},wait:promise=>{waitFetch=promise;}};
}
const audio=()=>new Float32Array(1024);
test('rejects invalid PCM and pre-abort before downloads or model work',async()=>{
 const s=setup(),analyzer=createLVChordia(s.options);
 await assert.rejects(analyzer.analyze(new Float32Array()),/PCM/);
 await assert.rejects(analyzer.analyze(Float32Array.of(0,NaN)),/finite/);
 const controller=new AbortController();controller.abort();
 await assert.rejects(analyzer.analyze(audio(),{signal:controller.signal}),{name:'AbortError'});
 assert.equal(s.counts.fetch,0);assert.equal(s.counts.create,0);
});
test('requires SHA on model URL overrides',()=>{
 const s=setup();assert.throws(()=>createLVChordia({...s.options,artifacts:{...s.artifacts,model:{url:'https://lv.test/other'}}}),/SHA256/);
 assert.throws(()=>createLVChordia({...s.options,artifacts:{...s.artifacts,model:{url:'',sha256:s.artifacts.model.sha256}}}),/URL/);
 assert.throws(()=>createLVChordia({...s.options,executionProviders:[null]}),/provider/);
});
test('one session is reused and disposed resources reload on the next call',async()=>{
 const s=setup(),analyzer=createLVChordia(s.options);
 const first=await analyzer.analyze(audio()),second=await analyzer.analyze(audio());
 assert.deepEqual(first.chords,second.chords);assert.equal(first.frames,3);assert.equal(first.sampleRate,22050);
 assert.equal(s.counts.create,1);assert.equal(s.counts.run,2);assert.equal(s.counts.outputDisposed,12);
 await analyzer.dispose();await analyzer.dispose();assert.equal(s.counts.release,1);
 await analyzer.analyze(audio());assert.equal(s.counts.create,2);await analyzer.dispose();
});
test('corrupt model bytes are rejected before ORT creation and can retry',async()=>{
 const s=setup(),analyzer=createLVChordia(s.options);s.corrupt(s.artifacts.model.url);
 await assert.rejects(analyzer.analyze(audio()),/SHA256 mismatch/);assert.equal(s.counts.create,0);
 s.corrupt(undefined);await analyzer.analyze(audio());assert.equal(s.counts.create,1);await analyzer.dispose();
});
test('failed ORT load is retryable',async()=>{
 const s=setup(),analyzer=createLVChordia(s.options);s.failCreate();
 await assert.rejects(analyzer.analyze(audio()),/load failed/);await analyzer.analyze(audio());
 assert.equal(s.counts.create,2);await analyzer.dispose();
});
test('a wrong graph contract releases the failed session and permits retry',async()=>{
 const s=setup(),analyzer=createLVChordia(s.options);s.wrongNames(true);
 await assert.rejects(analyzer.analyze(audio()),/tensor contract/);assert.equal(s.counts.release,1);
 s.wrongNames(false);await analyzer.analyze(audio());await analyzer.dispose();
});
test('bad lazy DSP metadata cannot reach model inference or poison a retry',async()=>{
 const s=setup(),analyzer=createLVChordia(s.options);s.corrupt('https://lv.test/dsp/plan-50.json');
 await assert.rejects(analyzer.analyze(audio()),/SHA256 mismatch/);assert.equal(s.counts.run,0);
 s.corrupt(undefined);await analyzer.analyze(audio());assert.equal(s.counts.create,1);await analyzer.dispose();
});
test('overlapping analysis and disposal reject while a download is active',async()=>{
 const s=setup();let finish;const pending=new Promise(resolve=>{finish=resolve;});s.wait(pending);
 const analyzer=createLVChordia(s.options),running=analyzer.analyze(audio());
 await assert.rejects(analyzer.analyze(audio()),/busy/);await assert.rejects(analyzer.dispose(),/busy/);
 finish();await running;await analyzer.dispose();
});
test('a cancellation observed at the CQT boundary prevents model execution',async()=>{
 const s=setup(),analyzer=createLVChordia(s.options),controller=new AbortController();
 await assert.rejects(analyzer.analyze(audio(),{signal:controller.signal,onProgress:({stage})=>{if(stage==='cqt')controller.abort();}}),{name:'AbortError'});
 assert.equal(s.counts.run,0);await analyzer.analyze(audio());assert.equal(s.counts.create,1);await analyzer.dispose();
});
