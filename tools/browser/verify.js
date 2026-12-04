/** Exercise the installed/copied public entry, not a second frontend/model implementation.
 * Gold arrays are consumed only after inference to compare native output fields.
 * Reads: public JS entry, independent export references and explicit local/hosted assets.
 */
import {createLVChordia,ARTIFACTS} from './vendor/lv-chordia/index.js';
const params=new URLSearchParams(location.search),hosted=params.has('hosted');
const HEADS=['triad','bass','seventh','ninth','eleventh','thirteenth'];
const status=document.getElementById('status');
const json=async p=>(await fetch(p)).json();
const floats=async p=>new Float32Array(await(await fetch(p)).arrayBuffer());
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const argmax=(a,o,n)=>{let k=0;for(let i=1;i<n;i++)if(a[o+i]>a[o+k])k=i;return k;};
function compare(result,expected,item){
 const errors=[],mismatches=[];
 for(let i=0;i<6;i++){
  const actual=result.probabilities[HEADS[i]],gold=expected[i],width=item.head_shapes[i][1];
  if(actual.length!==gold.length)throw Error('Output shape mismatch');
  let max=0,count=0;
  for(let j=0;j<actual.length;j++){if(!Number.isFinite(actual[j]))throw Error('Nonfinite output');max=Math.max(max,Math.abs(actual[j]-gold[j]));}
  for(let row=0;row<item.shape[0];row++)if(argmax(actual,row*width,width)!==argmax(gold,row*width,width))count++;
  errors.push(max);mismatches.push(count);
 }
 const publicChords=item.raw_chords.map(([s,e,chord])=>({start_time:Number(s.toFixed(2)),end_time:Number(e.toFixed(2)),chord}));
 return {maxAbs:Math.max(...errors),headMaxAbs:errors,argmaxMismatchFrames:mismatches,
  rawChordsEqual:equal(result.rawChords,item.raw_chords),publicChordsEqual:equal(result.chords,publicChords),intervals:item.raw_chords.length,
  pass:Math.max(...errors)<=1e-4&&!mismatches.some(Boolean)&&equal(result.rawChords,item.raw_chords)&&equal(result.chords,publicChords)};
}
async function save(){status.textContent=JSON.stringify(window.result,null,2);await fetch('/receipt',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(window.result)});}
window.done=false;window.result={state:'running',browser:navigator.userAgent,ort:'1.23.2',provider:'wasm',threads:1,hosted,scope:'Copied public JS entry from canonical22050Hz PCM through CQT/model/HMM; native gold is comparison only',fixtures:[]};
try{
 ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./ort/',location.href).href;
 const reference=await json('./gold/reference.json');
 let artifacts=hosted?ARTIFACTS:await json('./local-artifacts.json');
 if(!artifacts)throw Error('Published HF metadata is not configured yet');
 if(!hosted)artifacts=Object.fromEntries(Object.entries(artifacts).map(([key,value])=>[key,{...value,url:new URL(value.url,location.href).href}]));
 const counts={sessions:0,releases:0,fetch:0};
 const network=[];
 const digest=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
 async function assetFetch(url,init){
  counts.fetch++;
  const response=await fetch(url,init),requested=new URL(url,location.href),final=new URL(response.url||url,location.href);
  // Keep paths and response classes only; redirected CDN query strings may carry signed credentials.
  network.push({origin:requested.origin,path:requested.pathname,status:response.status,type:response.type,
   finalOrigin:final.origin,finalPath:final.pathname});
  return response;
 }
 window.result.network=network;
 const runtime={Tensor:ort.Tensor,InferenceSession:{async create(...args){counts.sessions++;const session=await ort.InferenceSession.create(...args);return {inputNames:session.inputNames,outputNames:session.outputNames,run:session.run.bind(session),release:async()=>{counts.releases++;await session.release();}};}}};
 const options={ort:runtime,artifacts,fetch:assetFetch};
 const analyzer=createLVChordia(options);
 const cases=params.has('known')?reference.cases.filter(x=>x.expectedPass===false):reference.cases;
 if(!cases.length)throw Error('No selected verification cases');
 for(const item of cases){
  status.textContent=item.name;
  const pcm=await floats('./gold/'+item.name+'.pcm.f32');
  const expected=await Promise.all(HEADS.map(head=>floats('./gold/'+item.name+'.'+head+'.f32')));
  const started=performance.now(),result=await analyzer.analyze(pcm),analysisMs=performance.now()-started;
  const parity=compare(result,expected,item);
  window.result.fixtures.push({name:item.name,samples:pcm.length,durationSeconds:pcm.length/22050,analysisMs,...parity,expectedPass:item.expectedPass??true,expectedStateObserved:parity.pass===(item.expectedPass??true)});await save();
 }
 const first=reference.cases[0],pcm=await floats('./gold/'+first.name+'.pcm.f32');
 const before=counts.sessions;const repeated=await analyzer.analyze(pcm);if(counts.sessions!==before)throw Error('Session not reused');
 await analyzer.dispose();await analyzer.dispose();await analyzer.analyze(pcm);if(counts.sessions!==before+1)throw Error('Dispose did not permit reload');await analyzer.dispose();
 const idle=createLVChordia(options),controller=new AbortController();controller.abort();const fetchBefore=counts.fetch;
 let preAbort=false;try{await idle.analyze(pcm,{signal:controller.signal});}catch(error){preAbort=error.name==='AbortError';}
 if(!preAbort||counts.fetch!==fetchBefore)throw Error('Pre-abort reached asset work');
 let corrupt=true,integrity=false;
 const broken=createLVChordia({...options,fetch:async(url,init)=>{const response=await assetFetch(url,init);
  if(corrupt&&url===artifacts.model.url){
   if(!response.ok)throw Error('Cannot test corruption without the real model download');
   const bytes=new Uint8Array(await response.arrayBuffer()),originalSha256=await digest(bytes);
   if(originalSha256!==artifacts.model.sha256)throw Error('Original model download is not the pinned graph');
   bytes[Math.floor(bytes.length/2)]^=1;
   window.result.corruption={downloadedRealModel:true,originalSha256,alteredSha256:await digest(bytes),bytes:bytes.length};
   return new Response(bytes,{status:200,headers:{'Content-Type':'application/octet-stream'}});
  }
  return response;}});
 const sessionsBefore=counts.sessions;
 try{await broken.analyze(pcm);}catch(error){integrity=/SHA256 mismatch/.test(String(error));}
 if(!integrity||counts.sessions!==sessionsBefore)throw Error('Corrupt bytes reached ORT');
 corrupt=false;await broken.analyze(pcm);await broken.dispose();
 window.result.lifecycle={sessionReuse:true,disposeReload:true,preAbort:true,integrityRefusal:true,retryAfterIntegrityFailure:true,counts};
 window.result.runtime=await json('./copied-runtime.json');
 window.result.assets=artifacts;
 window.result.allExpectedStatesObserved=window.result.fixtures.every(x=>x.expectedStateObserved);
 window.result.approvedCaseCount=window.result.fixtures.filter(x=>x.expectedPass).length;
 window.result.knownLimitCaseCount=window.result.fixtures.filter(x=>!x.expectedPass).length;
 window.result.approvedPasses=window.result.fixtures.filter(x=>x.expectedPass).every(x=>x.pass);
 window.result.state='completed';await save();
}catch(error){window.result.state='failed';window.result.error=String(error);window.result.stack=error.stack;await save();}
window.done=true;
