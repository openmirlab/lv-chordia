/* Verified Soxr-HQ browser boundary, extracted from the prior diagnostic.
 * Reads: author's released wasm-audio-resampler 2.0.0 C-API exports.
 * The MIT wrapper and LGPL libsoxr have separate notices; no binary is vendored.
 */
export const SOXR_WASM_SHA256 = '8ba2dbc5fcb132feb603ef0393b9bee4dba8bf7d5ce45ed6da21ec119586b207';
export async function createSoxr(factory, wasmBytes, {expectedSha256=SOXR_WASM_SHA256}={}) {
  const digest = [...new Uint8Array(await crypto.subtle.digest('SHA-256', wasmBytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
  if (digest !== expectedSha256) throw new Error('Soxr binary identity mismatch');
  const module = await factory({wasmBinary:new Uint8Array(wasmBytes)});
  return (input) => resample(module, input);
}

function resample(module, input) {
  if (!(input instanceof Float32Array) || input.length < 1) throw new Error('Expected nonempty float32 PCM');
  const alloc=n=>module._malloc(n), free=p=>module._free(p);
  const io=alloc(module._sizeof_soxr_io_spec_t()), q=alloc(module._sizeof_soxr_quality_spec_t()), err=alloc(4), id=alloc(4), od=alloc(4);
  module._soxr_io_spec(io,0,0);
  module._soxr_quality_spec(q,4,0);
  const state=module._soxr_create(2,1,1,err,io,q,0);
  const ep=module.getValue(err,'i32');
  if(ep) throw new Error(module.AsciiToString(ep));
  const cap=Math.ceil(input.length/2)+8192, ip=alloc(input.byteLength), op=alloc(cap*4);
  module.HEAPF32.set(input,ip/4);
  const blocks=[];
  try {
    let error=module._soxr_process(state,ip,input.length,id,op,cap,od);
    if(error) throw new Error(module.AsciiToString(error));
    if(module.getValue(id,'i32')!==input.length) throw new Error('Input was not fully consumed');
    let count=module.getValue(od,'i32');
    blocks.push(module.HEAPF32.slice(op/4,op/4+count));
    for(let n=0;n<4;n++) {
      error=module._soxr_process(state,0,0,id,op,cap,od);
      if(error) throw new Error(module.AsciiToString(error));
      count=module.getValue(od,'i32');
      blocks.push(module.HEAPF32.slice(op/4,op/4+count));
      if(!count) break;
      if(n===3) throw new Error('Flush failed to terminate');
    }
    const result=new Float32Array(Math.ceil(input.length/2));
    let offset=0;
    for(const b of blocks) {
      result.set(b.subarray(0,Math.max(0,result.length-offset)),offset);
      offset+=b.length;
      if(offset>=result.length) break;
    }
    for(let n=0;n<result.length;n++) result[n]=result[n]/Math.sqrt(.5);
    return result;
  } finally {
    module._soxr_delete(state);
    for(const p of [io,q,err,id,od,ip,op]) free(p);
  }
}
