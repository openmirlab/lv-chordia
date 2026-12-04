/** Native librosa hybrid CQT orchestration for the LV-Chordia JavaScript entry.
 * Sparse kernels are algorithmic universal DSP tables, never fixture features.
 * Reads: unchanged spectral.js FFT, explicit plan metadata/binary and Soxr callback.
 */
import {fft, windowFunction} from './spectral.js';

const f32=Math.fround;
export function hydratePlan(metadata,bytes){
  const types={'<u2':Uint16Array,'<u4':Uint32Array,'<f4':Float32Array,'<f8':Float64Array};
  const plan={...metadata,branches:metadata.branches.map(b=>({...b}))};
  for(const b of plan.branches)for(const key of ['indices','indptr','real','imag','denominator']){
    const v=b[key],Type=types[v.dtype];if(!Type)throw new Error('Unknown plan dtype');
    b[key]=new Type(bytes,v.offset,v.length);
  }
  return plan;
}

function branchTransform(pcm,branch){
  const {n_fft:size,hop,rows}=branch;
  const frames=1+Math.floor(pcm.length/hop);
  const result=new Float32Array(frames*rows);
  const input=new Float64Array(size);
  const window=branch.window==='hann'?windowFunction('hann',size):null;
  for(let t=0;t<frames;t++){
    const start=t*hop-size/2;
    for(let j=0;j<size;j++)input[j]=(start+j>=0&&start+j<pcm.length?pcm[start+j]:0)*(window?window[j]:1);
    const s=fft(input);
    let magnitudes;
    if(!branch.phase){
      magnitudes=new Float32Array(s.real.length);
      for(let k=0;k<magnitudes.length;k++)magnitudes[k]=Math.hypot(s.real[k],s.imag[k]);
    }
    for(let row=0;row<rows;row++){
      let re=0,im=0;
      for(let n=branch.indptr[row];n<branch.indptr[row+1];n++){
        const k=branch.indices[n],a=branch.real[n],b=branch.imag[n];
        const c=branch.phase?s.real[k]:magnitudes[k],d=branch.phase?s.imag[k]:0;
        // scipy complex64 CSR accumulates complex64 products in row index order.
        re=f32(re+f32(f32(a*c)-f32(b*d)));
        im=f32(im+f32(f32(a*d)+f32(b*c)));
      }
      re=f32(re/branch.denominator[row]);im=f32(im/branch.denominator[row]);
      result[t*rows+row]=Math.hypot(re,im);
    }
  }
  return {data:result,frames,rows};
}

export function hybridCqt(pcm,plan,resampleCallback){
  if(!(pcm instanceof Float32Array)||pcm.length<2)throw new RangeError('CQT needs float32 mono PCM with at least two samples');
  if(plan.sampleRate!==22050||plan.hop!==512||plan.bins!==288)throw new Error('Unsupported plan');
  if(typeof resampleCallback!=='function')throw new TypeError('A native-compatible Soxr resampler is required');
  const signals=[pcm];
  const lastStage=Math.max(...plan.branches.map(b=>b.stage));
  for(let i=1;i<=lastStage;i++)signals.push(resampleCallback(signals[i-1]));
  const transformed=plan.branches.map(b=>branchTransform(signals[b.stage],b));
  const frames=Math.min(...transformed.map(x=>x.frames));
  const data=new Float32Array(frames*288);
  for(let i=0;i<transformed.length;i++){
    const branch=plan.branches[i],value=transformed[i];
    for(let t=0;t<frames;t++)data.set(value.data.subarray(t*value.rows,(t+1)*value.rows),t*288+branch.startBin);
  }
  return {data,shape:[frames,288]};
}
