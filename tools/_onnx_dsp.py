"""Export fixture-independent native librosa hybrid-CQT sparse DSP plans.

Reads: librosa 0.11 native helper functions; no audio or learned model parameters.
Every one of the default estimator's 100 histogram bins gets its own exact plan.
"""
import argparse, importlib, json, hashlib, warnings
from pathlib import Path
import numpy as np
import librosa

cq = importlib.import_module('librosa.core.constantq')

def export_plan(tuning, index, output):
    responses, length_calls = [], []
    old_response, old_lengths = cq.__cqt_response, cq.filters.wavelet_lengths
    def response(y, n_fft, hop_length, fft_basis, mode, window='ones', phase=True, dtype=None):
        basis = fft_basis.tocsr(copy=True)
        responses.append({'n_fft':int(n_fft),'hop':int(hop_length),'input_samples':len(y),'window':window,'phase':bool(phase),'basis':basis})
        return np.ones((basis.shape[0], 1+len(y)//hop_length), dtype=dtype)
    def lengths(*args, **kwargs):
        result = old_lengths(*args, **kwargs)
        length_calls.append({'sr':kwargs.get('sr'), 'lengths':result[0].copy()})
        return result
    try:
        cq.__cqt_response, cq.filters.wavelet_lengths = response, lengths
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            librosa.hybrid_cqt(np.zeros(8192,np.float32), sr=22050, hop_length=512,
                fmin=librosa.note_to_hz('F#0'), n_bins=288, bins_per_octave=36, tuning=tuning)
    finally:
        cq.__cqt_response, cq.filters.wavelet_lengths = old_response, old_lengths
    assert len(responses)==8 and not responses[0]['phase'] and all(x['phase'] for x in responses[1:])
    pseudo_bins=responses[0]['basis'].shape[0]
    full_bins=288-pseudo_bins
    full_lengths=length_calls[-1]['lengths']
    assert len(full_lengths)==full_bins and length_calls[-1]['sr']==11025
    plan={'schema':1,'tuning':float(tuning),'binIndex':index,'sampleRate':22050,'hop':512,'bins':288,
          'fullBins':full_bins,'pseudoBins':pseudo_bins,'earlyDownsamples':1,'branches':[]}
    chunks=[];offset=0;end=full_bins
    def store(arr, dtype):
        nonlocal offset
        arr=np.asarray(arr,dtype=dtype).ravel(); align=np.dtype(dtype).itemsize
        padding=(-offset)%align
        if padding:chunks.append(bytes(padding));offset+=padding
        info={'offset':offset,'length':arr.size,'dtype':np.dtype(dtype).str}
        block=arr.tobytes();chunks.append(block);offset+=len(block)
        return info
    for i,r in enumerate(responses):
        b=r.pop('basis'); rows=b.shape[0]
        if i==0:
            start=full_bins
            denom=np.full(rows,np.sqrt(r['n_fft']),dtype=np.float64)
            stage=0
        else:
            start=end-rows;end-=rows
            denom=np.sqrt(full_lengths[start:start+rows])
            stage=i
        branch={k:v for k,v in r.items() if k!='input_samples'}
        branch.update({'stage':stage,'startBin':start,'rows':rows,'indices':store(b.indices,'<u2'),
            'indptr':store(b.indptr,'<u4'),'real':store(b.data.real,'<f4'),
            'imag':store(b.data.imag if np.iscomplexobj(b.data) else np.zeros(len(b.data)),'<f4'),
            'denominator':store(denom,'<f8')})
        plan['branches'].append(branch)
    assert end==0
    raw=b''.join(chunks);name=f'plan-{index:02d}'
    plan['dataFile']=name+'.bin';plan['dataBytes']=len(raw);plan['dataSha256']=hashlib.sha256(raw).hexdigest()
    (output/(name+'.bin')).write_bytes(raw)
    encoded=json.dumps(plan,separators=(',',':')).encode();(output/(name+'.json')).write_bytes(encoded)
    return {'index':index,'tuning':float(tuning),'file':name+'.json','metadataBytes':len(encoded),'dataBytes':len(raw),
        'fullBins':full_bins,'pseudoBins':pseudo_bins,'sha256':plan['dataSha256']}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--indices',type=int,nargs='*');args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    indices=list(range(100)) if args.indices is None else args.indices
    edges=np.linspace(-0.5,0.5,101)
    entries=[export_plan(float(edges[i]),i,args.output) for i in indices]
    manifest={'schema':1,'librosa':librosa.__version__,'scope':'algorithmic DSP only, independent of audio fixtures and model weights',
        'tuningEdges':[float(x) for x in edges],'entries':entries,'totalDataBytes':sum(x['dataBytes'] for x in entries),
        'totalMetadataBytes':sum(x['metadataBytes'] for x in entries)}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['entries','tuningEdges']},indent=2))

if __name__=='__main__':main()
