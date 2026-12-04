/** Integrity-checked independent assets and lazy universal CQT plan loading.
 * Model parameters/DSP tables remain on their pinned artifact host, outside JS.
 * Reads: Web Crypto/fetch, CQT table hydrator and immutable asset descriptors.
 */
import {hydratePlan} from './cqt.js';

export function checkAbort(signal) {
  if(signal?.aborted) throw new DOMException('Operation aborted','AbortError');
}
export function descriptor(value, label) {
  if(!value || typeof value.url!=='string' || !value.url || !/^[0-9a-f]{64}$/i.test(value.sha256??''))
    throw new TypeError(`${label} requires an explicit URL and SHA256`);
  let url;
  try {url=new URL(value.url);} catch {throw new TypeError(`${label} requires an absolute URL`);}
  if(!['http:','https:'].includes(url.protocol)) throw new TypeError(`${label} requires an HTTP(S) URL`);
  return Object.freeze({url:value.url,sha256:value.sha256.toLowerCase()});
}
export async function verifiedBytes(asset, fetchAsset, signal) {
  checkAbort(signal);
  const response=await fetchAsset(asset.url,{signal});
  if(!response.ok) throw new Error(`LV artifact download failed: HTTP ${response.status}`);
  const bytes=await response.arrayBuffer();
  checkAbort(signal);
  if(!globalThis.crypto?.subtle) throw new Error('SHA256 requires HTTPS or localhost Web Crypto');
  const hash=await crypto.subtle.digest('SHA-256',bytes);
  const actual=[...new Uint8Array(hash)].map(x=>x.toString(16).padStart(2,'0')).join('');
  if(actual!==asset.sha256) throw new Error(`LV SHA256 mismatch for ${asset.url}`);
  checkAbort(signal);
  return bytes;
}
export function parseJson(bytes) {return JSON.parse(new TextDecoder().decode(bytes));}
export function planLoader(index,indexUrl,fetchAsset) {
  if(index.entries?.length!==100||index.tuningEdges?.length!==101||
     !index.entries.every((entry,i)=>entry.index===i&&entry.tuning===index.tuningEdges[i]))
    throw new Error('Expected the complete ordered 100-bin LV DSP table');
  const cache=new Map();
  return async (binIndex,signal)=>{
    if(!Number.isInteger(binIndex)||binIndex<0||binIndex>=100) throw new RangeError('Invalid native tuning bin');
    if(cache.has(binIndex)) return cache.get(binIndex);
    const entry=index.entries[binIndex];
    const metadataUrl=new URL(entry.file,indexUrl).href;
    const metadata=parseJson(await verifiedBytes(descriptor({url:metadataUrl,sha256:entry.metadataSha256},'DSP metadata'),fetchAsset,signal));
    if(metadata.binIndex!==binIndex||metadata.tuning!==index.tuningEdges[binIndex]||metadata.dataSha256!==entry.sha256)
      throw new Error('LV tuning-plan metadata mismatch');
    const bytes=await verifiedBytes(descriptor({url:new URL(metadata.dataFile,metadataUrl).href,sha256:entry.sha256},'DSP kernels'),fetchAsset,signal);
    if(bytes.byteLength!==metadata.dataBytes) throw new Error('LV kernel byte count mismatch');
    const plan=hydratePlan(metadata,bytes);
    cache.set(binIndex,plan);
    return plan;
  };
}
