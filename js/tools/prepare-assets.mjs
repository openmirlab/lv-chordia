/** Prepare an upstream-installed Soxr dependency for browser serving, outside Git.
 * This copies no model weights and makes no network request or package installation.
 * Reads: wasm-audio-resampler2.0.0 package files and its separate license boundary.
 */
import {readFile,mkdir,writeFile,copyFile} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
const args=process.argv.slice(2);
const value=name=>args[args.indexOf(name)+1];
if(!args.includes('--package')||!args.includes('--output')) throw new Error('Usage: node prepare-assets.mjs --package node_modules/wasm-audio-resampler --output js/assets');
const source=resolve(value('--package')),out=resolve(value('--output'));
const pkg=JSON.parse(await readFile(join(source,'package.json'),'utf8'));
if(pkg.name!=='wasm-audio-resampler'||pkg.version!=='2.0.0') throw new Error('Use the verified wasm-audio-resampler2.0.0 dependency');
const wasm=await readFile(join(source,'app/soxr_wasm.wasm'));
const sha=createHash('sha256').update(wasm).digest('hex');
if(sha!=='8ba2dbc5fcb132feb603ef0393b9bee4dba8bf7d5ce45ed6da21ec119586b207') throw new Error('Upstream WASM SHA256 mismatch');
const loader=await readFile(join(source,'app/soxr_wasm.js'),'utf8');
await mkdir(out,{recursive:true});
await writeFile(join(out,'soxr-factory.mjs'),'// Upstream loader adapted to local ES-module exports.\nconst exports={};\n'+loader+'\nexport default exports.default;\n');
await writeFile(join(out,'soxr.wasm'),wasm);
await copyFile(join(source,'LICENSE'),join(out,'LICENSE.wrapper'));
const notices=fileURLToPath(new URL('../',import.meta.url));
for(const name of ['LICENSE.soxr','COPYING.LESSER']) await copyFile(join(notices,name),join(out,name));
await writeFile(join(out,'DEPENDENCY.txt'),[
 'wasm-audio-resampler2.0.0 wrapper: MIT, Guillaume Besson (2020).',
 'Compiled libsoxr is separately LGPL-2.1-or-later. It is not relicensed MIT.',
 'Source/build: https://github.com/geekuillaume/wasm-audio-resampler/tree/93a19febc96d03ef98bede78434d3c0989373477',
 'That source records Soxr submodule59f66fdcc7e4761f837dda8819a6f3793086544a; published binary has no version API.',
 'Keep required notices and corresponding-source/rebuild/replacement route when redistributing binary dependencies.',
 `WASM SHA256: ${sha}`,
].join('\n')+'\n');
console.log(JSON.stringify({output:out,wasmSha256:sha,wasmBytes:wasm.byteLength,scope:'local upstream dependency preparation; no model or binary publication'}));
