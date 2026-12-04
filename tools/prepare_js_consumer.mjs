/** Copy a standalone browser consumer and independent native verification inputs.
 * This developer tool installs nothing and never modifies the source environment.
 * Reads: js runtime, verified export directory, native reference arrays and ORT/Soxr dependencies.
 */
import {cp,mkdir,copyFile,readFile,writeFile,lstat,unlink} from 'node:fs/promises';
import {resolve,dirname,join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
const args=process.argv.slice(2),repo=resolve(dirname(fileURLToPath(import.meta.url)),'..');
function arg(name){const i=args.indexOf(name);if(i<0||!args[i+1])throw Error(`Missing ${name}`);return resolve(args[i+1]);}
const out=arg('--output'),artifacts=arg('--artifacts'),gold=arg('--verification'),ort=arg('--ort-dist'),soxr=arg('--soxr-package');
if(out===repo||repo.startsWith(out+'/')||out===artifacts||out===gold||out===ort||out===soxr)throw Error('Consumer output must be separate from source and inputs');
const sha=data=>createHash('sha256').update(data).digest('hex');
async function detach(path){try{if((await lstat(path)).isSymbolicLink())await unlink(path);}catch(error){if(error.code!=='ENOENT')throw error;}}
await mkdir(join(out,'vendor/lv-chordia'),{recursive:true});
const runtime=['index.js','index.d.ts','artifacts.js','assets.js','tuning.js','cqt.js','spectral.js','decoder.js','soxr.js','package.json','THIRD_PARTY_NOTICES.md','LICENSE'];
const fingerprints=[];
for(const name of runtime){const data=await readFile(name==='LICENSE'?join(repo,'LICENSE'):join(repo,'js',name));await writeFile(join(out,'vendor/lv-chordia',name),data);fingerprints.push({file:name,sha256:sha(data)});}
for(const [source,name]of[[artifacts,'artifacts'],[gold,'gold'],[ort,'ort']]){await detach(join(out,name));await cp(source,join(out,name),{recursive:true,dereference:true});}
execFileSync(process.execPath,[join(repo,'js/tools/prepare-assets.mjs'),'--package',soxr,'--output',join(out,'vendor/lv-chordia/assets')],{stdio:'inherit'});
for(const name of ['index.html','verify.js','serve.py'])await copyFile(join(repo,'tools/browser',name),join(out,name));
const config={};
for(const [key,name]of[['model','lv_chordia.onnx'],['dspIndex','dsp/manifest.json'],['chords','chords.json']])config[key]={url:'./artifacts/'+name,sha256:sha(await readFile(join(artifacts,name)))};
await writeFile(join(out,'local-artifacts.json'),JSON.stringify(config,null,2));
let sourceCommit=null,sourceDirty=null;
try{sourceCommit=execFileSync('git',['rev-parse','HEAD'],{cwd:repo,encoding:'utf8',stdio:['ignore','pipe','ignore']}).trim();sourceDirty=Boolean(execFileSync('git',['status','--porcelain'],{cwd:repo,encoding:'utf8',stdio:['ignore','pipe','ignore']}).trim());}catch{}
await writeFile(join(out,'copied-runtime.json'),JSON.stringify({sourceCommit,sourceDirty,files:fingerprints,scope:'Independent source copy, not runtime symlinks; external arrays are comparison gold only'},null,2));
console.log(JSON.stringify({output:out,runtimeFiles:fingerprints.length,scope:'canonical PCM consumer, no model or source publication'}));
