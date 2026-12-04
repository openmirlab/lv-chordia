export interface Asset {url:string;sha256:string}
export interface Artifacts {model:Asset;dspIndex:Asset;chords:Asset}
export interface Progress {stage:string;fraction:number}
export interface Chord {start_time:number;end_time:number;chord:string}
export interface Result {
  chords:Chord[];rawChords:[number,number,string][];
  probabilities:Record<'triad'|'bass'|'seventh'|'ninth'|'eleventh'|'thirteenth',Float32Array>;
  frames:number;frameDurationSeconds:number;durationSeconds:number;analyzedDurationSeconds:number;
  sampleRate:22050;tuning:number;dictionary:'submission';
}
export interface Options {
  ort:{Tensor:new(...args:any[])=>any;InferenceSession:{create(...args:any[]):Promise<any>}};
  artifacts?:Artifacts;fetch?:typeof globalThis.fetch;executionProviders?:string[];
  soxrFactory?:(options:{wasmBinary:Uint8Array})=>Promise<any>;
  soxrWasmUrl?:string;soxrWasmSha256?:string;onProgress?:(event:Progress)=>void;
}
export declare const ARTIFACTS:Artifacts;
export declare const SAMPLE_RATE:22050;
export declare function createLVChordia(options:Options):{
  analyze(audio:Float32Array,options?:{signal?:AbortSignal;onProgress?:(event:Progress)=>void}):Promise<Result>;
  dispose():Promise<void>;
};
