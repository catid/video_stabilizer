import fs from 'node:fs';
const mod=new WebAssembly.Module(fs.readFileSync(process.argv[2]));
const imports=WebAssembly.Module.imports(mod);
const timed=!!process.env.PROFILE;
if(timed ? imports.length!==1 || imports[0].name!=='now' : imports.length) throw new Error(JSON.stringify(imports));
const {setup,step,footprint,memory,output,params,profile}=new WebAssembly.Instance(mod,{env:{now:()=>performance.now()*1e3}}).exports;
const count=Number(process.argv[3]||40);
console.log("width,height,format,n,us_per_frame,storage_bytes,valid"+(timed?",pyramid_us,key_us,phase_us,solve_us,smooth_us,warp_us":""));
for(const w of [1280,1920,3840]) for(const [format,bpp,name] of [[1,3,'BGR'],[4,1.5,'NV12'],[3,4,'RGBA'],[0,1,'Gray']]) {
    const h=w*9/16, p=setup(w,h,format,0), bytes=w*h*bpp;
    let seed=1;
    const src=new Uint8Array(bytes+256);
    for(let i=0;i<src.length;++i) src[i]=(seed=(Math.imul(seed,1664525)+1013904223)>>>0)>>>24;
    let ms=0,valid=0,base;
    const stages=()=>Array.from(new Float64Array(memory.buffer,profile(),6));
    for(let i=-16;i<count;++i) {
        let shift=Math.abs((i+16)%16-8)*2*(format===4?1:bpp);
        new Uint8Array(memory.buffer,p,bytes).set(src.subarray(shift,shift+bytes));
        if(!i) base=stages();
        const begin=performance.now();
        const ok=step(0);
        if(i>=0) {
            ms+=performance.now()-begin;
            if(ok===2) ++valid;
            if(!output() || !Number.isFinite(new Float64Array(memory.buffer,params(),8)[2])) throw new Error("bad output");
        }
    }
    console.log([w,h,name,count,(1000*ms/count).toFixed(2),footprint(),valid,...(timed?stages().map((x,i)=>((x-base[i])/count).toFixed(3)):[])].join(','));
}
