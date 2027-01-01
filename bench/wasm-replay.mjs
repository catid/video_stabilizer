import fs from 'node:fs';
const formats = new Map([["bgr24",[1,3]],["rgba",[3,4]],["nv12",[4,1.5]]]);
const [format, bpp] = formats.get(process.env.VSTAB_FORMAT || "bgr24") || [];
if (!format) throw Error("Unknown input format");
const mod=new WebAssembly.Module(fs.readFileSync(process.env.VSTAB_WASM||'../vstab.wasm'));
if(WebAssembly.Module.imports(mod).length) throw Error("Unexpected import");
const {setup,step,footprint,memory,params}=new WebAssembly.Instance(mod).exports;
const [mode,nstr,name]=process.argv.slice(2);
const n=Number(nstr);
if(!Number.isInteger(n) || n<1 || n>2147483637 || !["0","1"].includes(mode))
    throw Error("Invalid count or smoother");
const p=setup(1280,720,format,+mode);
let misses=0,borders=0,ms=0,out=0,log="i,matched,a,b,tx,ty,valid,ca,cb,cx,cy,excursion\n";
for(let i=0;i<n+10;++i) {
    if(i<n) {
        const buf=new Uint8Array(memory.buffer,p,1280*720*bpp);
        for(let k=0;k<buf.length;) {
            const size=fs.readSync(0,buf,k,buf.length-k,null);
            if(!size) throw Error('Short frame');
            k+=size;
        }
    }
    const begin=performance.now(),ok=step(+(i>=n));
    ms+=performance.now()-begin;
    if(!ok) continue;
    const [a,b,tx,ty,c,d,x,y]=new Float64Array(memory.buffer,params(),8);
    let exc=-1e5,den=(1+c)**2+d*d;
    for(const inset of (format===4 ? [0,.5] : [0]))
      for(let u of [32+inset,1247-inset]) for(let v of [32+inset,687-inset]) {
        let X=u-640-x,Y=v-360-y;
        let q=640+((1+c)*X+d*Y)/den,r=360+((1+c)*Y-d*X)/den;
        exc=Math.max(exc,inset-q,inset-r,q-1279+inset,r-719+inset);
    }
    if(!Number.isFinite(exc) || exc>1e-9) ++borders;
    if(out && ok===1) ++misses;
    log+=[out++,ok-1,a,b,tx,ty,ok-1,c,d,x,y,exc].join(',')+'\n';
    if(out%256===0) {fs.writeSync(1,log);log='';}
}
fs.writeSync(1,log);
console.error([name,mode,out,misses,borders,-1,'','','','','','',ms*1e3/n,footprint()].join(','));
if(out!==n) throw Error('Output count');
if(borders) throw Error('Unsupported output corners');
