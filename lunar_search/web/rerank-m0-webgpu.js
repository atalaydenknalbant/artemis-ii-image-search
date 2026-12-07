import * as ort from "/runtime/ort.webgpu.min.mjs";
import {Tokenizer} from "/vendor/tokenizers.mjs";
import {prepareWebGPU} from "./query.js";

const base="/reranker-m0-webgpu/";
const stages=["vision0","vision1","words","decoder0","decoder1","decoder2","decoder3"];
let loading;

async function receive(url) {
  const r=await fetch(url);
  if(!r.ok) throw new Error(url===base+"manifest.json" ?
    "Build the m0 WebGPU export with lunar_search/export_m0.py." : "Could not read "+url);
  return r;
}

async function initialize(onStatus) {
  if(typeof Float16Array==="undefined") throw new Error("m0 needs a browser with Float16Array and WebGPU.");
  const manifest=await (await receive(base+"manifest.json")).json();
  await prepareWebGPU();
  const [vocab,config]=await Promise.all(["tokenizer.json","tokenizer_config.json"].map(
    async file=>(await receive(base+file)).json()));
  const sessions=new Map();
  try {
    for(const [i,name] of stages.entries()) {
      onStatus(`Loading m0 WebGPU stage ${i+1} of ${stages.length}…`);
      const weights=new Uint8Array(await (await receive(base+name+".bin")).arrayBuffer());
      if(weights.byteLength!==manifest.files[name+".bin"]) throw new Error("Incomplete m0 weights.");
      const graph=new Uint8Array(await (await receive(base+name+".onnx")).arrayBuffer());
      sessions.set(name,await ort.InferenceSession.create(graph,{
        executionProviders:["webgpu"],logSeverityLevel:3,
        externalData:[{path:name+".bin",data:weights}]
      }));
    }
  } catch(error) {
    await Promise.allSettled([...sessions.values()].map(session=>session.release()));
    throw error;
  }
  return {tokenizer:new Tokenizer(vocab,config),sessions};
}

function load(onStatus) {
  if(!loading) loading=initialize(onStatus).catch(error=>{loading=undefined;throw error;});
  return loading;
}

const mean=[.48145466,.4578275,.40821073], std=[.26862954,.26130258,.27577711];

function resizeImage(source,width,height) {
  const canvas=new OffscreenCanvas(width,height);
  const ctx=canvas.getContext("2d",{alpha:false,willReadFrequently:true});
  ctx.imageSmoothingQuality="high";
  ctx.drawImage(source,0,0,width,height);
  return canvas;
}

function grid(width,height) {
  const cap=602112, round=n=>Math.max(28,Math.round(n/28)*28);
  let w=round(width),h=round(height);
  if(w*h>cap) {
    const factor=Math.sqrt(width*height/cap);
    w=Math.max(28,Math.floor(width/factor/28)*28);
    h=Math.max(28,Math.floor(height/factor/28)*28);
  } else if(w*h<3136) {
    const factor=Math.sqrt(3136/(width*height));
    w=Math.ceil(width*factor/28)*28;
    h=Math.ceil(height*factor/28)*28;
  }
  return [w,h];
}

function rotary(rows,dimension,split,theta,Type) {
  const n=rows[0].length, half=dimension/2;
  const cos=new Type(n*dimension),sin=new Type(n*dimension);
  for(let j=0;j<half;j++) {
    const band=split.findIndex(end=>j<end);
    const power=j-(theta===10000 && band===1 ? split[0] : 0);
    const frequency=theta**(-2*power/(theta===10000 ? half : dimension));
    for(let i=0;i<n;i++) {
      const angle=rows[band][i]*frequency, a=i*dimension+j;
      cos[a]=cos[a+half]=Math.cos(angle);
      sin[a]=sin[a+half]=Math.sin(angle);
    }
  }
  const dims=[1,n,dimension], type=Type===Float32Array?"float32":"float16";
  return {cos:new ort.Tensor(type,cos,dims),sin:new ort.Tensor(type,sin,dims)};
}

export async function imageInputs(id) {
  const photo=await createImageBitmap(await (await receive("/image/"+id)).blob(),{colorSpaceConversion:"none"});
  try {
    const factor=Math.min(1,1536/Math.max(photo.width,photo.height));
    const original=factor===1?photo:resizeImage(photo,Math.round(photo.width*factor),Math.round(photo.height*factor));
    const [w,h]=grid(original.width,original.height);
    const rgba=resizeImage(original,w,h).getContext("2d").getImageData(0,0,w,h).data;
    const columns=w/14, rows=h/14, count=columns*rows;
    const pixels=new Float16Array(count*1176), yy=[],xx=[];
    let out=0;
    for(let y=0;y<rows;y+=2) for(let x=0;x<columns;x+=2) for(let dy=0;dy<2;dy++) for(let dx=0;dx<2;dx++) {
      yy.push(y+dy);xx.push(x+dx);
      for(let c=0;c<3;c++) for(let t=0;t<2;t++) for(let i=0;i<14;i++) for(let j=0;j<14;j++) {
        const px=4*((14*(y+dy)+i)*w+14*(x+dx)+j)+c;
        pixels[out++]=(rgba[px]/255-mean[c])/std[c];
      }
    }
    return {columns:columns/2,rows:rows/2, vision:{
      pixels:new ort.Tensor("float16",pixels,[count,1176]),...rotary([yy,xx],80,[20,40],10000,Float32Array)
    }};
  } finally { photo.close(); }
}

function queryInputs(tokenizer,query,columns,rows) {
  const ids=tokenizer.encode("**Document**:\n<|vision_start|><|image_pad|><|vision_end|>\n**Query**:\n"+query,
    {add_special_tokens:true}).ids;
  const start=ids.indexOf(151655);
  if(start<1 || ids.lastIndexOf(151655)!==start) throw new Error("Invalid m0 image prompt.");
  const after=[...ids.slice(start+1),100];
  const n=start+columns*rows+after.length;
  if(n>10240) throw new Error("The m0 query is too long.");
  const t=[],y=[],x=[];
  const text=p=>{t.push(p);y.push(p);x.push(p);};
  for(let i=0;i<start;i++) text(i);
  for(let i=0;i<rows;i++) for(let j=0;j<columns;j++){t.push(start);y.push(start+i);x.push(start+j);}
  for(let i=0;i<after.length;i++) text(start+Math.max(rows,columns)+i);
  const mask=new Float16Array(n*n);
  for(let i=0;i<n;i++)mask.fill(-10000,i*n+i+1,(i+1)*n);
  return {words:{before:new ort.Tensor("int32",Int32Array.from(ids.slice(0,start)),[start]),
                 after:new ort.Tensor("int32",Int32Array.from(after),[after.length])},
    text:{...rotary([t,y,x],128,[16,40,64],1000000,Float16Array),
          mask:new ort.Tensor("float16",mask,[1,n,n])}};
}

async function scorePhoto(model,query,id) {
  const {vision,columns,rows}=await imageInputs(id);
  const inputs=queryInputs(model.tokenizer,query,columns,rows);
  const temporary=[...Object.values(vision),...Object.values(inputs.words),...Object.values(inputs.text)];
  async function run(name,feeds) {
    const {output}=await model.sessions.get(name).run(feeds);
    temporary.push(output);
    return output;
  }
  try {
    let hidden=await run("vision0",vision);
    const image=await run("vision1",{hidden,cos:vision.cos,sin:vision.sin});
    hidden=await run("words",{image,...inputs.words});
    for(let i=0;i<4;i++) hidden=await run("decoder"+i,{hidden,...inputs.text});
    const score=hidden.data[0];
    if(!Number.isFinite(score)) throw new Error("m0 WebGPU returned an invalid score.");
    return score;
  } finally { temporary.forEach(t=>t.dispose()); }
}

export async function scorePhotos(query,ids,onStatus=()=>{}) {
  const model=await load(onStatus), scores=[];
  for(const id of ids) {
    onStatus(`Scoring photo ${scores.length+1} of ${ids.length} with m0 on WebGPU…`);
    scores.push(await scorePhoto(model,query,id));
  }
  return scores;
}
