import * as ort from "/runtime/ort.webgpu.min.mjs";
import {Tokenizer} from "/vendor/tokenizers.mjs";
import {prepareWebGPU} from "./query.js";

const base="/reranker-nemotron/";
const stages=["vision0","vision1","words","decoder0","decoder1"];
let loading;

async function receive(url) {
  const r=await fetch(url);
  if(!r.ok) throw new Error(url===base+"manifest.json" ?
    "Build the Nemotron WebGPU export with lunar_search/export_nemotron.py." : "Could not read "+url);
  return r;
}

async function initialize(onStatus) {
  if(typeof Float16Array==="undefined") throw new Error("Nemotron needs a browser with Float16Array and WebGPU.");
  const manifest=await (await receive(base+"manifest.json")).json();
  if(manifest.format!==2) throw new Error("Regenerate the Nemotron WebGPU export with lunar_search/export_nemotron.py.");
  await prepareWebGPU();
  const [vocab,config]=await Promise.all(["tokenizer.json","tokenizer_config.json"].map(
    async file=>(await receive(base+file)).json()));
  const sessions=new Map();
  try {
    for(const [i,name] of stages.entries()) {
      onStatus(`Loading Nemotron WebGPU stage ${i+1} of ${stages.length}…`);
      const weights=new Uint8Array(await (await receive(base+name+".bin")).arrayBuffer());
      if(weights.byteLength!==manifest.files[name+".bin"]) throw new Error("Incomplete Nemotron weights.");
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

// Match the checkpoint's patch grid and cap full-frame resolution for browser attention memory.
const longestEdge=560;
function canvasSize(width,height) {
  const ratio=Math.max(1,width/longestEdge,height/longestEdge);
  return [width,height].map(n=>Math.max(28,Math.ceil(Math.floor(n/ratio)/28)*28));
}

function rotary(count,dimension,angle) {
  const cos=new Float16Array(count*dimension),sin=new Float16Array(count*dimension);
  const half=dimension/2;
  for(let i=0;i<count;i++) for(let j=0;j<half;j++) {
    const a=i*dimension+j, r=angle(i,j);
    cos[a]=cos[a+half]=Math.cos(r);
    sin[a]=sin[a+half]=Math.sin(r);
  }
  const dims=[1,count,dimension];
  return {cos:new ort.Tensor("float16",cos,dims),sin:new ort.Tensor("float16",sin,dims)};
}

async function imageInputs(id) {
  const photo=await createImageBitmap(await (await receive("/image/"+id)).blob(),{colorSpaceConversion:"none"});
  try {
    const [w,h]=canvasSize(photo.width,photo.height);
    const rgba=resizeImage(photo,w,h).getContext("2d").getImageData(0,0,w,h).data;
    const cols=w/14, rows=h/14, count=cols*rows;
    const pixels=new Float16Array(count*588);
    let idx=0;
    for(let y=0;y<rows;y++) for(let x=0;x<cols;x++) {
      for(let c=0;c<3;c++) for(let i=0;i<14;i++) for(let j=0;j<14;j++) {
        const px=4*((14*y+i)*w+14*x+j)+c;
        pixels[idx++]=(rgba[px]/255-mean[c])/std[c];
      }
    }
    const merge=new Int32Array(count);
    idx=0;
    for(let y=0;y<rows;y+=2) for(let x=0;x<cols;x+=2) {
      const row=y*cols+x;
      merge.set([row,row+1,row+cols,row+cols+1],idx);
      idx+=4;
    }
    const vision=rotary(count,64,(i,j)=>{
      const horizontal=j>=16, position=horizontal?i%cols:Math.floor(i/cols);
      return position*10000**(-(4*(j%16)+2*Number(horizontal))/64);
    });
    return {cols:cols/2,rows:rows/2,vision:{...vision,pixels:new ort.Tensor("float16",pixels,[count,588])},
            merge:new ort.Tensor("int32",merge,[count/4,4])};
  } finally { photo.close(); }
}

function documentInputs(tokenizer,query,annotation,cols,rows) {
  const escape=text=>text.replaceAll("[","[\u200c").replaceAll("<","<\u200c");
  const grid=("[IMG]".repeat(cols)+"[IMG_BREAK]").repeat(rows-1)+"[IMG]".repeat(cols)+"[IMG_END]";
  // NVIDIA's query/document template places image tokens first and the document text after "passage: ".
  const prompt=(grid+" query: "+escape(query)+"\n\npassage: "+escape(annotation)).trimEnd();
  const ids=tokenizer.encode(prompt,{add_special_tokens:false}).ids;
  if(ids.length>8192) throw new Error("The query, photo and annotation exceed the browser limit of 8,192 tokens.");
  const count=cols*rows, text=[], order=[];
  let imageIdx=0;
  for(const id of ids) {
    if(id===10) order.push(imageIdx++);
    else {
      order.push(count+text.length);
      text.push(id);
    }
  }
  if(imageIdx!==count) throw new Error("Nemotron image tokens do not match the patch grid.");

  // YaRN frequencies from the checkpoint, with attention scale 1 for this context.
  const correction=rotations=>128*Math.log(16384/(rotations*2*Math.PI))/(2*Math.log(1000000));
  const low=Math.floor(correction(32)), high=Math.ceil(correction(1));
  const freq=Array.from({length:64},(_,j)=>{
    const mix=Math.max(0,Math.min(1,(j-low)/(high-low)));
    return 1000000**(-j/64)*(1-mix+mix/16);
  });
  return {words:{text_ids:new ort.Tensor("int32",Int32Array.from(text),[text.length]),
                 order:new ort.Tensor("int32",Int32Array.from(order),[order.length])},
          text:rotary(ids.length,128,(i,j)=>i*freq[j])};
}

async function scorePhoto(model,query,{id,annotation}) {
  const {vision,cols,rows,merge}=await imageInputs(id);
  const temporary=[...Object.values(vision),merge];
  async function run(name,feeds) {
    const {output}=await model.sessions.get(name).run(feeds);
    temporary.push(output);
    return output;
  }
  try {
    const inputs=documentInputs(model.tokenizer,query,annotation,cols,rows);
    temporary.push(...Object.values(inputs.words),...Object.values(inputs.text));
    let hidden=await run("vision0",vision);
    const image=await run("vision1",{hidden,cos:vision.cos,sin:vision.sin,merge});
    hidden=await run("words",{image,...inputs.words});
    for(let i=0;i<2;i++) hidden=await run("decoder"+i,{hidden,...inputs.text});
    const score=hidden.data[0];
    if(!Number.isFinite(score)) throw new Error("Nemotron WebGPU returned an invalid score.");
    return score;
  } finally { temporary.forEach(t=>t.dispose()); }
}

export async function scorePhotos(query,candidates,onStatus=()=>{}) {
  const model=await load(onStatus), scores=[];
  for(const candidate of candidates) {
    onStatus(`Scoring photo ${scores.length+1} of ${candidates.length} and its annotation with Nemotron on WebGPU…`);
    scores.push(await scorePhoto(model,query,candidate));
  }
  return scores;
}
