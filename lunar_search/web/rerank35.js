import * as ort from "/runtime/ort.webgpu.min.mjs";
import {Tokenizer} from "/vendor/tokenizers.mjs";
import {loadQueryModel} from "./query.js";

let pending;
async function resource(url,json=false) {
  const response=await fetch(url);
  if(!response.ok) throw new Error("Missing v3.5 reranker asset: "+url);
  return json ? response.json() : new Uint8Array(await response.arrayBuffer());
}

async function initialize(onStatus) {
  await loadQueryModel(onStatus);
  onStatus("Loading Jina Reranker v3.5 on WebGPU…");
  const meta=await resource("/api/reranker35",true);
  const base="/reranker35/"+meta.revision+"/";
  const [vocab,config,graph,weights]=await Promise.all([
    resource(base+"tokenizer.json",true),resource(base+"tokenizer_config.json",true),
    resource(base+"model.onnx"),resource(base+"weights.bin")
  ]);
  const sha=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",graph)),b=>b.toString(16).padStart(2,"0")).join("");
  if(sha!==meta.graph_sha256 || weights.length!==meta.weights_bytes) throw new Error("Reranker export mismatch");
  const session=await ort.InferenceSession.create(graph,{executionProviders:["webgpu"],logSeverityLevel:3,
      externalData:[{path:"weights.bin",data:weights}]});
  return {session,tokenizer:new Tokenizer(vocab,config)};
}

function load(onStatus) {
  if(!pending) pending=initialize(onStatus).catch(error=>{pending=undefined;throw error;});
  return pending;
}

const system="You are a search relevance expert who can determine a ranking of the passages based on how relevant they are to the query. If the query is a question, how relevant a passage is depends on how well it answers the question. If not, try to analyze the intent of the query and assess how well each passage satisfies the intent. If an instruction is provided, you should follow the instruction when determining the ranking.";

function prompt(query,docs) {
  const sections=docs.map((text,i)=>'<passage id="'+i+'">\n'+text+'<|embed_token|>\n</passage>');
  return "<|im_start|>system\n"+system+"<|im_end|>\n<|im_start|>user\n"+
    "I will provide you with "+docs.length+" passages, each indicated by a numerical identifier. Rank the passages based on their relevance to query: "+query+"\n"+
    sections.join("\n")+"\n<query>\n"+query+"<|rerank_token|>\n</query><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

export async function scoreList(query,documents,onStatus=()=>{}) {
  if(!documents.length) return [];
  const {session,tokenizer}=await load(onStatus);
  function truncate(text,limit) {
    const clean=text.replaceAll("<|embed_token|>","").replaceAll("<|rerank_token|>","");
    const {ids}=tokenizer.encode(clean,{add_special_tokens:false});
    return ids.length<=limit ? clean : tokenizer.decode(ids.slice(0,limit),{skip_special_tokens:false});
  }
  // Keep a single list in context. Bounding token work also bounds browser attention memory.
  const q=truncate(query,128);
  const budget=Math.min(1536,Math.floor(1536/documents.length));
  const docs=documents.map(text=>truncate(text,budget));
  const {ids}=tokenizer.encode(prompt(q,docs),{add_special_tokens:true});
  const markers=[];
  ids.forEach((id,i)=>{if(id===151670 || id===151671)markers.push(i);});
  if(markers.length!==docs.length+1 || ids[markers.at(-1)]!==151671) throw new Error("Invalid listwise prompt markers");
  onStatus("Comparing candidate annotations with Jina v3.5…");
  const feeds={input_ids:new ort.Tensor("int64",BigInt64Array.from(ids,BigInt),[1,ids.length]),
    marker_positions:new ort.Tensor("int64",BigInt64Array.from(markers,BigInt),[markers.length])};
  let outputs;
  try {
    outputs=await session.run(feeds,["scores"]);
    const scores=Array.from(outputs.scores.data);
    if(scores.length!==docs.length || !scores.every(Number.isFinite)) throw new Error("Invalid v3.5 scores");
    return scores;
  } finally {
    Object.values(feeds).forEach(t=>t.dispose());
    if(outputs) Object.values(outputs).forEach(t=>t.dispose());
  }
}
