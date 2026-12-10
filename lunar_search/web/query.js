import * as ort from "/runtime/ort.webgpu.min.mjs";
import { Tokenizer } from "/vendor/tokenizers.mjs";

let pending, adapterPending;
async function responseFor(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("Could not load " + url + " (" + response.status + ").");
  return response;
}

async function initializeAdapter() {
  if (!navigator.gpu) throw new Error("WebGPU is unavailable in this browser. Open this localhost page in Chrome or Edge with hardware acceleration enabled.");
  const adapter = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
  if (!adapter) throw new Error("No WebGPU adapter was found on this device.");
  if (!adapter.features.has("shader-f16")) throw new Error("The downloaded FP16 model needs a WebGPU adapter with shader-f16 support.");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = "/runtime/";
  ort.env.webgpu.adapter = adapter;
  return adapter;
}

export function prepareWebGPU() {
  if (!adapterPending) adapterPending=initializeAdapter().catch(error=>{adapterPending=undefined;throw error;});
  return adapterPending;
}

async function initialize(onStatus) {
  const adapter=await prepareWebGPU();
  const meta = await (await responseFor("/api/query-model")).json();
  const base = "/model/" + meta.revision + "/";
  onStatus("Loading Jina Text Small on WebGPU…");
  const [vocab, config, graph, weights] = await Promise.all([
    responseFor(base + "tokenizer.json").then(r => r.json()),
    responseFor(base + "tokenizer_config.json").then(r => r.json()),
    responseFor(base + "onnx/model_fp16.onnx?sha=" + meta.graph_sha256).then(r => r.arrayBuffer()),
    responseFor(base + "onnx/model_fp16.onnx_data").then(r => r.arrayBuffer()),
  ]);
  if (weights.byteLength !== meta.weight_bytes) throw new Error("Incomplete text model download.");
  const tokenizer = new Tokenizer(vocab, config);
  const session = await ort.InferenceSession.create(new Uint8Array(graph), {
    executionProviders: ["webgpu"],
    logSeverityLevel: 3,
    externalData: [{path:"model_fp16.onnx_data", data:new Uint8Array(weights)}],
  });
  if (!["last_hidden_state","negation_score","scope_logits"].every(name=>session.outputNames.includes(name)))
    throw new Error("Unexpected text model output. Restart the search server and reload.");
  return {tokenizer, session, revision:meta.revision, dimensions:meta.dimensions, adapter};
}

export function loadQueryModel(onStatus = () => {}) {
  if (!pending) pending = initialize(onStatus).catch(error => {pending=undefined; throw error;});
  return pending;
}

async function evaluate(model, ids, mask, names, read) {
  if (!ids.length || ids.length > 8192) throw new Error("The query must fit the model’s 8,192 token context.");
  const shape = [1, ids.length];
  const inputs = {
    input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), shape),
    attention_mask: new ort.Tensor("int64", BigInt64Array.from(mask, BigInt), shape),
  };
  let outputs;
  try {
    outputs = await model.session.run(inputs,names);
    return read(outputs);
  } finally {
    for (const tensor of Object.values(inputs)) tensor.dispose();
    if (outputs) for (const tensor of Object.values(outputs)) tensor.dispose();
  }
}

export async function queryEmbedding(query,onStatus=()=>{}) {
  const text=query.trim();
  if(!text) throw new Error("Enter a search query.");
  const model=await loadQueryModel(onStatus);
  const {ids,attention_mask}=model.tokenizer.encode("Query: "+text,{add_special_tokens:true});
  return evaluate(model,ids,attention_mask,["last_hidden_state","negation_score"],outputs=>{
    const vector = Float32Array.from(outputs.last_hidden_state.data.slice(-model.dimensions));
    let square = 0;
    for (const x of vector) square += x*x;
    if (vector.length !== model.dimensions || !Number.isFinite(square) || square < 1e-12) {
      throw new Error("Invalid query embedding.");
    }
    const length=Math.sqrt(square);
    for (let i=0;i<vector.length;i++) vector[i]/=length;
    const negationScore=outputs.negation_score.data[0];
    if(!Number.isFinite(negationScore)) throw new Error("Invalid negation score.");
    return {vector,negationScore};
  });
}

export async function encodeQuery(query,onStatus) {
  return (await queryEmbedding(query,onStatus)).vector;
}

export async function queryScope(query,onStatus=()=>{}) {
  const {tokenizer,...model}=await loadQueryModel(onStatus);
  const options={add_special_tokens:false};
  const prefix=tokenizer.encode("Query: "+query+"\nScope:\n",options).ids;
  const tokens=tokenizer.encode(query,options).ids;
  const ids=prefix.concat(tokens);
  return evaluate(model,ids,new Uint8Array(ids.length).fill(1),["scope_logits"],({scope_logits:{data}})=>{
    const classes=tokens.map((_,i)=>{
      const j=3*(i+prefix.length);
      const [other,include,exclude]=data.subarray(j,j+3);
      if(!Number.isFinite(other+include+exclude)) throw new Error("Invalid exclusion scope.");
      // Allow narrow margins between the visible and excluded classes.
      if(exclude>other && exclude>=include-.4) return 2;
      return include>=Math.max(other-.5,exclude) ? 1 : 0;
    });
    const scene=[], exclusions=[];
    let start=0;
    for(let end=1;end<=tokens.length;end++) {
      const kind=classes[start];
      if(classes[end]===kind) continue;
      if(kind) {
        const chunk=tokenizer.decode(tokens.slice(start,end),{skip_special_tokens:true}).trim();
        if(chunk) (kind===1 ? scene : exclusions).push(chunk);
      }
      start=end;
    }
    return {scene:scene.join(" "),exclusions:[...new Set(exclusions)]};
  });
}
