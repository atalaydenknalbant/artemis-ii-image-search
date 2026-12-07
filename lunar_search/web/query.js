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
    responseFor(base + "onnx/model_fp16.onnx").then(r => r.arrayBuffer()),
    responseFor(base + "onnx/model_fp16.onnx_data").then(r => r.arrayBuffer()),
  ]);
  if (weights.byteLength !== meta.weight_bytes) throw new Error("Incomplete text model download.");
  const tokenizer = new Tokenizer(vocab, config);
  const session = await ort.InferenceSession.create(new Uint8Array(graph), {
    executionProviders: ["webgpu"],
    logSeverityLevel: 3,
    externalData: [{path:"model_fp16.onnx_data", data:new Uint8Array(weights)}],
  });
  if (!session.outputNames.includes("last_hidden_state")) throw new Error("Unexpected text model output.");
  return {tokenizer, session, revision:meta.revision, dimensions:meta.dimensions, adapter};
}

export function loadQueryModel(onStatus = () => {}) {
  if (!pending) pending = initialize(onStatus).catch(error => {pending=undefined; throw error;});
  return pending;
}

export async function encodeQuery(query, onStatus = () => {}) {
  const text = query.trim();
  if (!text) throw new Error("Enter a search query.");
  const model = await loadQueryModel(onStatus);
  const {ids, attention_mask: mask} = model.tokenizer.encode("Query: " + text, {add_special_tokens:true});
  if (!ids.length || ids.length > 8192) throw new Error("The query must fit the model’s 8,192 token context.");
  const shape = [1, ids.length];
  const inputs = {
    input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), shape),
    attention_mask: new ort.Tensor("int64", BigInt64Array.from(mask, BigInt), shape),
  };
  let outputs;
  try {
    outputs = await model.session.run(inputs, ["last_hidden_state"]);
    const vector = Float32Array.from(outputs.last_hidden_state.data.slice(-model.dimensions));
    let square = 0;
    for (const x of vector) square += x*x;
    if (vector.length !== model.dimensions || !Number.isFinite(square) || square < 1e-12) {
      throw new Error("Invalid query embedding.");
    }
    const length=Math.sqrt(square);
    for (let i=0;i<vector.length;i++) vector[i]/=length;
    return vector;
  } finally {
    for (const tensor of Object.values(inputs)) tensor.dispose();
    if (outputs) for (const tensor of Object.values(outputs)) tensor.dispose();
  }
}
