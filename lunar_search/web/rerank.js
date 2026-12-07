import * as ort from "/runtime/ort.webgpu.min.mjs";
import { Tokenizer } from "/vendor/tokenizers.mjs";
import { loadQueryModel } from "./query.js";
import { featureKey, photoTerms } from "./query-plan.js";

let pending;
let policyPromise;

export function loadSearchPolicy() {
  if (!policyPromise) policyPromise = fetch("/search-policy.json", {cache:"no-store"}).then(async response => {
    if (!response.ok) throw new Error("Could not read the search threshold.");
    const p = await response.json();
    const v=p.visual;
    const r=p.regions;
    const regionFields=["minimum_cosine","minimum_component","minimum_composite","minimum_peak","max_score_drop",
      "minimum_color_coverage","object_lift","context_floor","object_score_drop"];
    const visualFields=["literal_anchor","photo_anchor","photo_floor","focus_floor","semantic_support","evidence_lift",
      "tag_support","visual_fraction","corroborated_fraction","broad_median","group_agreement","group_lift"];
    if (p.schema !== 3 || !r || !Number.isInteger(r.shortlist) || r.shortlist<1 ||
        regionFields.some(k=>!Number.isFinite(r[k]) || r[k]<0 || r[k]>1) ||
        !v || visualFields.some(k=>!Number.isFinite(v[k]) || v[k]<0 || v[k]>1) ||
        !Number.isFinite(v.group_spread) || v.group_spread<=0 || !Number.isInteger(v.minimum_clarity) || v.minimum_clarity<0 ||
        !Number.isInteger(p.source_shortlist) || p.source_shortlist < 0 ||
        !(p.source_tie_margin >= 0 && p.source_tie_margin <= 1) || !(p.subject_minimum >= 0 && p.subject_minimum <= 1) || !(p.minimum_score >= 0 && p.minimum_score <= 1) ||
        !(p.max_score_drop >= 0 && p.max_score_drop <= 1) ||
        !Number.isInteger(p.shortlist) || p.shortlist < 1) {
      throw new Error("Invalid search threshold settings.");
    }
    return p;
  }).catch(error => {policyPromise = undefined; throw error;});
  return policyPromise;
}

export function applyThreshold(hits, policy, limit=hits.length) {
  if (!hits.length) return [];
  const supported=hits.filter(hit=>hit.supported);
  const best=supported.reduce((max,hit)=>Math.max(max,hit.relevance),0);
  const cutoff=Math.max(policy.minimum_score,best-policy.max_score_drop);
  return supported.filter(hit=>hit.relevance>=cutoff).slice(0,limit);
}

async function initialize(onStatus) {
  await loadQueryModel(onStatus);
  onStatus("Loading the Jina annotation reranker…");
  async function fetchAsset(url, asJson = true) {
    const response = await fetch(url);
    if (!response.ok) throw new Error("Could not load the annotation reranker.");
    return asJson ? response.json() : response.arrayBuffer();
  }
  const meta = await fetchAsset("/api/reranker");
  const prefix = "/reranker/" + meta.revision + "/";
  const [vocab, config, graph] = await Promise.all([
    fetchAsset(prefix + "tokenizer.json"),
    fetchAsset(prefix + "tokenizer_config.json"),
    fetchAsset(prefix + "onnx/model_fp16.onnx", false),
  ]);
  const digest = await crypto.subtle.digest("SHA-256", graph);
  const hash = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
  if (graph.byteLength !== meta.graph.size || hash !== meta.graph.hash) throw new Error("Reranker checksum failed.");
  const tokenizer = new Tokenizer(vocab, config);
  const session = await ort.InferenceSession.create(new Uint8Array(graph), {
    executionProviders: ["webgpu"], logSeverityLevel: 3,
  });
  return { session, tokenizer, pad: tokenizer.token_to_id(config.pad_token), bos:tokenizer.token_to_id(config.bos_token),
    eos:tokenizer.token_to_id(config.eos_token), revision: meta.revision,
    context: config.model_max_length };
}

export function loadReranker(onStatus = () => {}) {
  if (!pending) pending = initialize(onStatus).catch(error => {pending = undefined; throw error;});
  return pending;
}

async function scoreBatch(model, encoded) {
  const width = Math.ceil(Math.max(...encoded.map(row => row.length)) / 16) * 16;
  const shape = [encoded.length, width];
  const ids = new BigInt64Array(encoded.length * width).fill(BigInt(model.pad));
  const mask = new BigInt64Array(ids.length);
  for (let row = 0; row < encoded.length; row++) {
    const start = row * width;
    ids.set(BigInt64Array.from(encoded[row], BigInt), start);
    mask.fill(1n, start, start + encoded[row].length);
  }
  const inputs = {input_ids:new ort.Tensor("int64", ids, shape), attention_mask:new ort.Tensor("int64", mask, shape)};
  let outputs;
  try {
    outputs = await model.session.run(inputs, ["logits"]);
    const logits = Array.from(outputs.logits.data);
    if (logits.length !== encoded.length || !logits.every(Number.isFinite)) throw new Error("Invalid reranker scores.");
    return logits.map(value => 1 / (1 + Math.exp(-value)));
  } finally {
    for (const tensor of Object.values(inputs)) tensor.dispose();
    if (outputs) for (const tensor of Object.values(outputs)) tensor.dispose();
  }
}

async function scorePairs(model, pairs) {
  const work=[], maxima=pairs.map(()=>[]);
  function windows(ids,width) {
    const chunks=[];
    for(let i=0;;i+=width-Math.min(64,Math.floor(width/4))){
      chunks.push(ids.slice(i,i+width));if(i+width>=ids.length)return chunks;
    }
  }
  pairs.forEach(([query,passage],index)=>{
    const {ids}=model.tokenizer.encode(query,{text_pair:passage, add_special_tokens:true});
    if(ids.length<=model.context){work.push({index,part:0,ids});maxima[index].push(0);return;}
    const q=model.tokenizer.encode(query,{add_special_tokens:false}).ids;
    const doc=model.tokenizer.encode(passage,{add_special_tokens:false}).ids;
    const qChunks=windows(q,Math.floor(model.context/2));
    for(const [part,chunk] of qChunks.entries()) {
      maxima[index].push(0);
      for(const d of windows(doc,model.context-4-chunk.length))
        work.push({index,part,ids:[model.bos,...chunk,model.eos,model.eos,...d,model.eos]});
    }
  });
  work.sort((a,b)=>a.ids.length-b.ids.length || a.index-b.index);
  for(let start=0;start<work.length;) {
    const maxWidth=work[Math.min(start+7,work.length-1)].ids.length;
    const count=Math.max(1,Math.min(8,Math.floor(2048/maxWidth)));
    const group=work.slice(start,start+count);
    const scores=await scoreBatch(model,group.map(x=>x.ids));
    group.forEach((x,i)=>{maxima[x.index][x.part]=Math.max(maxima[x.index][x.part],scores[i])});
    start+=group.length;
  }
  return maxima.map(parts=>parts.reduce((sum,x)=>sum+x,0)/parts.length);
}

export async function scorePassages(query, passages, onStatus) {
  if (!passages.length) return [];
  return scorePairs(await loadReranker(onStatus), passages.map(text=>[query,text]));
}

export async function rerank(plan, candidates, onStatus=()=>{}, policy) {
  if(!candidates.length) return [];
  const settings=policy ?? await loadSearchPolicy();
  const model=await loadReranker(onStatus);
  if(model.revision!==settings.reranker_revision) throw new Error("The installed reranker differs from the calibrated model.");
  onStatus("Checking descriptions and NASA photo evidence…");
  const pairs=[],byPair=new Map();
  function register(query,passage) {
    const key=query+"\u0000"+passage;
    if(!byPair.has(key)){byPair.set(key,pairs.length);pairs.push([query,passage]);}
    return byPair.get(key);
  }
  const docs=candidates.map(({photo})=>{
    const plain=register(plan.text,photo.annotation);
    const visual=register(plan.text,photo.description+" Photo tags: "+photo.tags.join(", ")+".");
    const subject=plan.unknownHead ? register("A photograph of "+plan.unknownHead,photo.description) : null;
    const semanticText=photo.description+" "+photo.tags.join(", ");
    const checkMeaning=plan.evidenceRows?.has(photo.id);
    const semantic=checkMeaning ? register(plan.evidenceText,semanticText) : null;
    const neutral=checkMeaning ? register("A photograph showing a subject on the Artemis II mission",semanticText) : null;
    const sources=(photo.sources??[]).map(source=>{
      const prefix=source.subjects?.length ? source.subjects.join(", ")+". " : "";
      return {source,index:register(plan.text,prefix+source.text)};
    });
    return {plain,visual,subject,semantic,neutral,sources};
  });
  const scores=await scorePairs(model,pairs);
  const result=candidates.map((hit,index)=>{
    const d=docs[index],base=(scores[d.plain]+scores[d.visual])/2;
    let neural=base,proof=null,proofScore=-1,documented=false;
    for(const {source,index:slot} of d.sources) {
      const raw=scores[slot];
      const sameFeature=source.subjects.some(s=>plan.names.includes(featureKey(s)));
      const weight=sameFeature?1:source.kind==="figure"?0.70:0.50;
      neural=Math.max(neural,weight*raw+(1-weight)*base);
      if(sameFeature || (raw>=0.50 && raw>=0.80*base)) {
        documented=true;
        if(raw>proofScore){proof=source;proofScore=raw;}
      }
    }
    const observed=photoTerms(hit.photo);
    let matched=0;
    for(const [token,weight] of plan.weights)if(observed.has(token))matched+=weight;
    const coverage=plan.totalWeight?matched/plan.totalWeight:1;
    // For a mapped feature, only the additional detail counts towards textual support.
    const relevance=plan.names.length ? 0.65*neural+0.35*coverage :
      neural*(0.35+0.65*Math.min(1,coverage/0.65));
    const supported=d.subject===null || scores[d.subject]>=settings.subject_minimum;
    return {...hit,relevance,neural,coverage,supported,proof,semanticEvidence:d.semantic===null?null:scores[d.semantic],
      semanticLift:d.semantic===null?null:scores[d.semantic]-scores[d.neutral],cosineRank:hit.cosineRank??index+1,
      order:relevance+(documented?settings.source_tie_margin:0)};
  });
  result.sort((a,b)=>b.order-a.order || b.relevance-a.relevance || a.cosineRank-b.cosineRank);
  return result;
}
