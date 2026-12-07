import {loadRegionAsset} from "./index-cache.js";
import {encodeQuery} from "./query.js";
import {loadVocabulary} from "./visual-search.js";

const loaded = new WeakMap();
const corners = ["top left", "top right", "bottom left", "bottom right"];
export const regionName = corner => corners[corner];

async function readRegions(index) {
  const spec=index.manifest.regions, colors=spec.colors;
  const count=index.photos.length;
  if(spec.catalog!==index.manifest.photos.sha256 || spec.dimensions!==index.manifest.dimensions ||
      spec.revision!==index.manifest.offline_encoder.revision ||
      spec.crops!==4 || spec.fraction!==0.6 || spec.dtype!=="float16-le" ||
      spec.bytes!==count*4*spec.dimensions*2 ||
      (colors && (colors.catalog!==spec.catalog || colors.bytes!==count*4*27))) {
    throw new Error("Region index and photo catalog differ.");
  }
  const [buffer,hist]=await Promise.all([loadRegionAsset(spec,"regions"),colors?loadRegionAsset(colors,"regionColors"):null]);
  const values=new Uint16Array(buffer);
  // A lookup table supports browsers that do not implement Float16Array.
  const table=Float32Array.from({length:65536},(_,bits)=>{
    const sign=(bits&32768)?-1:1, exp=(bits>>10)&31, mantissa=bits&1023;
    return exp===0?sign*mantissa*2**-24:sign*(1+mantissa/1024)*2**(exp-15);
  });
  return {vectors:Float32Array.from(values,bits=>table[bits]),hist:hist?new Uint8Array(hist):null};
}

function regions(index) {
  if(!loaded.has(index)) loaded.set(index,readRegions(index).catch(error=>{loaded.delete(index);throw error;}));
  return loaded.get(index);
}

function similarities(vectors,query) {
  const size=query.length, out=new Float32Array(vectors.length/size);
  for(let i=0, offset=0;i<out.length;i++,offset+=size) {
    let dot=0;
    for(let k=0;k<size;k++) dot+=vectors[offset+k]*query[k];
    out[i]=dot;
  }
  return out;
}

function componentPhrases(text) {
  const clean=text.toLowerCase().replace(/['’]s\b/g,"");
  const pieces=clean.split(/\b(?:on|of|with|around|against|in|at|and|under)\b/)
    .map(s=>s.trim().replace(/^(?:a|an|the) /,"")).filter(Boolean);
  if(pieces.length>1) return [...new Set(pieces)].slice(0,4);
  const words=clean.split(/\s+/);
  return words.length>1 ? [words.at(-1)] : [];
}

// Read ordinary named colors through the browser's CSS color parser. The
// measured hue comes from pixels in this crop. No collection labels are used.
function colorKernels(text) {
  const ctx=document.createElement("canvas").getContext("2d");
  const kernels=[];
  for(const word of new Set(text.toLowerCase().match(/[a-z]+/g))) {
    if(!CSS.supports("color",word)) continue;
    ctx.fillStyle="#010203";ctx.fillStyle=word;
    const value=ctx.fillStyle;
    if(!/^#[0-9a-f]{6}$/i.test(value) || value==="#010203") continue;
    const [r,g,b]=[1,3,5].map(i=>parseInt(value.slice(i,i+2),16)/255);
    const hi=Math.max(r,g,b),lo=Math.min(r,g,b),delta=hi-lo;
    if(!hi || delta/hi<.18) {
      const neutral=new Float32Array(27);
      neutral[24+(hi>=65/255?1:0)+(hi>=185/255?1:0)]=1/255;
      kernels.push(neutral);
      continue;
    }
    const hue=4*((hi===r?(g-b)/delta:hi===g?2+(b-r)/delta:4+(r-g)/delta)+6)%24;
    kernels.push(Float32Array.from({length:24},(_,bin)=>{
      const d=Math.abs(bin-hue);
      return Math.max(0,1-Math.min(d,24-d)/3)/255;
    }));
  }
  return kernels;
}

function coverage(hist,tile,kernels) {
  let least=1;
  for(const kernel of kernels) {
    let mass=0;
    for(let k=0;k<kernel.length;k++) mass+=kernel[k]*hist[tile*27+k];
    least=Math.min(least,mass);
  }
  return least;
}

// A relative cutoff accounts for nouns that are visually common in this
// collection. All words and cutoffs are derived the same way for each query.
async function objectEvidence(text,vectors,views,onStatus) {
  const words=text.toLowerCase().match(/[a-z]+/g)??[];
  if(words.length<2) return null;
  const {taxonomy,inflections}=await loadVocabulary();
  const noun=words.reverse().find(w=>[w,inflections[w],w.replace(/s$/,"")].some(n=>n && Object.hasOwn(taxonomy.terms,n)));
  if(!noun) return null;
  const values=views.get(noun)??similarities(vectors,await encodeQuery(noun,onStatus));
  const maxima=new Float32Array(values.length/4);
  for(let i=0;i<maxima.length;i++) maxima[i]=Math.max(...values.subarray(4*i,4*i+4));
  maxima.sort();
  const background=maxima[Math.floor(maxima.length*.9)];
  return {values,background,range:Math.max(.01,maxima.at(-1)-background)};
}

export async function regionCandidates(index,query,eligible,policy,onStatus) {
  onStatus("Comparing the query with photo regions…");
  const {vectors,hist}=await regions(index);
  const names=[query,"A photograph showing "+query,...componentPhrases(query)];
  const views=new Map();
  for(const phrase of new Set(names)) views.set(phrase,similarities(vectors,await encodeQuery(phrase,onStatus)));
  const scores=names.map(name=>views.get(name));
  const namedColors=colorKernels(query);
  const kernels=hist?namedColors:[];
  const chromatic=namedColors.some(k=>k.length===24);
  const object=chromatic ? null : await objectEvidence(query,vectors,views,onStatus);
  const candidates=[], weakColor=new Set();
  for(const hit of eligible) {
    let best=null, mostColor=0;
    for(let corner=0;corner<4;corner++) {
      const tile=hit.row*4+corner, raw=scores[0][tile], prompt=scores[1][tile];
      const mass=coverage(hist,tile,kernels);
      mostColor=Math.max(mostColor,mass);
      let component=raw;
      for(let n=2;n<scores.length;n++) component=Math.min(component,scores[n][tile]);
      if(Math.min(raw,prompt)<policy.minimum_cosine) continue;
      const primary=.65*raw+.35*prompt;
      let score;
      if(object) {
        const noun=object.values[tile], lift=(noun-object.background)/object.range;
        if(lift<policy.object_lift || noun<policy.minimum_component || component<policy.context_floor) continue;
        score=.65*primary+.20*noun+.15*component+.09*lift;
      } else {
        const combined=.7*primary+.3*component;
        if(component<policy.minimum_component || combined<policy.minimum_composite ||
           mass<policy.minimum_color_coverage) continue;
        score=combined+(kernels.length ? .12*(Math.min(mass,.12)/.12-.5) : 0);
      }
      if(!best || score>best.score) best={corner,score,cosine:raw};
    }
    if(mostColor<policy.minimum_color_coverage) weakColor.add(hit.row);
    if(best) candidates.push({...hit,region:best});
  }
  candidates.sort((a,b)=>b.region.score-a.region.score || a.row-b.row);
  const best=candidates[0]?.region.score??0;
  const drop=object?policy.object_score_drop:policy.max_score_drop;
  const matches=best<policy.minimum_peak ? [] :
    candidates.filter(h=>h.region.score>=best-drop).slice(0,policy.shortlist);
  return {matches,weakColor};
}

export function combineRegionMatches(existing,regions) {
  if(!regions?.matches.length) return existing;
  const originals=new Map(existing.map(hit=>[hit.row,hit]));
  const additions=regions.matches.map(hit=>({
    ...(originals.get(hit.row)??{...hit,visualMatch:true,visualBasis:"region",order:hit.region.score}),
    region:hit.region
  }));
  const seen=new Set(), result=[];
  function take(hit) {
    if(hit && !seen.has(hit.row)) {seen.add(hit.row);result.push(hit);}
  }
  const byRow=new Map(additions.map(hit=>[hit.row,hit]));
  const supported=existing.filter(hit=>!regions.weakColor.has(hit.row));
  for(let i=0;i<Math.max(supported.length,additions.length);i++){
    if(supported[i]) take(byRow.get(supported[i].row)??supported[i]);
    take(additions[i]);
  }
  for(const hit of existing) take(hit);
  return result;
}
