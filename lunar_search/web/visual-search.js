import {cosines, loadExposures} from "./index-cache.js";
import {encodeQuery} from "./query.js";
import {scorePassages} from "./rerank.js";
import {terms} from "./query-plan.js";

const contexts = new WeakMap();
let vocabulary;
let missionBaseline;

export function loadVocabulary() {
  if (!vocabulary) vocabulary = fetch("/visual-lexicon.json").then(async response => {
    if (!response.ok) throw new Error("Could not load the search vocabulary.");
    const data = await response.json();
    return {words:new Set(data.words.split(" ")), senses:data.senses, inflections:data.inflections, taxonomy:data.taxonomy};
  }).catch(error => { vocabulary=undefined; throw error; });
  return vocabulary;
}

function lemma(word, lexicon) {
  const options = [Object.hasOwn(lexicon.inflections,word) ? lexicon.inflections[word] : null, word];
  if (word.endsWith("ies")) options.push(word.slice(0,-3)+"y");
  if (word.endsWith("es")) options.push(word.slice(0,-2));
  if (word.endsWith("s")) options.push(word.slice(0,-1));
  return options.find(w=>w && Object.hasOwn(lexicon.senses,w)) || options.find(w=>lexicon.words.has(w)) || word;
}

export function spellingIssue(plan, lexicon) {
  for(const {word,incomplete} of plan.spellingCandidates) {
    if(lexicon.words.has(lemma(word,lexicon))) continue;
    if(incomplete) return {word};
    for(let i=0;i<word.length;i++) {
      if(i+1<word.length) {
        const swap=word.slice(0,i)+word[i+1]+word[i]+word.slice(i+2);
        if(Object.hasOwn(lexicon.senses,swap)) return {word};
      }
      if(word[i]===word[i+1]) {
        const shorter=word.slice(0,i)+word.slice(i+1);
        if(Object.hasOwn(lexicon.senses,shorter)) return {word};
      }
    }
  }
  return null;
}

function dot(a,b) {
  let value=0;
  for (let k=0;k<a.length;k++) value+=a[k]*b[k];
  return value;
}

function quantile(sorted, fraction) {
  return sorted[Math.floor((sorted.length-1)*fraction)];
}

// Look up noun ancestry lazily in the general English database. New searches
// and new catalog tags use the same hierarchy without any per-topic mapping.
function nounHierarchy(lexicon) {
  const {terms:entries,parents}=lexicon.taxonomy, ancestry=new Map(), levels=new Map(), cache=new Map();
  function ancestors(id) {
    if(!ancestry.has(id)) {
      const direct=Array.isArray(parents[id])?parents[id]:[parents[id]];
      const result=new Set([id]);
      let depth=1;
      for(const parent of direct) {
        for(const ancestor of ancestors(parent)) result.add(ancestor);
        depth=Math.max(depth,1+levels.get(parent));
      }
      ancestry.set(id,result);levels.set(id,depth);
    }
    return ancestry.get(id);
  }
  function lookup(word) {
    if(cache.has(word))return cache.get(word);
    const forms=[word, Object.hasOwn(lexicon.inflections,word)?lexicon.inflections[word]:null];
    if(word.endsWith("ies"))forms.push(word.slice(0,-3)+"y");
    if(word.endsWith("es"))forms.push(word.slice(0,-2));
    if(word.endsWith("s"))forms.push(word.slice(0,-1));
    const base=forms.find(w=>w && Object.hasOwn(entries,w));
    let item=null;
    if(base) {
      const ids=Array.isArray(entries[base])?entries[base]:[entries[base]];
      item={base,primary:ancestors(ids[0]),all:new Set(ids.flatMap(id=>[...ancestors(id)]))};
    }
    cache.set(word,item);
    return item;
  }
  return {lookup,levels};
}

// Infer a broader noun class from the values of an observed catalog field.
// Look at the primary noun sense of other tags only; a speculative or
// illustrated subject cannot establish a new observation.
function relatedFieldRows(records, tags, nouns) {
  const present=records.find(record=>record.value===null);
  const values=records.filter(record=>record.value!==null).map(record=>record.value.toLowerCase());
  if (!present || values.length<3) return null;
  const entries=values.map(nouns.lookup);
  if (entries.some(entry=>!entry)) return null;
  const common=[...entries[0].all].filter(id=>entries.every(entry=>entry.all.has(id)) && nouns.levels.get(id)>=4);
  if (!common.length) return null;
  const family=common.sort((a,b)=>nouns.levels.get(b)-nouns.levels.get(a) || a-b)[0];
  const documented=new Set(values), rows=new Set(present.rows);
  for (const [tag,members] of tags) {
    if (/\b(?:possible|candidate|suspected|unidentified|uncertain|unresolved|no|not|diagram|illustration|schematic|reference)\b/i.test(tag)) continue;
    const name=tag.toLowerCase(), terms=[name,...name.split(/[^a-z]+/)];
    if (terms.some(word=>{
      const entry=nouns.lookup(word);
      return entry && !documented.has(entry.base) && entry.primary.has(family);
    })) for(const i of members) rows.add(i);
  }
  return rows.size>present.rows.length ? [...rows] : null;
}

async function buildContext(index,lexicon) {
  const response=await fetch("/api/visual-groups",{cache:"no-store"});
  if (!response.ok) throw new Error("Could not load the visible-subject groups.");
  const extra=await response.json();
  if (extra.catalog!==index.manifest.photos.sha256) throw new Error("Visual group rows and photo index differ.");
  const tags=new Map(), count=index.photos.length;
  for (const [i,photo] of index.photos.entries()) {
    for (const tag of new Set(photo.tags)) {
      if (!tags.has(tag)) tags.set(tag,[]);
      tags.get(tag).push(i);
    }
  }
  const fields=new Map();
  for (const item of extra.groups) {
    const group=item.rows;
    if (!Array.isArray(group) || group.some((n,i)=>!Number.isInteger(n)||n<0||n>=count||(i>0&&n<=group[i-1]))) {
      throw new Error("Invalid visible-subject group.");
    }
    if(!fields.has(item.field)) fields.set(item.field,[]);
    fields.get(item.field).push(item);
  }
  const groups=extra.groups.map(item=>item.rows);
  const nouns=nounHierarchy(lexicon);
  for(const records of fields.values()) {
    const related=relatedFieldRows(records,tags,nouns);
    if(related)groups.push(related);
  }
  const exposures=await loadExposures(index).catch(()=>({clarity:null}));
  return {groups:groups.filter(g=>g.length>=3 && g.length<count), tags, photos:index.photos, clarity:exposures.clarity};
}

function contextFor(index,lexicon) {
  if (!contexts.has(index)) contexts.set(index,buildContext(index,lexicon).catch(error=>{
    contexts.delete(index);throw error;
  }));
  return contexts.get(index);
}

function article(phrase) {
  if (/^(a|an|the) /.test(phrase) || /s$/.test(phrase)) return phrase;
  return (/^[aeiou]/.test(phrase)?"an ":"a ")+phrase;
}

// Choose among dictionary senses by how well each describes the first pass
// of actual images. A completely unfamiliar phrase still has a pixel route.
export async function visualEvidence(index, intent, initial, lexicon, settings, onStatus) {
  onStatus("Comparing the query with the photo gallery…");
  const context=await contextFor(index,lexicon);
  const phrase=intent.phrase, name=lemma(phrase,lexicon);
  const definitions=Object.hasOwn(lexicon.senses,name) ? lexicon.senses[name] : [];
  const literalVector=await encodeQuery(phrase[0].toUpperCase()+phrase.slice(1),onStatus);
  const photoVector=await encodeQuery("A photo of "+article(phrase),onStatus);
  const literal=cosines(index,literalVector), photo=cosines(index,photoVector);
  const candidates=initial.filter(hit=>!context.clarity || context.clarity[hit.row]>=settings.minimum_clarity).slice(0,24);
  const centroid=new Float64Array(literalVector.length);
  for (const {row} of candidates) {
    for (let k=0;k<centroid.length;k++) centroid[k]+=index.vectors[row*centroid.length+k]/candidates.length;
  }
  let chosen=null, senseName=name, meaningVector=photoVector, bestFit=-Infinity;
  for (const [synonyms,definition] of definitions) {
    const passage=[name,synonyms,definition].filter(Boolean).join(". ");
    const vec=await encodeQuery("A photograph of "+passage,onStatus);
    const fit=dot(centroid,vec)+0.2*dot(literalVector,vec);
    if (fit>bestFit) {
      bestFit=fit;chosen=definition;meaningVector=vec;
      senseName=synonyms.split(", ")[0] || name;
    }
  }
  const meaning=chosen ? cosines(index,meaningVector) : photo;
  const phraseForEvidence=chosen || article(phrase);
  const evidenceText="A photograph showing "+phraseForEvidence+" on the Artemis II mission";
  const contextual=cosines(index,await encodeQuery(evidenceText,onStatus));
  if (!missionBaseline) missionBaseline=encodeQuery("An Artemis II mission photograph").catch(e=>{missionBaseline=undefined;throw e;});
  if (!context.general) context.general=cosines(index,await missionBaseline);
  const general=context.general;
  const values=new Float64Array(literal.length), support=new Float64Array(literal.length);
  const focused=intent.focus ? cosines(index,await encodeQuery(intent.focus,onStatus)) : null;
  let strong=false;
  for (let i=0;i<values.length;i++) {
    support[i]=(literal[i]+photo[i]+meaning[i])/3;
    values[i]=support[i]+0.45*(contextual[i]-general[i]);
    if ((!context.clarity || context.clarity[i]>=settings.minimum_clarity) &&
        literal[i]>=settings.literal_anchor && photo[i]>=settings.photo_anchor) strong=true;
  }
  const sorted=Float64Array.from(values).sort();
  const ordered=Array.from(values.keys()).sort((i,j)=>values[j]-values[i] || i-j);
  const broad=intent.simple && !focused && quantile(Float64Array.from(literal).sort(),.5)>=settings.broad_median &&
    quantile(Float64Array.from(photo).sort(),.5)>=settings.broad_median;
  return {context,values,support,literal,photo,focused,strong,sorted,ordered,broad,evidenceText,senseName};
}

async function broadMatches(visual,settings,onStatus) {
  const sorted=Float64Array.from(visual.support).sort();
  const median=quantile(sorted,.5);
  const deviations=Float64Array.from(sorted,v=>Math.abs(v-median)).sort();
  const spread=Math.max(0.01,1.4826*quantile(deviations,.5));
  const peerFloor=median-settings.group_spread*spread;
  const core=Uint8Array.from(visual.support,x=>x>=peerFloor);
  const total=core.reduce((a,x)=>a+x,0);
  const directFloor=Math.max(median+2*spread,quantile(sorted,.9)+.45*(sorted.at(-1)-quantile(sorted,.9)));
  const selected=Uint8Array.from(visual.support,(x,i)=>x>=directFloor &&
    (!visual.context.clarity || visual.context.clarity[i]>=settings.minimum_clarity));
  // One pass over unmodified archive groups. No category is assigned to a
  // particular query, and an individual high similarity can qualify on its own.
  function agrees(rows) {
    let count=0;for (const row of rows) count+=core[row];
    const inside=count/rows.length, outside=(total-count)/(core.length-rows.length);
    return inside>=settings.group_agreement && inside-outside>=settings.group_lift;
  }
  for (const rows of visual.context.groups) {
    if (agrees(rows)) for(const row of rows) selected[row]=2;
  }
  const additional=[...visual.context.tags].filter(([,rows])=>rows.length>=3 && rows.length<core.length &&
    rows.some(row=>!selected[row]) && agrees(rows));
  if(additional.length) {
    const passages=additional.map(([tag])=>"A photograph of "+tag+".");
    const related=await scorePassages("A photo of "+visual.senseName,passages,onStatus);
    const neutral=await scorePassages("A photograph",passages,onStatus);
    const proposed=new Set();
    additional.forEach(([,rows],i)=>{
      if(related[i]>=settings.tag_support && related[i]-neutral[i]>=settings.evidence_lift) {
        for(const row of rows) if(!selected[row] && core[row]) proposed.add(row);
      }
    });
    if(proposed.size) {
      const rows=[...proposed], passages=rows.map(row=>visual.context.photos[row].description);
      const specific=await scorePassages("A photo of "+visual.senseName,passages,onStatus);
      const background=await scorePassages("A photograph",passages,onStatus);
      rows.forEach((row,i)=>{if(specific[i]-background[i]>=settings.evidence_lift) selected[row]=2;});
    }
  }
  return selected;
}

export async function mergeVisualMatches(intent, visual, initial, ranked, verified, settings,onStatus) {
  const byRow=new Map(ranked.map(h=>[h.row,h]));
  const allByRow=new Map(initial.map(h=>[h.row,h]));
  const existing=new Set(verified.map(h=>h.row));
  const selected=visual.broad?await broadMatches(visual,settings,onStatus):null;
  const background=quantile(visual.sorted,.90), top=visual.sorted.at(-1);
  const floor=background+settings.visual_fraction*(top-background);
  const softFloor=background+settings.corroborated_fraction*(top-background);
  const contextOnly = !visual.strong && !intent.attested;
  const tagMatches=new Set();
  if(intent.simple && !selected) {
    for(const [tag,rows] of visual.context.tags) {
      if(/\b(?:no|not|without|uncertain|unidentified|candidate)\b/i.test(tag))continue;
      const observed=terms(tag);
      if(intent.terms.every(word=>observed.has(word))) for(const i of rows)tagMatches.add(i);
    }
  }
  const viewFloors=[visual.literal,visual.photo].map(values=>{
    const sorted=Float64Array.from(values).sort(),base=quantile(sorted,.9);
    return base+.45*(sorted.at(-1)-base);
  });
  const extra=[];
  for(const row of visual.ordered) {
    if(existing.has(row))continue;
    const prior=byRow.get(row);
    if(prior && !prior.supported)continue;
    if(visual.focused && visual.focused[row]<settings.focus_floor)continue;
    if(selected) {
      if(!selected[row]) continue;
    } else if(!tagMatches.has(row)) {
      if(visual.context.clarity && visual.context.clarity[row]<settings.minimum_clarity)continue;
      const evidence=prior?.semanticEvidence ?? 0;
      const corroborated=evidence>=settings.semantic_support && (prior?.semanticLift??0)>=settings.evidence_lift;
      if(contextOnly && !corroborated)continue;
      if(!corroborated && (visual.literal[row]<viewFloors[0] || visual.photo[row]<viewFloors[1]))continue;
      const cutoff=!intent.simple ? Math.max(floor,background+.82*(top-background)) : corroborated?softFloor:floor;
      if(visual.values[row]<cutoff || (!visual.strong && visual.photo[row]<settings.photo_floor))continue;
    }
    const hit=allByRow.get(row);
    const visualBasis=selected?.[row]===2?"group":tagMatches.has(row)?"tag":"embedding";
    extra.push({...hit,visualMatch:true,visualBasis,order:visual.values[row]+0.12*(prior?.semanticEvidence??0)});
  }
  extra.sort((a,b)=>b.order-a.order||a.row-b.row);
  return verified.concat(extra);
}
