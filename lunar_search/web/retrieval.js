import {cosines,loadMatrix} from "./index-cache.js";
import {encodeQuery,loadQueryModel} from "./query.js";
import {planQuery,words} from "./query-plan.js";
import {loadVocabulary,spellingIssue} from "./visual-search.js";
import {scoreList} from "./rerank35.js";

const shortlistSize=12;
const defaultMinimumScore=0.20;

export async function prepareSearch(index,query,onStatus=()=>{},architecture="separate") {
  const text=query.trim(), plan=planQuery(index,text);
  if(plan.identifier) {
    const photo=index.photos.find(p=>p.id===plan.identifier);
    return {plan,lookup:photo?[{photo,identifier:true}]:[]};
  }
  if(plan.crewPerson) {
    const crewName=plan.crewPerson.name, name=" "+words(crewName)+" ";
    const lookup=plan.crewPerson.photos.map(photo=>{
      const proof=photo.sources?.find(s=>s.kind==="caption" && (" "+words(s.label+" "+s.text)+" ").includes(name));
      return {photo,crewName,proof,order:proof?1:0};
    }).sort((a,b)=>b.order-a.order);
    return {plan,lookup};
  }
  plan.spelling=spellingIssue(plan,await loadVocabulary());
  if(!words(text) || plan.spelling) return {plan,lookup:[]};
  const model=await loadQueryModel(onStatus);
  if(model.revision!==index.manifest.query_revision || model.dimensions!==index.manifest.dimensions)
    throw new Error("The query encoder and photo index use different embedding spaces.");
  const queryVector=await encodeQuery(text,onStatus);
  const scores=vectors=>cosines({photos:index.photos,manifest:index.manifest,vectors},queryVector);
  if(architecture==="joint") {
    onStatus("Comparing the query with joint image and annotation vectors…");
    const joint=scores(await loadMatrix(index,"joint"));
    return {plan,photos:index.photos,joint};
  }
  onStatus("Comparing the query with images and annotations…");
  const [pixels,annotations]=await Promise.all([loadMatrix(index,"pixels"),loadMatrix(index,"annotations")]);
  return {plan,photos:index.photos,images:scores(pixels),annotations:scores(annotations)};
}

export function rankSearch(prepared,imageWeight=.5,minimumScore=defaultMinimumScore) {
  if(prepared.lookup) return {plan:prepared.plan,qualified:prepared.lookup};
  const w=Number.isFinite(imageWeight)?Math.min(1,Math.max(0,imageWeight)):.5;
  const cutoff=Number.isFinite(minimumScore)?Math.max(-1,Math.min(1,minimumScore)):defaultMinimumScore;
  const joint=prepared.joint;
  const qualified=prepared.photos.map((photo,row)=>{
    if(joint) return {photo,row,score:joint[row]};
    const pixelScore=prepared.images[row], documentScore=prepared.annotations[row];
    return {photo,row,pixelScore,documentScore,score:w*pixelScore+(1-w)*documentScore};
  }).filter(hit=>hit.score>=cutoff).sort((a,b)=>b.score-a.score || a.row-b.row);
  qualified.forEach((hit,i)=>{hit.rank=i+1;hit.order=-i;});
  return {plan:{...prepared.plan,architecture:joint?"joint":"separate",imageWeight:joint?undefined:w,minimumScore:cutoff},qualified};
}

async function scoreImages(query,head,onStatus) {
  onStatus(`Comparing ${head.length} photos with Jina m0 on local CUDA…`);
  const response=await fetch("/api/rerank-m0",{
    method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({query,ids:head.map(({photo})=>photo.id)})
  });
  const payload=await response.json();
  if(!response.ok) throw new Error(payload.error || "Jina m0 is unavailable.");
  if(!Array.isArray(payload.scores) || payload.scores.length!==head.length || !payload.scores.every(Number.isFinite))
    throw new Error("Jina m0 returned invalid scores.");
  return payload.scores;
}

export async function rerankSearch(ranking,reranker,onStatus=()=>{},cache) {
  if(!["v3.5","m0","m0-webgpu"].includes(reranker) || !ranking.plan.architecture || !ranking.qualified.length)
    return ranking;
  const head=ranking.qualified.slice(0,shortlistSize);
  const query=ranking.plan.text;
  const ids=head.map(hit=>hit.photo.id).join(",");
  const previous=cache?.get(reranker);
  let scores=previous?.scores;
  if(!previous || previous.query!==query || previous.ids!==ids) {
    if(reranker==="m0-webgpu") {
      const {scorePhotos}=await import("./rerank-m0-webgpu.js");
      scores=await scorePhotos(query,head.map(({photo})=>photo.id),onStatus);
    } else {
      scores=reranker==="m0" ? await scoreImages(query,head,onStatus) :
        await scoreList(query,head.map(({photo})=>photo.annotation),onStatus);
    }
    cache?.set(reranker,{query,ids,scores});
  }
  const reranked=head.map((hit,i)=>({...hit,relevance:scores[i]}))
    .sort((a,b)=>b.relevance-a.relevance || b.score-a.score || a.row-b.row);
  const qualified=[...reranked,...ranking.qualified.slice(head.length)].map((hit,i)=>({...hit,rank:i+1,order:-i}));
  return {plan:{...ranking.plan,reranker,rerankedCount:head.length},qualified};
}

export async function searchPhotos(index,query,onStatus=()=>{},options={}) {
  return rerankSearch(rankSearch(await prepareSearch(index,query,onStatus,options.architecture),options.imageWeight,options.minimumScore),
    options.reranker,onStatus);
}
