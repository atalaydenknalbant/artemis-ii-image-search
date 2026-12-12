import {cosines,loadExposures,loadMatrix,loadVisibleSubjects} from "./index-cache.js";
import {encodeQuery,loadQueryModel,queryEmbedding,queryScope} from "./query.js";
import {planQuery,words} from "./query-plan.js";
import {loadVocabulary,spellingIssue} from "./visual-search.js";
import {scoreList} from "./rerank35.js";

const shortlistSize=12;
const defaultMinimumScore=0.20;
const exclusionWeight=0.4;
const originalQueryWeight=0.4;
const exclusionResultLimit=512;

async function prepareQueryVector(index,text,onStatus) {
  const {vector,negationScore}=await queryEmbedding(text,onStatus);
  if(negationScore<=0) return {vector};

  onStatus("Reading the requested scene and exclusions…");
  const {scene,exclusions}=await queryScope(text,onStatus);
  if(!exclusions.length) return {vector};

  const [{clarity},subjects]=await Promise.all([loadExposures(index),loadVisibleSubjects(index)]);
  const terms=new Set(exclusions.map(words));
  const reviewed=new Set(subjects.flat().map(words));
  const semanticTerms=exclusions.filter(term=>!reviewed.has(words(term)));
  const positive=scene ? await encodeQuery(scene,onStatus) : vector;
  const contrast=positive.map((value,i)=>(1-originalQueryWeight)*value+originalQueryWeight*vector[i]);
  // Reviewed subjects can be excluded directly. For other subjects use their embedding as well.
  for(const term of semanticTerms) {
    const negative=await encodeQuery(term,onStatus);
    for(let i=0;i<contrast.length;i++) contrast[i]-=exclusionWeight*negative[i]/semanticTerms.length;
  }
  const norm=Math.hypot(...contrast);
  const eligible=index.photos.map((photo,row)=>clarity?.[row]!==0 &&
    !subjects[row].concat(photo.tags).some(tag=>terms.has(words(tag))));
  return {vector:norm>0 ? contrast.map(value=>value/norm) : vector,eligible,exclusions};
}

export async function prepareSearch(index,query,onStatus=()=>{},architecture=index.manifest?.joint?"joint":"separate") {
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
  const {vector,eligible,exclusions}=await prepareQueryVector(index,text,onStatus);
  if(exclusions) plan.exclusions=exclusions;
  const scores=vectors=>cosines({photos:index.photos,manifest:index.manifest,vectors},vector);
  if(architecture==="joint") {
    onStatus("Comparing the query with joint image and annotation vectors…");
    return {plan,photos:index.photos,joint:scores(await loadMatrix(index,"joint")),eligible};
  }
  onStatus("Comparing the query with images and annotations…");
  const [pixels,annotations]=await Promise.all([loadMatrix(index,"pixels"),loadMatrix(index,"annotations")]);
  return {plan,photos:index.photos,images:scores(pixels),annotations:scores(annotations),eligible};
}

export function rankSearch(prepared,imageWeight=.5,minimumScore=defaultMinimumScore) {
  if(prepared.lookup) return {plan:prepared.plan,qualified:prepared.lookup};
  const w=Number.isFinite(imageWeight)?Math.min(1,Math.max(0,imageWeight)):.5;
  const cutoff=Number.isFinite(minimumScore)?Math.max(-1,Math.min(1,minimumScore)):defaultMinimumScore;
  const joint=prepared.joint;
  const ranked=prepared.photos.map((photo,row)=>{
    if(joint) return {photo,row,score:joint[row]};
    const pixelScore=prepared.images[row], documentScore=prepared.annotations[row];
    return {photo,row,pixelScore,documentScore,score:w*pixelScore+(1-w)*documentScore};
  }).filter(hit=>hit.score>=cutoff && (!prepared.eligible || prepared.eligible[hit.row]))
    .sort((a,b)=>b.score-a.score || a.row-b.row);
  const qualified=prepared.eligible ? ranked.slice(0,exclusionResultLimit) : ranked;
  qualified.forEach((hit,i)=>{hit.rank=i+1;hit.order=-i;});
  return {plan:{...prepared.plan,architecture:joint?"joint":"separate",imageWeight:joint?undefined:w,minimumScore:cutoff},qualified};
}

export async function rerankSearch(ranking,reranker,onStatus=()=>{},cache) {
  if(!["v3.5","nemotron"].includes(reranker) || !ranking.plan.architecture || !ranking.qualified.length)
    return ranking;
  const head=ranking.qualified.slice(0,shortlistSize);
  const query=ranking.plan.text;
  const candidates=head.map(({photo})=>({id:photo.id,annotation:photo.annotation}));
  const candidateKey=JSON.stringify(candidates);
  const previous=cache?.get(reranker);
  let scores=previous?.scores;
  if(!previous || previous.query!==query || previous.candidateKey!==candidateKey) {
    if(reranker==="nemotron") {
      const {scorePhotos}=await import("./photo-reranker-client.js");
      scores=await scorePhotos(query,candidates,onStatus);
    } else {
      scores=await scoreList(query,candidates.map(candidate=>candidate.annotation),onStatus);
    }
    cache?.set(reranker,{query,candidateKey,scores});
  }
  const reranked=head.map((hit,i)=>({...hit,relevance:scores[i]}));
  // Nemotron sees the photo and annotation. Only the text reranker in
  // joint mode is limited to breaking cosine ties.
  const rerankerFirst=reranker==="nemotron" || ranking.plan.architecture==="separate";
  reranked.sort(rerankerFirst ?
    (a,b)=>b.relevance-a.relevance || b.score-a.score || a.row-b.row :
    (a,b)=>b.score-a.score || b.relevance-a.relevance || a.row-b.row);
  const qualified=[...reranked,...ranking.qualified.slice(head.length)].map((hit,i)=>({...hit,rank:i+1,order:-i}));
  return {plan:{...ranking.plan,reranker,rerankerFirst,rerankedCount:head.length},qualified};
}

export async function searchPhotos(index,query,onStatus=()=>{},options={}) {
  return rerankSearch(rankSearch(await prepareSearch(index,query,onStatus,options.architecture),options.imageWeight,options.minimumScore),
    options.reranker,onStatus);
}
