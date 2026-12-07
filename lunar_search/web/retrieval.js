import {rank} from "./index-cache.js";
import {encodeQuery,loadQueryModel} from "./query.js";
import {eligiblePhotos,planQuery,shortlist,visualIntent,words} from "./query-plan.js";
import {applyThreshold,loadSearchPolicy,rerank} from "./rerank.js";
import {loadVocabulary, mergeVisualMatches, spellingIssue, visualEvidence} from "./visual-search.js";
import {combineRegionMatches, regionCandidates} from "./regions.js";

export async function searchPhotos(index,query,onStatus=()=>{},options={}) {
  const plan=planQuery(index,query);
  const policy=await loadSearchPolicy();
  if(plan.identifier) {
    const photo=index.photos.find(p=>p.id===plan.identifier);
    const hits=photo?[{photo,identifier:true}]:[];
    return {plan,policy,hits,qualified:hits,ranked:hits,all:hits,eligible:hits,rerankingMs:0,shortlistMs:0};
  }
  if (plan.crewPerson) {
    const crewName=plan.crewPerson.name, name=" "+words(crewName)+" ";
    const hits=plan.crewPerson.photos.map(photo=>{
      const proof=photo.sources?.find(s=>s.kind==="caption" && (" "+words(s.label+" "+s.text)+" ").includes(name));
      return {photo,crewName,proof,order:proof?1:0};
    });
    // Directly captioned frames come first; ties retain capture order.
    hits.sort((a,b)=>b.order-a.order);
    return {plan,policy,hits,qualified:hits,ranked:hits,all:hits,eligible:hits,rerankingMs:0,shortlistMs:0};
  }
  const vocabulary=await loadVocabulary();
  plan.spelling=spellingIssue(plan,vocabulary);
  if(plan.spelling || !words(query)){
    return {plan,policy,hits:[],qualified:[],ranked:[],all:[],eligible:[],rerankingMs:0,shortlistMs:0};
  }
  const start=performance.now();
  const model=await loadQueryModel(onStatus);
  if(model.revision!==index.manifest.query_revision)throw new Error("The query model and index revisions do not match.");
  const v=await encodeQuery(plan.text,onStatus);
  const all=rank(index,v,index.photos.length);
  const eligible=eligiblePhotos(all,plan);
  const intent=visualIntent(index,query,plan);
  let visual=intent?.simple ? await visualEvidence(index,intent,all,vocabulary,policy.visual,onStatus) : null;
  const selected=shortlist(eligible,{...policy,shortlist:options.shortlist??policy.shortlist});
  const byRow=new Map(eligible.map((hit,i)=>[hit.row,{...hit,cosineRank:i+1}]));
  function visualCandidates(view) {
    return view.ordered.slice(0,policy.source_shortlist).map(i=>byRow.get(i)).filter(Boolean);
  }
  const pool=new Map(selected.map(h=>[h.row,byRow.get(h.row)]));
  if(visual) for(const h of visualCandidates(visual))pool.set(h.row,h);
  const regionIntent=index.manifest.regions && options.regions!==false && !visual?.broad &&
    (intent || visualIntent(index,query,plan,true));
  const regions=regionIntent ? await regionCandidates(index,query.trim().toLowerCase(),eligible,policy.regions,onStatus) : null;
  for(const hit of regions?.matches??[]) pool.set(hit.row,byRow.get(hit.row));
  const before=performance.now();
  const visualPlan=(view,hits)=>({...plan,evidenceText:view.evidenceText,evidenceRows:new Set(hits.map(h=>h.photo.id))});
  const ranked=await rerank(visual?visualPlan(visual,visualCandidates(visual)):plan,[...pool.values()],onStatus,policy);
  const confirmed=applyThreshold(ranked,policy);
  let evidence=ranked;
  if(!visual && intent && !confirmed.length) {
    visual=await visualEvidence(index,intent,all,vocabulary,policy.visual,onStatus);
    const head=visualCandidates(visual);
    const extra=await rerank(visualPlan(visual,head),head,onStatus,policy);
    evidence=ranked.concat(extra);
  }
  const existing=visual ? await mergeVisualMatches(intent,visual,all,evidence,confirmed,policy.visual,onStatus) : confirmed;
  const qualified=combineRegionMatches(existing,regions);
  return {plan,policy,hits:qualified,qualified,ranked,all,eligible,
    rerankingMs:performance.now()-before,shortlistMs:before-start};
}
