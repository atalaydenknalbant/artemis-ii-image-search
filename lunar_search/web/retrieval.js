import {rank} from "./index-cache.js";
import {encodeQuery,loadQueryModel} from "./query.js";
import {eligiblePhotos,planQuery,shortlist,words} from "./query-plan.js";
import {applyThreshold,loadSearchPolicy,rerank} from "./rerank.js";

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
  const start=performance.now();
  const model=await loadQueryModel(onStatus);
  if(model.revision!==index.manifest.query_revision)throw new Error("The query model and index revisions do not match.");
  const v=await encodeQuery(plan.text,onStatus);
  const all=rank(index,v,index.photos.length);
  const eligible=eligiblePhotos(all,plan);
  const selected=shortlist(eligible,{...policy,shortlist:options.shortlist??policy.shortlist});
  const ranks=new Map(eligible.map((hit,i)=>[hit.photo.id,i+1]));
  const candidates=selected.map(hit=>({...hit,cosineRank:ranks.get(hit.photo.id)}));
  const before=performance.now();
  const ranked=await rerank(plan,candidates,onStatus,policy);
  const qualified=applyThreshold(ranked,policy);
  return {plan,policy,hits:qualified,qualified,ranked,all,eligible,
    rerankingMs:performance.now()-before,shortlistMs:before-start};
}
