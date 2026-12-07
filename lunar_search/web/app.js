import { loadIndex, loadSequenceMembership } from "./index-cache.js";
import { searchPhotos } from "./retrieval.js";
import { groupMatches } from "./sequences.js";
import { crewDirectory } from "./query-plan.js";
import {regionName} from "./regions.js";

const el=id=>document.getElementById(id);
const number=value=>value.toLocaleString("en-US");
const dialog=el("detail");
let indexPromise, memberships, busy=false;
let activeGroup=null, frameIndex=0;
let currentSearch=null;
let resultGroups=[], resultPage=0;
const pageSize=128;
function visualLabel(hit) {
  if(hit.visualBasis==="region")return "Photo region match";
  if(hit.visualBasis==="tag")return "Visual tag match";
  if(hit.visualBasis==="group")return "Related visual subjects";
  return "Visual similarity";
}
function status(text, error=false) {
  el("status").textContent=text;
  el("status").dataset.error=String(error);
}
function ensureIndex() {
  if(!indexPromise) indexPromise=loadIndex(status).catch(error=>{indexPromise=undefined;throw error});
  return indexPromise;
}
function displayFrame(position) {
  if(!activeGroup || position<0 || position>=activeGroup.frames.length)return;
  frameIndex=position;
  const photo=activeGroup.frames[position], hit=activeGroup.matches.get(photo.id);
  el("detail-title").textContent=photo.id;
  const full=document.createElement("img");
  const toggle=el("toggle-region"), canvas=el("region-view");
  toggle.hidden=!hit?.region;
  toggle.disabled=true;
  toggle.setAttribute("aria-pressed","false");
  toggle.textContent="View matched crop";
  canvas.hidden=true;
  if(hit?.region) {
    const corner=hit.region.corner;
    full.addEventListener("load",()=>{
      if(full===el("full"))toggle.disabled=false;
    },{once:true});
    toggle.onclick=()=>{
      const zoom=canvas.hidden;
      if(zoom) {
        const w=Math.round(full.naturalWidth*.6), h=Math.round(full.naturalHeight*.6);
        const scale=Math.min(1,1400/Math.max(w,h));
        canvas.width=Math.max(1,Math.round(w*scale));canvas.height=Math.max(1,Math.round(h*scale));
        canvas.getContext("2d").drawImage(full,corner%2?full.naturalWidth-w:0,corner>=2?full.naturalHeight-h:0,w,h,0,0,canvas.width,canvas.height);
        canvas.setAttribute("aria-label",regionName(corner)+" crop of "+photo.id);
      }
      full.hidden=zoom;canvas.hidden=!zoom;
      toggle.textContent=zoom?"View full photo":"View matched crop";
      toggle.setAttribute("aria-pressed",String(zoom));
    };
  } else toggle.onclick=null;
  full.id="full";full.alt=photo.description;full.src="/image/"+photo.id;
  el("full").replaceWith(full);
  el("meta").textContent=[photo.camera,photo.utc].filter(Boolean).join(" · ");
  el("description").textContent=photo.description;
  let matchText="Neighboring exposure in this sequence";
  if(hit?.crewName)matchText=(hit.proof?"NASA’s photo caption names ":"The project annotation names ")+hit.crewName+".";
  else if(hit?.visualMatch)matchText=visualLabel(hit)+" · Image and annotation cosine "+hit.score.toFixed(3);
  else if(hit)matchText=hit.identifier ? "Exact NASA image ID" : "Search match · "+hit.relevance.toFixed(3)+"   |   Image and annotation cosine · "+hit.score.toFixed(3);
  if(hit?.region)matchText+=" · "+regionName(hit.region.corner)+" crop cosine "+hit.region.cosine.toFixed(3);
  el("cosine").textContent=matchText;
  const proof=el("proof"),source=hit?.proof??photo.sources?.[0];proof.hidden=!source;
  if(source){proof.href=source.url;proof.textContent=source.label;}else{proof.removeAttribute("href");proof.textContent="";}
  el("annotation").textContent=photo.annotation;
  el("original").href="/image/"+photo.id; el("nasa").href=photo.url;
  const count=activeGroup.frames.length;
  el("sequence-nav").hidden=count<2;
  el("frame-position").textContent=count>1 ? `Frame ${position+1} of ${count}` : "";
  el("previous-frame").disabled=position===0;
  el("next-frame").disabled=position===count-1;
}
function showDetail(group) {
  activeGroup=group;
  displayFrame(group.frames.findIndex(photo=>photo.id===group.cover.photo.id));
  dialog.showModal();
}
function renderPage() {
  const groups=resultGroups, start=resultPage*pageSize;
  const fragment=document.createDocumentFragment();
  for(const group of groups.slice(start,start+pageSize)) {
    const p=group.cover.photo, count=group.frames.length, button=document.createElement("button");
    button.type="button";button.className="card";button.dataset.id=p.id;
    button.setAttribute("aria-label",count>1 ? `View sequence of ${count} exposures, starting at ${p.id}` : "Open "+p.id);
    const img=document.createElement("img");
    img.alt="";img.loading=fragment.childElementCount<3?"eager":"lazy";img.decoding="async";img.src="/preview/"+p.id;
    const body=document.createElement("span");body.className="body";
    const id=document.createElement("span");id.className="id";id.textContent=p.id;
    const desc=document.createElement("span");desc.className="clip";desc.textContent=p.description;
    body.append(id,desc);
    if(group.cover.visualMatch || group.cover.region) {
      const basis=document.createElement("span");
      basis.className="match-basis";
      basis.textContent=group.cover.region ? "Matched crop · "+regionName(group.cover.region.corner) : visualLabel(group.cover);
      body.append(basis);
    }
    if(count>1){
      const action=document.createElement("span");action.className="sequence-action";
      action.textContent=`View sequence · ${count} exposures`;body.append(action);
    }
    button.append(img,body);button.addEventListener("click",()=>showDetail(group));fragment.append(button);
  }
  el("results").replaceChildren(fragment);
  const pages=Math.ceil(groups.length/pageSize);
  el("result-pages").hidden=pages<=1;
  el("result-page").max=String(pages || 1);
  el("result-page").value=String(resultPage+1);
  el("page-position").textContent=pages ? "of "+number(pages) : "";
  el("previous-results").disabled=resultPage===0;
  el("next-results").disabled=resultPage+1>=pages;
  el("welcome").hidden=true;
  el("empty").hidden=groups.length>0;
  el("results-title").textContent=groups.length ? "Matching photos" : "No matching photos";
  el("results-section").hidden=false;
  document.body.classList.add("has-results");
}
function displayResults() {
  if (!currentSearch) return;
  const {data,qualified,plan,policy}=currentSearch;
  const grouped=el("group-sequences").checked;
  const groups=groupMatches(qualified,grouped && memberships ? memberships : new Map());
  const count=qualified.length;
  const counts=count===groups.length
    ? number(count)+(count===1 ? " match" : " matches")
    : number(count)+" matching photos in "+number(groups.length)+(groups.length===1 ? " result" : " results");
  let detail;
  if (plan.spelling) detail="Check the spelling of “"+plan.spelling.word+"”.";
  else if (plan.identifier) detail="NASA image ID · "+plan.identifier;
  else if (plan.crewPerson) detail=plan.crewPerson.name+" · "+counts;
  else {
    const visualCount=qualified.filter(hit=>hit.visualMatch).length;
    detail=number(data.photos.length)+" photos searched · "+counts+
      (visualCount?" · "+number(visualCount)+" from visual and subject evidence":" · Minimum text relevance "+policy.minimum_score.toFixed(2));
    if (plan.displayTags.length) detail+=" · "+plan.displayTags.join(plan.any?" or ":" and ");
    if (plan.excludedLabels.length) detail+=" · Excluding "+plan.excludedLabels.join(", ");
  }
  el("rank-info").textContent=detail;
  el("group-control").hidden=!memberships || !qualified.some(hit=>memberships.has(hit.photo.id));
  resultGroups=groups;resultPage=0;renderPage();
}
async function submit(query) {
  if(busy||!query.trim())return;
  busy=true;el("submit").disabled=true;el("search-form").setAttribute("aria-busy","true");
  try {
    const data=await ensureIndex();
    status("Searching the photo archive…");
    const {qualified,plan,policy}=await searchPhotos(data,query,status);
    let sequenceStatus="";
    if(qualified.length && !memberships){
      try {memberships=await loadSequenceMembership(data);}
      catch {sequenceStatus=" · Sequence data unavailable";}
    }
    el("empty").textContent=plan.spelling ? "Enter a complete search term." : plan.identifier ? "No active photo with this ID in the downloaded PDS collection." : "Try a visible object, a crew member, or a lunar feature.";
    currentSearch={data,qualified,plan,policy};
    displayResults();
    status((plan.spelling?"Spelling check":plan.identifier?"Archive lookup":plan.crewPerson?"Crew catalog":"WebGPU")+" · "+data.cache+sequenceStatus);
  } catch(error) {
    currentSearch=null;document.body.classList.remove("has-results");
    el("results-section").hidden=true;el("welcome").hidden=false;
    status(error.message || String(error),true);
  } finally {busy=false;el("submit").disabled=false;el("search-form").removeAttribute("aria-busy");}
}
el("search-form").addEventListener("submit",event=>{event.preventDefault();submit(el("query").value)});
const narrow=matchMedia("(max-width: 620px)");
function setSearchHint() {
  el("query").placeholder=narrow.matches?"Describe a photo":"Describe a photo or lunar feature";
}
setSearchHint();
narrow.addEventListener("change",setSearchHint);
function queryButton(query, className) {
  const button=document.createElement("button");
  button.type="button";button.className=className;button.textContent=query;
  button.addEventListener("click",()=>{if(!busy){el("query").value=query;submit(query);}});
  return button;
}

function renderExamples() {
  const queries = [
    "Photos mapped to Orientale basin",
    "Earth above the Moon’s horizon",
    "Long bright rays spreading outward from Ohm crater",
    "A wristwatch floating in front of Earth",
    "The pale swirl of Reiner Gamma",
    "A beaded bracelet floating by Orion’s window",
    "Jeremy Hansen seen from behind holding a camera at Orion’s window",
    "Jeremy Hansen shaving with an electric razor",
    "Regulus and Alphard in the same star field",
    "Victor Glover and Christina Koch both wearing wristwatches",
  ];
  const firstCount=4;
  const buttons=queries.map(query=>queryButton(query,"example-query"));
  const more=el("more-examples");
  function expand(open) {
    buttons.forEach((button,i)=>{button.hidden=!open && i>=firstCount;});
    more.setAttribute("aria-expanded",String(open));
    more.querySelector("span").textContent=open?"Fewer examples":"More examples";
  }
  el("example-list").replaceChildren(...buttons);
  more.hidden=buttons.length<=firstCount;
  expand(false);
  more.addEventListener("click",()=>expand(more.getAttribute("aria-expanded")!=="true"));
}

function renderCrew(data) {
  const people=[...crewDirectory(data).byName.values()].sort((a,b)=>a.name.split(" ").at(-1).localeCompare(b.name.split(" ").at(-1)));
  el("crew-list").replaceChildren(...people.map(person=>{
    const button=queryButton(person.name,"crew-query");
    const count=document.createElement("span");
    count.textContent=number(person.photos.length);
    button.append(" ",count);
    button.setAttribute("aria-label",person.name+", "+person.photos.length+" photos");
    return button;
  }));
}

el("group-sequences").addEventListener("change",displayResults);
el("previous-results").addEventListener("click",()=>{if(resultPage>0){resultPage--;renderPage();}});
el("next-results").addEventListener("click",()=>{if((resultPage+1)*pageSize<resultGroups.length){resultPage++;renderPage();}});
el("result-page").addEventListener("change",event=>{
  const page=event.currentTarget.valueAsNumber, pages=Math.ceil(resultGroups.length/pageSize);
  if(Number.isInteger(page) && page>=1 && page<=pages) resultPage=page-1;
  renderPage();
});
renderExamples();
el("close").addEventListener("click",()=>dialog.close());
el("previous-frame").addEventListener("click",()=>displayFrame(frameIndex-1));
el("next-frame").addEventListener("click",()=>displayFrame(frameIndex+1));
document.addEventListener("keydown",event=>{
  if(!dialog.open || !activeGroup || activeGroup.frames.length<2 || event.defaultPrevented ||
     event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
     event.target.closest?.("input,textarea,select,[contenteditable=true]"))return;
  if(event.key!=="ArrowLeft" && event.key!=="ArrowRight")return;
  event.preventDefault();displayFrame(frameIndex+(event.key==="ArrowRight"?1:-1));
});
dialog.addEventListener("close",()=>{activeGroup=null;el("full").removeAttribute("src");});
ensureIndex().then(data=>{
  renderCrew(data);
  if(!busy && !currentSearch)status(number(data.photos.length)+" photos · "+data.cache);
}).catch(error=>status(error.message,true));
