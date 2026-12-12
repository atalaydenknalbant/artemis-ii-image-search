import { loadIndex, loadSequenceMembership } from "./index-cache.js";
import { prepareSearch, rankSearch, rerankSearch } from "./retrieval.js";
import { groupMatches } from "./sequences.js";
import { crewDirectory } from "./query-plan.js";

const el=id=>document.getElementById(id);
const number=value=>value.toLocaleString("en-US");
const dialog=el("detail");
const weightPresets=document.querySelectorAll("[data-image-weight]");
let indexPromise, memberships, busy=false;
let activeGroup=null, frameIndex=0;
let currentSearch=null, rankingTicket=0, rankingTimer, weightFrame, rerankQueue=Promise.resolve();
let resultGroups=[], resultPage=0;
const pageSize=128;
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
  full.id="full";full.alt=photo.description;full.src="/image/"+photo.id;
  el("full").replaceWith(full);
  el("meta").textContent=[photo.camera,photo.utc].filter(Boolean).join(" · ");
  el("description").textContent=photo.description;
  let matchText="Neighboring exposure in this sequence";
  if(hit?.crewName)matchText=(hit.proof?"NASA’s photo caption names ":"The project annotation names ")+hit.crewName+".";
  else if(hit?.identifier)matchText="Exact NASA image ID";
  else if(hit) {
    const joint=currentSearch.plan.architecture==="joint";
    matchText="Rank "+number(hit.rank)+(joint?" · Joint cosine ":" · Combined ")+hit.score.toFixed(4);
    if(!joint) matchText+=" · Annotation "+hit.documentScore.toFixed(4)+" · Image "+hit.pixelScore.toFixed(4);
    if(Number.isFinite(hit.relevance)) matchText+=" · Reranker "+hit.relevance.toFixed(4);
  }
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
    if(group.cover.rank) {
      const basis=document.createElement("span");
      basis.className="match-basis";
      basis.textContent="#"+number(group.cover.rank)+" · "+group.cover.score.toFixed(4);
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
  el("results-title").textContent=!groups.length?"No matching photos":
    currentSearch.plan.architecture?"Ranked photos":"Matching photos";
  el("results-section").hidden=false;
  document.body.classList.add("has-results");
}
function displayFusion(ranking) {
  const measured=Boolean(ranking.plan.architecture), joint=ranking.plan.architecture==="joint";
  el("annotation-score-column").hidden=el("image-score-column").hidden=joint;
  el("score-column").textContent=joint?"Joint cosine":"Combined";
  el("fusion-preview").hidden=!measured || !ranking.qualified.length;
  el("fusion-rows").replaceChildren(...(measured?ranking.qualified.slice(0,4).map(hit=>{
    const row=document.createElement("tr"), first=document.createElement("td"), link=document.createElement("button");
    link.type="button";link.textContent=hit.photo.id;
    link.addEventListener("click",()=>showDetail(groupMatches([hit],new Map())[0]));
    first.append(link);row.append(first);
    for(const value of joint?[hit.score]:[hit.documentScore,hit.pixelScore,hit.score]){
      const cell=document.createElement("td");
      cell.textContent=value.toFixed(4);
      row.append(cell);
    }
    return row;
  }):[]));
}

function displayResults() {
  if(!currentSearch) return;
  const {qualified,plan}=currentSearch;
  const groups=groupMatches(qualified,el("group-sequences").checked && memberships ? memberships : new Map());
  const count=qualified.length;
  const counts=count===groups.length
    ? number(count)+(count===1 ? " match" : " matches")
    : number(count)+" matching photos in "+number(groups.length)+(groups.length===1 ? " result" : " results");
  let detail;
  if(plan.spelling) detail="Check the spelling of “"+plan.spelling.word+"”.";
  else if(plan.identifier) detail="NASA image ID · "+plan.identifier;
  else if(plan.crewPerson) detail=plan.crewPerson.name+" · "+counts;
  else if(!plan.architecture) detail="0 matches";
  else {
    detail=number(count)+" of "+number(currentSearch.data.photos.length)+" photos at similarity ≥ "+plan.minimumScore.toFixed(2);
    if(plan.architecture==="joint") {
      const {dimensions,visual_token_budget,resize_filter}=currentSearch.data.manifest.joint;
      detail+=" · Omni Small joint vectors · "+number(dimensions)+" dimensions";
      detail+=" · Up to "+number(visual_token_budget)+" visual tokens";
      if(resize_filter) detail+=" · "+resize_filter[0].toUpperCase()+resize_filter.slice(1)+" resize";
    }
    else {
      const rate=Math.round(plan.imageWeight*100);
      detail+=" · "+(100-rate)+"% annotation · "+rate+"% image";
    }
    if(plan.exclusions) detail+=" · Exclusion terms "+plan.exclusions.join(", ");
    if(groups.length!==count) detail+=" · "+number(groups.length)+" groups";
    if(plan.reranker) {
      const model=plan.reranker==="nemotron"?"NVIDIA Nemotron-3.5-Rerank-1B-BF16":"Jina Reranker v3.5";
      detail+=plan.architecture==="joint" ?
        " · Sorted by joint cosine · "+plan.rerankedCount+" scored by "+model :
        " · First "+plan.rerankedCount+" reordered by "+model;
    }
  }
  el("rank-info").textContent=detail;
  if(plan.architecture && !count) el("empty").textContent="Lower the minimum similarity or try another query.";
  el("group-control").hidden=!memberships || !qualified.some(hit=>memberships.has(hit.photo.id));
  displayFusion(currentSearch);
  resultGroups=groups;resultPage=0;renderPage();
}

function updateWeights() {
  const value=el("image-weight").valueAsNumber;
  el("annotation-weight").textContent=(100-value)+"%";
  el("image-percentage").textContent=value+"%";
  el("image-weight").setAttribute("aria-valuetext",value+"% image, "+(100-value)+"% annotation");
  for(const button of weightPresets) {
    button.setAttribute("aria-pressed",String(Number(button.dataset.imageWeight)===value));
  }
  return value/100;
}

function updateArchitectureControls() {
  const joint=el("embedding-architecture").value==="joint";
  el("weight-control").hidden=el("weight-presets").hidden=joint;
}

function refreshRanking(delay=0) {
  const weight=updateWeights(), search=currentSearch;
  const minimumScore=el("minimum-score").valueAsNumber;
  el("minimum-score-value").value=minimumScore.toFixed(2);
  if(!search || busy) return;
  const ticket=++rankingTicket;
  clearTimeout(rankingTimer);
  const ranking=rankSearch(search.prepared,weight,minimumScore), reranker=el("reranker").value;
  const label=ranking.plan.spelling?"Spelling check":ranking.plan.identifier?"Archive lookup":
    ranking.plan.crewPerson?"Crew catalog":"WebGPU · Text Small and Omni Small";
  const idle=label+" · "+search.data.cache+search.sequenceStatus;
  if(!ranking.plan.architecture || !ranking.qualified.length || reranker==="off"){
    Object.assign(search,ranking);displayResults();
    status(idle);
    return;
  }
  el("results-section").hidden=true;
  el("welcome").hidden=true;
  status("Reranking candidate photos…");
  rankingTimer=setTimeout(()=>{
    rerankQueue=rerankQueue.then(async()=>{
      if(ticket!==rankingTicket) return;
      try {
        const revised=await rerankSearch(ranking,reranker,message=>{if(ticket===rankingTicket)status(message);},search.rerankCache);
        if(ticket!==rankingTicket) return;
        Object.assign(search,revised);displayResults();status(idle);
      } catch(error) {
        if(ticket===rankingTicket) status("Reranking could not finish. "+(error.message||String(error)),true);
      }
    });
  },delay);
}

async function submit(query) {
  if(busy||!query.trim())return;
  busy=true;
  ++rankingTicket;clearTimeout(rankingTimer);
  if(el("reranker").value!=="off"){
    el("results-section").hidden=true;
    el("welcome").hidden=true;
  }
  el("submit").disabled=el("embedding-architecture").disabled=true;
  el("search-form").setAttribute("aria-busy","true");
  try {
    const data=await ensureIndex();
    status("Searching the photo archive…");
    const prepared=await prepareSearch(data,query,status,el("embedding-architecture").value), plan=prepared.plan;
    let sequenceStatus="";
    if((prepared.photos || prepared.lookup?.length) && !memberships){
      try {memberships=await loadSequenceMembership(data);}
      catch {sequenceStatus=" · Sequence data unavailable";}
    }
    el("empty").textContent=plan.spelling?"Enter a complete search term.":plan.identifier?
      "No active photo with this ID in the downloaded PDS collection.":"Try a visible object, a crew member, or a lunar feature.";
    currentSearch={data,prepared,sequenceStatus,rerankCache:new Map()};
  } catch(error) {
    currentSearch=null;document.body.classList.remove("has-results");
    el("results-section").hidden=true;el("welcome").hidden=false;
    status(error.message||String(error),true);
  } finally {
    busy=false;el("submit").disabled=el("embedding-architecture").disabled=false;
    el("search-form").removeAttribute("aria-busy");
  }
  if(currentSearch) refreshRanking();
}

el("search-form").addEventListener("submit",event=>{event.preventDefault();submit(el("query").value);});
el("embedding-architecture").addEventListener("change",()=>{
  updateArchitectureControls();
  if(currentSearch || el("status").dataset.error==="true") {
    const query=el("query").value.trim()||currentSearch?.prepared.plan.text;
    if(query){el("query").value=query;submit(query);}
  }
});
function sliderChanged(){
  if(!weightFrame) weightFrame=requestAnimationFrame(()=>{
    weightFrame=undefined;
    refreshRanking(200);
  });
}
el("image-weight").addEventListener("input",sliderChanged);
el("minimum-score").addEventListener("input",sliderChanged);
el("reranker").addEventListener("change",()=>refreshRanking());
for(const button of weightPresets) button.addEventListener("click",()=>{
  el("image-weight").value=button.dataset.imageWeight;
  refreshRanking();
});
updateWeights();
updateArchitectureControls();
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

function sampleCatalog(items, count) {
  const size = Math.min(count, items.length);
  return Array.from({length:size}, (_, i) => items[Math.floor((i + 0.5) * items.length / size)]);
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

function renderArchive(data) {
  const samples = sampleCatalog(data.photos, 3);
  el("archive-samples").replaceChildren(...samples.map(photo => {
    const link = document.createElement("a");
    link.href = "/image/" + photo.id;
    link.target = "_blank";
    link.rel = "noopener";
    const image = document.createElement("img");
    image.src = "/preview/" + photo.id;
    image.alt = photo.description;
    image.decoding = "async";
    const title = document.createElement("strong");
    title.textContent = photo.tags.find(tag => !tag.includes(":")) || photo.camera;
    const id = document.createElement("span");
    id.className = "photo-id";
    id.textContent = photo.id;
    link.append(image, title, id);
    return link;
  }));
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
  const architecture=el("embedding-architecture");
  architecture.querySelector('option[value="joint"]').disabled=!data.manifest.joint;
  if(!data.manifest.joint && architecture.value==="joint") {
    architecture.value="separate";
    updateArchitectureControls();
  }
  renderCrew(data);
  renderExamples();
  renderArchive(data);
  if(!busy && !currentSearch)status(number(data.photos.length)+" photos · "+data.cache);
}).catch(error=>status(error.message,true));
