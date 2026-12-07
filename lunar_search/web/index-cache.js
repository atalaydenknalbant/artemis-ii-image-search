import { hasTags } from "./query-plan.js";
import { sequenceMembership } from "./sequences.js";

const databaseName="artemis-lunar-search";
const objectStore="indexes";
const key="current";
const exposures=new WeakMap();

function openStore() {
  return new Promise((resolve,reject)=>{
    const request=indexedDB.open(databaseName,1);
    request.onupgradeneeded=()=>request.result.createObjectStore(objectStore);
    request.onsuccess=()=>resolve(request.result);
    request.onerror=()=>reject(request.error);
    request.onblocked=()=>reject(new Error("The index database is blocked by another tab."));
  });
}

function transaction(db,mode,action) {
  return new Promise((resolve,reject)=>{
    const tx=db.transaction(objectStore,mode);
    const request=action(tx.objectStore(objectStore));
    tx.oncomplete=()=>resolve(request.result);
    tx.onabort=()=>reject(tx.error || new Error("The index cache transaction was interrupted."));
    tx.onerror=()=>reject(tx.error || request.error);
  });
}

async function checkedBuffer(path) {
  const response=await fetch(path);
  if(!response.ok) throw new Error("Could not load the local index ("+response.status+").");
  return response.arrayBuffer();
}

async function checkHash(buffer,asset) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength!==asset.bytes) return false;
  const bytes=new Uint8Array(await crypto.subtle.digest("SHA-256",buffer));
  const hash=Array.from(bytes,x=>x.toString(16).padStart(2,"0")).join("");
  return hash===asset.sha256;
}

// The region matrix is loaded only by descriptive searches. Its version can
// change independently of the catalog and joint matrix already in IndexedDB.
export async function loadRegionAsset(asset, cacheKey) {
  let db;
  try {
    try {
      db=await openStore();
      const entry=await transaction(db,"readonly",store=>store.get(cacheKey));
      if(entry?.sha256===asset.sha256 && await checkHash(entry.buffer,asset)) return entry.buffer;
    } catch { /* In-memory search also works with browser storage disabled. */ }
    const buffer=await checkedBuffer("/index/"+asset.file);
    if(!await checkHash(buffer,asset)) throw new Error("Region index checksum failed. Reload the search.");
    if(db) {
      try {
        await transaction(db,"readwrite",store=>store.put({sha256:asset.sha256,buffer},cacheKey));
      } catch { /* Storage quota does not affect this search. */ }
    }
    return buffer;
  } finally { if(db) db.close(); }
}

async function readExposures(index) {
  const asset = index.manifest.sequences;
  if (!asset) return {members:new Map(), clarity:null};
  const buffer = await checkedBuffer("/index/" + asset.file);
  if (!await checkHash(buffer,asset)) throw new Error("Exposure sequence checksum failed.");
  const data=JSON.parse(new TextDecoder().decode(buffer));
  const members=sequenceMembership(index,data);
  if (!data.clarity.every(n=>Number.isInteger(n) && n>=0 && n<=20000)) throw new Error("Invalid exposure clarity scores.");
  return {members,clarity:data.clarity};
}

export function loadExposures(index) {
  if (!exposures.has(index)) exposures.set(index,readExposures(index).catch(error=>{
    exposures.delete(index);
    throw error;
  }));
  return exposures.get(index);
}

export async function loadSequenceMembership(index) {
  return (await loadExposures(index)).members;
}

async function unpack(bundle,manifest) {
  const valid=await Promise.all([checkHash(bundle.vectors,manifest.vectors),checkHash(bundle.photos,manifest.photos)]);
  if(valid.includes(false)) throw new Error("The local index checksum does not match its manifest.");
  const photos=JSON.parse(new TextDecoder().decode(bundle.photos)), vectors=new Float32Array(bundle.vectors);
  if(photos.length!==manifest.count || vectors.length!==photos.length*manifest.dimensions ||
     new Set(photos.map(p=>p.id)).size!==photos.length) throw new Error("The image and vector rows do not align.");
  return {photos,vectors,manifest};
}

export async function loadIndex(onStatus=()=>{}) {
  const response=await fetch("/index/manifest.json",{cache:"no-store"});
  if(!response.ok) throw new Error("The search index is missing. Restore the lunar_search/index directory from this repository and reload.");
  const manifest=await response.json();
  if(manifest.schema!==1 || manifest.dimensions!==768 || !manifest.unit_normalized) throw new Error("Unsupported index format.");
  let db;
  try {
    try {
      db=await openStore();
      const cached=await transaction(db,"readonly",store=>store.get(key));
      if(cached?.version===manifest.version) {
        try {return {...await unpack(cached,manifest), cache:"IndexedDB"};}
        catch { /* Refresh a corrupted cache from the verified, versioned files. */ }
      }
    } catch { /* In private browsing, the full in-memory index is still usable. */ }
    onStatus("Loading the photo index…");
    const [vectors,photos]=await Promise.all([manifest.vectors,manifest.photos].map(v=>checkedBuffer("/index/"+v.file)));
    const bundle={version:manifest.version,vectors,photos};
    const index=await unpack(bundle,manifest);
    if(db) {
      try {
        await transaction(db,"readwrite",store=>store.put(bundle,key));
        return {...index,cache:"Saved to IndexedDB"};
      } catch { /* Report the real persistence state when browser quota is unavailable. */ }
    }
    return {...index,cache:"Memory only"};
  } finally {if(db)db.close();}
}

export function cosines(index,query) {
  const {vectors,photos,manifest}=index;
  if(query.length!==manifest.dimensions) throw new Error("Query and document dimensions differ.");
  const scores=new Float64Array(photos.length);
  for(let row=0;row<photos.length;row++) {
    let score=0,base=row*query.length;
    for(let i=0;i<query.length;i++) score+=vectors[base+i]*query[i];
    scores[row]=score;
  }
  return scores;
}

export function rank(index,query,limit=index.photos.length,tags=[]) {
  const {photos}=index, values=cosines(index,query), scores=[];
  for(let row=0;row<photos.length;row++) {
    if(!tags.length || hasTags(photos[row],tags)) scores.push({row,photo:photos[row],score:values[row]});
  }
  scores.sort((a,b)=>b.score-a.score || a.row-b.row);
  return scores.slice(0,limit);
}
