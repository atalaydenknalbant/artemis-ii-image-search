import { sequenceMembership } from "./sequences.js";

const databaseName="artemis-lunar-search";
const objectStore="indexes";
const exposures=new WeakMap();
const subjectCatalogs=new WeakMap();

function openStore() {
  return new Promise((resolve,reject)=>{
    const request=indexedDB.open(databaseName,3);
    request.onupgradeneeded=()=>{
      if(!request.result.objectStoreNames.contains(objectStore)) {
        request.result.createObjectStore(objectStore);
        return;
      }
      const store=request.transaction.objectStore(objectStore);
      for(const retired of ["current","regions","regionColors","siglip","clip","vectors"]) store.delete(retired);
    };
    request.onsuccess=()=>{
      const db=request.result;
      db.onversionchange=()=>db.close();
      resolve(db);
    };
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

// Each matrix has a content hash independent of the catalog and of the other matrix.
async function loadIndexAsset(asset, cacheKey) {
  let db;
  try {
    try {
      db=await openStore();
      const entry=await transaction(db,"readonly",store=>store.get(cacheKey));
      if(entry?.sha256===asset.sha256 && await checkHash(entry.buffer,asset)) return entry.buffer;
    } catch { /* In-memory search also works with browser storage disabled. */ }
    const buffer=await checkedBuffer("/index/"+asset.file);
    if(!await checkHash(buffer,asset)) throw new Error("Index asset checksum failed. Reload the search.");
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

export function loadVisibleSubjects(index) {
  if(!subjectCatalogs.has(index)) {
    subjectCatalogs.set(index,fetch("/index/visible-subjects.json").then(async response=>{
      if(!response.ok) throw new Error("Could not load the reviewed subject catalog.");
      const data=await response.json();
      if(data.catalog!==index.manifest.photos.sha256 || !Array.isArray(data.rows) || data.rows.length!==index.photos.length)
        throw new Error("The reviewed subjects belong to a different catalog.");
      return data.rows;
    }).catch(error=>{subjectCatalogs.delete(index);throw error;}));
  }
  return subjectCatalogs.get(index);
}

const matrices = new WeakMap();

export function loadMatrix(index, kind) {
  const asset = index.manifest[kind];
  if (!asset) throw new Error("The requested photo index is unavailable.");
  const image=kind!=="annotations";
  const revision=image?index.manifest.offline_encoder.revision:index.manifest.query_revision;
  const format=kind==="joint"?"omni-small-joint-v1":image?"omni-small-whole-image-v1":"annotation-only-v1";
  if (asset.catalog!==index.manifest.photos.sha256 || asset.revision!==revision || asset.format!==format ||
      asset.dimensions!==index.manifest.dimensions || asset.dtype!=="float32-le" ||
      asset.bytes!==index.photos.length*asset.dimensions*4) {
    throw new Error("The "+kind+" matrix belongs to a different catalog or embedding space.");
  }
  if (!matrices.has(index)) matrices.set(index,new Map());
  const cache=matrices.get(index);
  if (!cache.has(kind)) {
    cache.set(kind,loadIndexAsset(asset,kind).then(buffer=>new Float32Array(buffer)).catch(error=>{
      cache.delete(kind);throw error;
    }));
  }
  return cache.get(kind);
}

export async function loadIndex(onStatus=()=>{}) {
  const response=await fetch("/index/manifest.json",{cache:"no-store"});
  if (!response.ok) throw new Error("The search index is missing.");
  const manifest=await response.json();
  if(manifest.schema!==1 || manifest.dimensions!==1024 || !manifest.unit_normalized) throw new Error("Unsupported index format.");
  onStatus("Loading the photo catalog…");
  const buffer=await loadIndexAsset(manifest.photos,"photoCatalog");
  const photos=JSON.parse(new TextDecoder().decode(buffer));
  if(photos.length!==manifest.count || new Set(photos.map(p=>p.id)).size!==photos.length) throw new Error("Invalid catalog rows.");
  return {photos,manifest,cache:"Local index"};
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
