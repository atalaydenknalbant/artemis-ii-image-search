let worker, nextRequest=0;
const pending=new Map();

function stopWorker(error) {
  worker.terminate();
  worker=undefined;
  for(const {reject} of pending.values()) reject(error);
  pending.clear();
}

function openWorker() {
  const active=new Worker(new URL("./photo-reranker-worker.js",import.meta.url),{type:"module"});
  worker=active;
  active.addEventListener("error",event=>{
    event.preventDefault();
    if(worker===active) stopWorker(new Error(event.message || "The Nemotron WebGPU worker stopped."));
  });
  active.addEventListener("message",({data})=>{
    if(worker!==active) return;
    const request=pending.get(data.id);
    if(!request) return;
    if(data.status) {
      request.onStatus(data.status);
    } else if(data.error) {
      // A WebAssembly trap can leave the runtime unusable. Retry in a fresh
      // worker on the next search instead of reusing the damaged sessions.
      const reason=/memory access out of bounds/i.test(data.error) ?
        "Nemotron hit a browser runtime memory error. Search again to restart it." : data.error;
      stopWorker(new Error(reason));
    } else {
      pending.delete(data.id);
      request.resolve(data.scores);
    }
  });
}

export function scorePhotos(query,candidates,onStatus) {
  if(!worker) openWorker();
  return new Promise((resolve,reject)=>{
    const id=++nextRequest;
    pending.set(id,{onStatus,resolve,reject});
    worker.postMessage({id,query,candidates});
  });
}
