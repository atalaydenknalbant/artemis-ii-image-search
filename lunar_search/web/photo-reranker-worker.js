import {scorePhotos} from "./rerank-nemotron.js";

let queue=Promise.resolve();
self.addEventListener("message",({data:{id,query,candidates}})=>{
  queue=queue.then(async()=>{
    try {
      const scores=await scorePhotos(query,candidates,status=>self.postMessage({id,status}));
      self.postMessage({id,scores});
    } catch(error) {
      self.postMessage({id,error:error.message || String(error)});
    }
  });
});
