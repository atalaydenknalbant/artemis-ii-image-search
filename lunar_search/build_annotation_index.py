"""Index each full reviewed annotation with the pinned Text Small document encoder."""
import hashlib
import json

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from build_image_index import DIMENSIONS, write_atomic
from public_assets import DEFAULT_INDEX, LOCAL

TEXT_REVISION = "6856e76bb72982e58de0620458a4e8b3614da340"


def main():
    meta = DEFAULT_INDEX / "manifest.json"
    manifest = json.loads(meta.read_bytes())
    data = (DEFAULT_INDEX / manifest["photos"]["file"]).read_bytes()
    checksum = hashlib.sha256(data).hexdigest()
    if checksum != manifest["photos"]["sha256"]:
        raise ValueError("Catalog checksum mismatch")
    photos = json.loads(data)
    source = LOCAL / "models" / "text-small" / TEXT_REVISION
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    tokenizer.padding_side = "right"
    model = AutoModel.from_pretrained(source, local_files_only=True, trust_remote_code=True,
                                     dtype=torch.bfloat16).to("cuda").eval()
    matrix = np.empty((len(photos),DIMENSIONS),dtype="<f4")
    order = sorted(range(len(photos)), key=lambda i: len(photos[i]["annotation"]))
    with torch.inference_mode():
        for start in range(0,len(order),24):
            rows = order[start:start+24]
            prompts = ["Document: "+photos[i]["annotation"] for i in rows]
            inputs = tokenizer(prompts,return_tensors="pt",padding=True).to("cuda")
            if inputs.input_ids.shape[1]>32768:
                raise ValueError("Annotation exceeds encoder context")
            states = model(**inputs).last_hidden_state
            last = inputs.attention_mask.sum(1)-1
            vectors = states[torch.arange(len(rows),device="cuda"),last].float()
            matrix[rows] = torch.nn.functional.normalize(vectors,dim=1).cpu().numpy()
    if not np.isfinite(matrix).all() or np.max(abs(np.linalg.norm(matrix,axis=1)-1))>.001:
        raise ValueError("Invalid annotation matrix")
    blob = matrix.tobytes()
    sha = hashlib.sha256(blob).hexdigest()
    name = f"annotations.{sha[:20]}.f32"
    write_atomic(DEFAULT_INDEX/name,blob)
    current=json.loads(meta.read_bytes())
    if current["photos"]["sha256"]!=checksum: raise ValueError("Catalog changed")
    current["annotations"]=dict(file=name,sha256=sha,bytes=len(blob),catalog=checksum,
        revision=TEXT_REVISION,dimensions=DIMENSIONS,dtype="float32-le",format="annotation-only-v1")
    write_atomic(meta,(json.dumps(current,ensure_ascii=False,separators=(",",":"))+"\n").encode())
    print("Annotation vectors:",len(matrix),name)


if __name__=="__main__":
    main()
