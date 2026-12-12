"""Build full-image or joint image-and-annotation vectors with Omni Small."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import io
from itertools import islice
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from catalog import read_csv_catalog
from public_assets import DEFAULT_ANNOTATIONS, DEFAULT_INDEX, LOCAL

VISION_REVISION = "4455cbe8537dd9a474ca5b8a536e423ce476b580"
DIMENSIONS = 1024
TOKEN_BUDGET = 512
JOINT_TOKEN_BUDGET = 1280
RESAMPLERS = {"bicubic": Image.Resampling.BICUBIC, "lanczos": Image.Resampling.LANCZOS}
BATCH = 4
CHUNK = 64
PROMPT = "Document: <|vision_start|><|image_pad|><|vision_end|>"


def write_atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def prepare_image(photo, token_budget=TOKEN_BUDGET, resampler=Image.Resampling.BICUBIC):
    data = (DEFAULT_ANNOTATIONS / photo["relative_path"]).read_bytes()
    if hashlib.md5(data).hexdigest() != photo["md5"]:
        raise ValueError("Unexpected original for " + photo["id"])
    with Image.open(io.BytesIO(data)) as original:
        w, h = original.size
        factor = math.sqrt(w*h / (token_budget*32**2))
        cols = min(token_budget, max(1, math.floor(w/factor/32)))
        rows = min(token_budget//cols, max(1, math.floor(h/factor/32)))
        size = (cols*32, rows*32)
        return original.convert("RGB").resize(size, resampler)


def main(joint=True,batch_size=BATCH,visual_tokens=None,resample=None):
    token_budget = visual_tokens if visual_tokens is not None else (JOINT_TOKEN_BUDGET if joint else TOKEN_BUDGET)
    if token_budget < 1:
        raise ValueError("The visual token budget must be positive")
    filter_name = resample if resample is not None else ("lanczos" if joint else "bicubic")
    if filter_name not in RESAMPLERS:
        raise ValueError(f"Unknown resize filter: {filter_name}")
    meta = DEFAULT_INDEX / "manifest.json"
    manifest = json.loads(meta.read_bytes())
    catalog = (DEFAULT_INDEX / manifest["photos"]["file"]).read_bytes()
    key = hashlib.sha256(catalog).hexdigest()
    if key != manifest["photos"]["sha256"]:
        raise ValueError("Photo catalog checksum mismatch")
    photos = json.loads(catalog)
    if joint:
        # Refuse to encode stale text when the CSV has changed since the
        # ordered catalog was written. Also verify the recorded image hashes.
        read_csv_catalog(DEFAULT_ANNOTATIONS, photos)
    branch = "joint" if joint else "pixels"
    cache_name = "joint-small-v1" if joint else "whole-small-v1"
    # Existing caches were built with bicubic resizing.
    if filter_name != "bicubic":
        cache_name += f"-{filter_name}"
    cache = LOCAL / "cache" / f"{cache_name}-{token_budget}-{VISION_REVISION}-{key}"
    cache.mkdir(parents=True, exist_ok=True)
    chunks = []
    model = None
    prepare = partial(prepare_image, token_budget=token_budget, resampler=RESAMPLERS[filter_name])
    with ThreadPoolExecutor(max_workers=6 if joint else 3) as pool:
        for start in range(0,len(photos),CHUNK):
            group = photos[start:start+CHUNK]
            path = cache / f"{start:05}.f32"
            chunks.append(path)
            if path.is_file() and path.stat().st_size == len(group)*DIMENSIONS*4:
                continue
            if model is None:
                import torch
                from transformers import AutoModel, AutoProcessor
                torch.set_num_threads(2)
                source = LOCAL / "models" / "omni-small" / VISION_REVISION
                proc = AutoProcessor.from_pretrained(source, trust_remote_code=True, local_files_only=True)
                proc.tokenizer.padding_side = "right"
                model = AutoModel.from_pretrained(source, trust_remote_code=True, local_files_only=True,
                    modality="vision", dtype=torch.bfloat16).eval().to("cuda")
            vectors = []
            stream = pool.map(prepare,group)
            for offset in range(0,len(group),batch_size):
                batch = group[offset:offset+batch_size]
                images = list(islice(stream,len(batch)))
                prompts = [PROMPT+"\n"+photo["annotation"] if joint else PROMPT for photo in batch]
                inputs = proc(images=images, text=prompts, padding=True, do_resize=False, return_tensors="pt")
                counts = (inputs["input_ids"] == model.config.image_token_id).sum(dim=1)
                if counts.min().item() < 1 or counts.max().item() > token_budget:
                    raise ValueError("Unexpected visual token count from the image processor")
                inputs = inputs.to("cuda",torch.bfloat16)
                with torch.inference_mode():
                    vectors.append(model.embed(**inputs).float().cpu().numpy())
            block = np.concatenate(vectors).astype("<f4")
            if block.shape != (len(group),DIMENSIONS) or not np.isfinite(block).all() or np.max(abs(np.linalg.norm(block,axis=1)-1))>.02:
                raise ValueError("Invalid image embeddings")
            block /= np.linalg.norm(block,axis=1,keepdims=True)
            write_atomic(path,block.tobytes())
            print(f"{start+len(group)}/{len(photos)}",flush=True)
    blob = b"".join(path.read_bytes() for path in chunks)
    digest = hashlib.sha256(blob).hexdigest()
    name = f"{branch}.{digest[:20]}.f32"
    write_atomic(DEFAULT_INDEX/name,blob)
    current = json.loads(meta.read_bytes())
    if current["photos"]["sha256"] != key:
        raise ValueError("Photo catalog changed while encoding")
    current[branch] = dict(file=name,sha256=digest,bytes=len(blob),catalog=key,
                           revision=VISION_REVISION,dimensions=DIMENSIONS,dtype="float32-le",
                           format="omni-small-joint-v1" if joint else "omni-small-whole-image-v1",
                           visual_token_budget=token_budget,resize_filter=filter_name)
    current["offline_encoder"]["max_visual_tokens"] = max(
        current[k]["visual_token_budget"] for k in ("pixels","joint") if k in current
    )
    write_atomic(meta,(json.dumps(current,ensure_ascii=False,separators=(",",":"))+"\n").encode())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--joint", dest="joint", action="store_true", help="Encode the photo and its reviewed annotation together (default).")
    mode.add_argument("--image-only", dest="joint", action="store_false", help="Rebuild the separate photo matrix.")
    parser.set_defaults(joint=True)
    parser.add_argument("--batch", type=int, default=BATCH, help="Number of photos per inference batch.")
    parser.add_argument("--visual-tokens", type=int, help=(
        f"Maximum visual tokens per full frame. Defaults to {JOINT_TOKEN_BUDGET} for joint and {TOKEN_BUDGET} for image only."))
    parser.add_argument("--resample", choices=RESAMPLERS, help="Resize filter. Defaults to Lanczos for joint and bicubic for image only.")
    args=parser.parse_args()
    if args.batch<1:
        parser.error("--batch must be positive")
    if args.visual_tokens is not None and args.visual_tokens<1:
        parser.error("--visual-tokens must be positive")
    main(args.joint,args.batch,args.visual_tokens,args.resample)
