"""Rebuild the optional image region index on a CUDA workstation using local originals."""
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

from public_assets import DEFAULT_ANNOTATIONS, DEFAULT_INDEX, LOCAL

REVISION = "b806a430a3bf4fe773445ea13ef7aa02e22f5e6d"
BATCH = 4
CHUNK = 64


def write_asset(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("wb") as stream:
            stream.write(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def corner_boxes(w, h):
    cw, ch = round(.6 * w), round(.6 * h)
    return [(x, y, x+cw, y+ch) for y in (0, h-ch) for x in (0, w-cw)]


def prepare_original(photo, need_vectors, need_colors):
    data = (DEFAULT_ANNOTATIONS / photo["relative_path"]).read_bytes()
    if hashlib.md5(data).hexdigest() != photo["md5"]:
        raise ValueError("Unexpected original for " + photo["id"])
    tiles, counts = [], []
    with Image.open(io.BytesIO(data)) as image:
        if need_vectors:
            for box in corner_boxes(*image.size):
                crop = image.crop(box).convert("RGB")
                w, h = crop.size
                factor = math.sqrt(w*h / (256 * 32**2))
                dest = tuple(max(32, math.floor(n/factor/32)*32) for n in (w,h))
                tiles.append(crop.resize(dest, Image.Resampling.BICUBIC))
        if need_colors:
            image.thumbnail((200,200), Image.Resampling.BOX)
            hsv = np.asarray(image.convert("RGB").convert("HSV"))
            for x, y, right, bottom in corner_boxes(*image.size):
                hue, sat, value = hsv[y:bottom, x:right].astype(np.int32).transpose(2,0,1)
                bins = ((hue*24 + 128)//256) % 24
                neutral = (sat < 48) | (value < 32)
                bins[neutral] = 24 + (value[neutral]>=65).astype(int) + (value[neutral]>=185).astype(int)
                count = np.bincount(bins.ravel(), minlength=27)
                counts.append(np.rint(255*count/count.sum()).astype("u1"))
    return tiles, counts


def published_matrix(chunks, prefix, suffix, catalog):
    blob = b"".join(path.read_bytes() for path in chunks)
    sha = hashlib.sha256(blob).hexdigest()
    name = f"{prefix}.{sha[:20]}.{suffix}"
    write_asset(DEFAULT_INDEX / name, blob)
    return dict(file=name, sha256=sha, bytes=len(blob), catalog=catalog)


def main():
    meta = DEFAULT_INDEX / "manifest.json"
    manifest = json.loads(meta.read_bytes())
    catalog = (DEFAULT_INDEX / manifest["photos"]["file"]).read_bytes()
    key = hashlib.sha256(catalog).hexdigest()
    if key != manifest["photos"]["sha256"]:
        raise ValueError("Photo catalog does not match manifest")
    photos = json.loads(catalog)
    vec_cache = LOCAL / "cache" / ("regions-v1-" + key)
    color_cache = LOCAL / "cache" / ("region-colors-v1-" + key)
    for directory in (vec_cache, color_cache):
        directory.mkdir(parents=True, exist_ok=True)
    model = None
    vector_chunks, color_chunks = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for start in range(0, len(photos), CHUNK):
            group = photos[start:start+CHUNK]
            vec = vec_cache / f"{start:05}.f16"
            colors = color_cache / f"{start:05}.u8"
            vector_chunks.append(vec)
            color_chunks.append(colors)
            need_vectors = not vec.is_file() or vec.stat().st_size != len(group)*4*768*2
            need_colors = not colors.is_file() or colors.stat().st_size != len(group)*4*27
            if not (need_vectors or need_colors):
                continue
            if need_vectors and model is None:
                import torch
                from transformers import AutoModel, AutoProcessor
                torch.set_num_threads(2)
                source = LOCAL / "models" / "omni" / REVISION
                proc = AutoProcessor.from_pretrained(source, trust_remote_code=True, local_files_only=True)
                model = AutoModel.from_pretrained(source, trust_remote_code=True, local_files_only=True,
                                                  modality="vision", dtype=torch.bfloat16).eval().to("cuda")
            prepare = partial(prepare_original, need_vectors=need_vectors, need_colors=need_colors)
            stream = pool.map(prepare, group)
            vectors, histograms = [], []
            while batch := list(islice(stream, BATCH)):
                if need_vectors:
                    images = [tile for tiles, _ in batch for tile in tiles]
                    inputs = proc(images=images, text=["Document: <image>"]*len(images), padding=True,
                                  do_resize=False, return_tensors="pt").to("cuda", torch.bfloat16)
                    with torch.inference_mode():
                        block = model.embed(**inputs).float().cpu().numpy()
                    if block.shape != (len(images),768) or not np.isfinite(block).all() or np.max(abs(np.linalg.norm(block,axis=1)-1))>.02:
                        raise ValueError("Invalid crop embeddings")
                    vectors.append(block.astype("<f2"))
                if need_colors:
                    histograms.extend(hist for _, hist in batch)
            if need_vectors:
                write_asset(vec, np.concatenate(vectors).tobytes())
            if need_colors:
                write_asset(colors, np.asarray(histograms, dtype="u1").tobytes())
            print(f"{start+len(group)}/{len(photos)}", flush=True)
    vectors = published_matrix(vector_chunks, "regions", "f16", key)
    colors = published_matrix(color_chunks, "colors", "u8", key)
    current = json.loads(meta.read_bytes())
    if current["photos"]["sha256"] != key:
        raise ValueError("Photo catalog changed during indexing")
    current["regions"] = dict(**vectors, crops=4, dimensions=768, dtype="float16-le", fraction=.6,
                              revision=REVISION, visual_token_budget=256, colors=colors)
    write_asset(meta, (json.dumps(current, ensure_ascii=False, separators=(",",":"))+"\n").encode())


if __name__ == "__main__":
    main()
