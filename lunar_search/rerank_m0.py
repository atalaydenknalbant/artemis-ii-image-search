"""Local image reranking with Jina's pinned m0 model."""
import math
from threading import Lock
from urllib.parse import quote

from public_assets import SPECS, cached_download, model_dir


def fetch_checkpoint():
    spec = SPECS["rerankerm0"]
    folder = model_dir("rerankerm0")
    for filename, asset in spec["files"].items():
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{quote(filename)}"
        algorithm = "sha256" if len(asset["hash"]) == 64 else "git-blob"
        cached_download(folder / filename, url, asset["size"], asset["hash"], algorithm)
    return folder


class ImageReranker:
    def __init__(self):
        self.model = None
        self.lock = Lock()

    def load(self):
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as error:
            raise RuntimeError("Jina m0 needs PyTorch with CUDA and Transformers in the server environment.") from error
        if not torch.cuda.is_available():
            raise RuntimeError("Jina m0 requires a CUDA device on the computer running the search server.")

        folder = fetch_checkpoint()
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        # Transformers 5 moved the original Qwen2 VL checkpoint's text weights under language_model.
        model, loading = AutoModel.from_pretrained(
            folder, trust_remote_code=True, local_files_only=True, dtype=dtype, attn_implementation="sdpa",
            key_mapping={r"^model\.(layers|embed_tokens|norm)\.": r"model.language_model.\1."},
            output_loading_info=True,
        )
        unexpected = set(loading["unexpected_keys"]) - {"lm_head.weight"}
        if loading["missing_keys"] or loading["mismatched_keys"] or unexpected:
            raise RuntimeError("Jina m0 checkpoint weights do not match the Transformers model.")
        processor = AutoProcessor.from_pretrained(
            folder, local_files_only=True, trust_remote_code=True, max_pixels=602112, min_pixels=3136
        )
        processor.tokenizer.padding_side = "left"
        model._processor = processor
        self.model = model.cuda().eval()

    def score(self, query, paths):
        from PIL import Image

        with self.lock:
            if self.model is None:
                self.load()
            images = []
            try:
                for path in paths:
                    with Image.open(path) as original:
                        image = original.convert("RGB")
                    image.thumbnail((1536, 1536), Image.Resampling.BICUBIC)
                    images.append(image)
                result = self.model.compute_score(
                    [[query, image] for image in images], doc_type="image", batch_size=3
                )
                scores = [float(result)] if isinstance(result, (int, float)) else [float(score) for score in result]
                if len(scores) != len(paths) or any(not math.isfinite(score) for score in scores):
                    raise RuntimeError("Jina m0 returned invalid scores.")
                return scores
            finally:
                for image in images:
                    image.close()
