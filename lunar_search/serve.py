"""Serve image search, annotation review, and the released assets locally."""
import argparse
import functools
import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen
import webbrowser

from catalog import digest, read_csv_catalog
from public_assets import (
    DEFAULT_ANNOTATIONS, DEFAULT_INDEX, HERE, LOCAL, SPECS,
    DownloadError, cached_download, has_checksum, model_dir, prepare_search_runtime,
)
from rerank_m0 import ImageReranker

WEB = HERE / "web"
RUNTIME = HERE / "node_modules" / "onnxruntime-web" / "dist"
TOKENIZER = HERE / "node_modules" / "@huggingface" / "tokenizers" / "dist" / "tokenizers.mjs"
SEARCH_API_VERSION = 12


class Resources:
    def __init__(self, annotations, index, *, fetch_originals=False):
        self.annotations = annotations.resolve()
        self.index = index.resolve()
        self.photos = {}
        self.remote = {}
        self.image_reranker = ImageReranker()
        if fetch_originals:
            self.cache = Path(os.environ.get("ARTEMIS_ORIGINALS_CACHE") or (LOCAL / "originals"))
        manifest = json.loads((self.index / "manifest.json").read_bytes())
        spec = manifest["photos"]
        catalog = self.index / spec["file"]
        if catalog.parent != self.index or digest(catalog) != spec["sha256"]:
            raise ValueError("Invalid published photo catalog.")
        for row in read_csv_catalog(self.annotations, json.loads(catalog.read_bytes())):
            self.photos[row["id"]] = row["path"]
            if fetch_originals:
                url = urlsplit(row["url"])
                if (url.scheme != "https" or url.netloc != "pds-imaging.jpl.nasa.gov" or url.query or url.fragment
                        or not re.fullmatch(r"/archive/archive/artemis/artemis2/(?:artemis2_crew_camera/browse|artemis2_orion_camera/browse_source)/fd\d{2}/[a-z0-9_]+\.(?:png|jpg)",url.path)
                        or not url.path.rsplit("/",1)[1].startswith(row["id"].lower()+"_")
                        or url.path.rsplit("/",1)[1] != row["path"].name):
                    raise ValueError(f"Unexpected NASA image URL for {row['id']}")
                self.remote[row["id"]] = (row["url"],row["size"],row["md5"],Lock())

    def original(self, photo_id):
        local = self.photos[photo_id]
        if photo_id not in self.remote:
            return local
        url, size, md5, lock = self.remote[photo_id]
        with lock:
            if local.is_file() and has_checksum(local,size,md5,"md5"):
                return local
            return cached_download(self.cache / md5 / local.name, url, size, md5, "md5")

    def thumbnail(self, photo_id):
        from PIL import Image

        original = self.original(photo_id)
        stamp = original.stat()
        directory = LOCAL / "previews"
        directory.mkdir(parents=True, exist_ok=True)
        dest = directory / f"{photo_id}-{stamp.st_size}-{stamp.st_mtime_ns}.jpg"
        if dest.exists():
            return dest
        with Image.open(original) as image:
            image.thumbnail((700, 490), Image.Resampling.LANCZOS)
            with NamedTemporaryFile(dir=directory, suffix=".jpg", delete=False) as f:
                tmp = Path(f.name)
            try:
                image.convert("RGB").save(tmp, format="JPEG", quality=86)
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
        return dest

    def resolve(self, url):
        if url in ("/", "/index.html"):
            return WEB / "index.html", False
        if url == "/visual-lexicon.json":
            return WEB / "visual-lexicon.json.gz", False
        if url in ("/assets/artemis-ii-patch.png", "/assets/nasa-insignia.png", "/assets/earthset-ART002E009288.webp"):
            return WEB / url[1:], False
        if url in ("/app.js", "/query.js", "/index-cache.js", "/query-plan.js", "/retrieval.js", "/rerank35.js", "/rerank-m0-webgpu.js", "/visual-search.js", "/sequences.js", "/style.css"):
            return WEB / url[1:], False
        if url == "/vendor/tokenizers.mjs":
            return TOKENIZER, True
        match = re.fullmatch(r"/reranker-m0-webgpu/(manifest\.json|tokenizer(?:_config)?\.json|(?:vision[01]|words|decoder[0-3])\.(?:bin|onnx))", url)
        if match:
            folder = model_dir("rerankerm0")
            name = match[1]
            return folder / name if name.startswith("tokenizer") else folder / "webgpu" / name, False
        if re.fullmatch(r"/runtime/ort(?:\.webgpu\.min\.mjs|-wasm-simd-threaded(?:\.[a-z0-9]+)?\.(?:mjs|wasm))", url):
            return RUNTIME / url.rsplit("/", 1)[1], True
        model = SPECS["text"]
        spec = SPECS["reranker35"]
        prefix35 = "/reranker35/" + spec["revision"] + "/"
        if url.startswith(prefix35):
            name = url[len(prefix35):]
            if name == "model.onnx":
                return HERE / "reranker35.onnx", False
            if name in {"weights.bin", "tokenizer.json", "tokenizer_config.json"}:
                return model_dir("reranker35") / name, True
        prefix = "/model/" + model["revision"] + "/"
        if url.startswith(prefix):
            suffix = url[len(prefix):]
            if suffix == "onnx/model_fp16.onnx":
                return HERE / "text_small_fp16.onnx", True
            if suffix in {"tokenizer.json", "tokenizer_config.json", "onnx/model_fp16.onnx_data"}:
                return model_dir("text") / suffix, True
        if url == "/index/manifest.json":
            return self.index / "manifest.json", False
        if re.fullmatch(r"/index/((?:pixels|annotations|joint)\.[a-f0-9]{20}\.f32|(?:photos|sequences)\.[a-f0-9]{20}\.json)", url):
            return self.index / url.rsplit("/", 1)[1], True
        match = re.fullmatch(r"/(image|preview)/(ART002E[0-9]{6})", url)
        if match and match[2] in self.photos:
            if match[1] == "image":
                return self.original(match[2]), False
            return self.thumbnail(match[2]), False
        return None, False


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, resources, **kwargs):
        self.resources = resources
        super().__init__(*args, **kwargs)

    def do_HEAD(self):
        self.respond(head=True)

    def do_GET(self):
        self.respond(head=False)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/rerank-m0":
            self.send_error(404)
            return
        port = self.server.server_port
        host = self.headers.get("Host")
        if host not in {f"127.0.0.1:{port}", f"localhost:{port}"} or self.headers.get("Origin", f"http://{host}") != f"http://{host}":
            self.respond_json(403, {"error": "Image reranking is available from the local search page."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 65536:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            query, ids = payload["query"], payload["ids"]
            if (not isinstance(query, str) or not 0 < len(query.strip()) <= 8192
                    or not isinstance(ids, list) or not 0 < len(ids) <= 12
                    or not all(isinstance(photo_id, str) and photo_id in self.resources.photos for photo_id in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.respond_json(400, {"error": "Send a query and up to 12 distinct archive photo IDs."})
            return
        try:
            paths = [self.resources.original(photo_id) for photo_id in ids]
            scores = self.resources.image_reranker.score(query.strip(), paths)
        except (OSError, RuntimeError, ValueError, ImportError) as error:
            self.respond_json(503, {"error": f"Jina m0 could not rerank these photos. {error}"})
        else:
            self.respond_json(200, {"scores": scores})

    def respond_json(self, code, payload):
        data = json.dumps(payload).encode()
        try:
            self.headers_for(code, "application/json", len(data), False)
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def respond(self, head):
        url = unquote(urlsplit(self.path).path)
        if url == "/api/reranker35":
            spec = SPECS["reranker35"]
            data = json.dumps({"revision":spec["revision"],**spec["converted"]}).encode()
            self.headers_for(200,"application/json",len(data),False)
            if not head:
                self.wfile.write(data)
            return
        if url == "/api/query-model":
            model = SPECS["text"]
            content = json.dumps({"repo": model["repo"], "revision": model["revision"], "search_api": SEARCH_API_VERSION, "dimensions": 1024,
                                  "weight_bytes": model["converted"]["weights_bytes"]}).encode()
            self.headers_for(200, "application/json", len(content), False)
            if not head:
                self.wfile.write(content)
            return
        if url == "/favicon.ico":
            self.headers_for(204, "image/x-icon", 0, False)
            return
        try:
            path, immutable = self.resources.resolve(url)
            if not path or not path.is_file():
                self.send_error(404, "File not available")
                return
            if url == "/visual-lexicon.json":
                mime = "application/json"
            elif path.suffix in (".js", ".mjs"):
                mime = "text/javascript"
            elif path.suffix == ".wasm":
                mime = "application/wasm"
            else:
                mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.headers_for(200, mime, path.stat().st_size, immutable, "gzip" if url == "/visual-lexicon.json" else None)
            if not head:
                with path.open("rb") as stream:
                    shutil.copyfileobj(stream, self.wfile, length=1024*1024)
        except DownloadError as error:
            self.send_error(503,"NASA original unavailable",str(error))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def headers_for(self, code, mime, size, immutable, encoding=None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        if encoding:
            self.send_header("Content-Encoding", encoding)
        self.send_header("Cache-Control", "public, max-age=31536000, immutable" if immutable else "no-cache")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

    def log_message(self, fmt, *args):
        if getattr(self, "command", "") not in ("HEAD", "GET") or (len(args) > 1 and str(args[1]).startswith(("4","5"))):
            super().log_message(fmt, *args)


class AnnotationHandler(SimpleHTTPRequestHandler):
    """Serve the viewer, its source CSV and the files in the local annotation collection."""

    def list_directory(self, path):
        self.send_error(404)
        return None

    def end_headers(self):
        self.send_header("X-Artemis-Viewer", "annotations")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def serve_annotations(annotations, port, open_browser):
    annotations = annotations.resolve()
    for filename in ("image_review.html", "image_review.js", "artemis2_image_annotations.csv"):
        if not (annotations / filename).is_file():
            raise FileNotFoundError(annotations / filename)

    page = "/image_review.html"
    if open_browser and port:
        url = f"http://127.0.0.1:{port}{page}"
        try:
            with urlopen(url, timeout=1) as response:
                if response.headers.get("X-Artemis-Viewer") == "annotations":
                    webbrowser.open(url)
                    return
        except OSError:
            pass

    handler = functools.partial(AnnotationHandler, directory=str(annotations))
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}{page}"
        print(f"Annotation viewer: {url}\nPress Ctrl+C to stop.", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--port", type=int)
    parser.add_argument("--review", action="store_true", help="Browse the annotation CSV and original photos.")
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--prepare", action="store_true", help="Install search dependencies and verify the browser models.")
    parser.add_argument("--fetch-originals", action="store_true", help="Fetch missing originals from NASA PDS on demand.")
    args = parser.parse_args()
    if args.port is None:
        args.port = 8767 if args.review else 8765
    if args.review:
        serve_annotations(args.annotations, args.port, args.open)
        return
    if args.open and args.port:
        url = f"http://127.0.0.1:{args.port}/"
        try:
            with urlopen(url + "api/query-model", timeout=1) as response:
                running = json.load(response)
            if running.get("repo") == SPECS["text"]["repo"] and running.get("revision") == SPECS["text"]["revision"]:
                if running.get("search_api") == SEARCH_API_VERSION:
                    webbrowser.open(url)
                    return
                # An older instance may serve the same weights but lack the
                # current browser assets. Open the updated app on a free port.
                args.port = 0
        except (OSError, ValueError):
            pass
    if args.prepare:
        python = prepare_search_runtime()
        if python != sys.executable:
            args_for_child = [arg for arg in sys.argv[1:] if arg != "--prepare"]
            return subprocess.call([python, "-B", str(HERE / "serve.py"), *args_for_child])
    resources = Resources(args.annotations, args.index, fetch_originals=args.fetch_originals)
    with ThreadingHTTPServer(("127.0.0.1", args.port), functools.partial(Handler, resources=resources)) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Could not start the app: {error}")
