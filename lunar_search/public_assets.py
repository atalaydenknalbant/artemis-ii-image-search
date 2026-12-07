"""Locate the released models and fetch public assets using verified checksums."""
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
DEFAULT_ANNOTATIONS = HERE.parent / "Proposal" / "Annotations"
DEFAULT_INDEX = HERE / "index"
LOCAL = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".cache")) / "ArtemisLunarSearch"
SPECS = json.loads((HERE / "models.lock.json").read_bytes())


def model_dir(role):
    base = Path(os.environ.get("ARTEMIS_MODELS") or (LOCAL / "models"))
    spec = SPECS[role]
    return base / spec.get("directory",role) / spec["revision"]


def image_python():
    """Use the active interpreter or install the pinned Pillow into the project environment."""
    requirements = HERE / "requirements.txt"
    packages = dict(line.split("==") for line in requirements.read_text(encoding="utf-8").splitlines() if line.strip())
    try:
        if all(importlib.metadata.version(name)==version for name,version in packages.items()):
            return sys.executable
    except importlib.metadata.PackageNotFoundError:
        pass
    environment = HERE.parent / ".venv"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True)
    probe = "import importlib.metadata as m,json,sys; sys.exit(any(m.version(k)!=v for k,v in json.loads(sys.argv[1]).items()))"
    current = subprocess.run([str(python), "-c", probe, json.dumps(packages)], capture_output=True)
    if current.returncode:
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(requirements)], check=True)
    return str(python)


def prepare_search_runtime():
    """Install browser runtime packages and verify the published weights needed for search."""
    node = shutil.which("node")
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not node or not npm:
        raise RuntimeError("Install Node.js 22.12 or later with npm.")
    version = subprocess.check_output([node, "--version"], text=True).strip().lstrip("v")
    if tuple(map(int, version.split(".")[:2])) < (22, 12):
        raise RuntimeError("The search requires Node.js 22.12 or later.")

    python = image_python()
    lock = json.loads((HERE / "package-lock.json").read_bytes())["packages"]
    runtime_files = {"onnxruntime-web": "dist/ort.webgpu.min.mjs", "@huggingface/tokenizers": "dist/tokenizers.mjs"}
    for name, entry in runtime_files.items():
        directory = HERE / "node_modules" / name
        package = directory / "package.json"
        if (not package.is_file() or not (directory / entry).is_file()
                or json.loads(package.read_bytes()).get("version") != lock["node_modules/" + name]["version"]):
            subprocess.run([npm, "ci", "--omit=dev", "--ignore-scripts", "--no-audit", "--no-fund"], cwd=HERE, check=True)
            break
    for role, spec in SPECS.items():
        if role == "rerankerm0":
            continue
        for name, asset in spec["files"].items():
            path = model_dir(role) / name
            if not path.is_file():
                print(f"Downloading {spec['repo']}/{name} ({asset['size'] / 1_000_000:.1f} MB)", flush=True)
            url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{quote(name)}"
            algorithm = "sha256" if len(asset["hash"]) == 64 else "git-blob"
            cached_download(path, url, asset["size"], asset["hash"], algorithm)
    text = SPECS["text"]["converted"]
    text_dir = model_dir("text")
    text_graph = HERE / "text_small_fp16.onnx"
    if not text_graph.is_file() or hashlib.sha256(text_graph.read_bytes()).hexdigest()!=text["graph_sha256"]:
        raise RuntimeError("The Text Small ONNX graph does not match the release.")
    text_weights = text_dir / "onnx" / "model_fp16.onnx_data"
    if not has_checksum(text_weights,text["weights_bytes"],text["weights_sha256"],"sha256"):
        subprocess.run([str(python),"-B",str(HERE/"export_text_small.py"),str(text_dir)],check=True)
        if not has_checksum(text_weights,text["weights_bytes"],text["weights_sha256"],"sha256"):
            raise RuntimeError("Converted Text Small weights failed verification.")

    spec = SPECS["reranker35"]["converted"]
    directory = model_dir("reranker35")
    graph = HERE / "reranker35.onnx"
    if not graph.is_file() or hashlib.sha256(graph.read_bytes()).hexdigest()!=spec["graph_sha256"]:
        raise RuntimeError("The v3.5 ONNX graph does not match the release.")
    # Keep a standalone ONNX bundle with its external data in the same directory.
    standalone = directory / "model.onnx"
    if not has_checksum(standalone,graph.stat().st_size,spec["graph_sha256"],"sha256"):
        with NamedTemporaryFile(dir=directory,delete=False) as tmp:
            tmp.write(graph.read_bytes())
        try:
            os.replace(tmp.name, standalone)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    if not has_checksum(directory/"weights.bin",spec["weights_bytes"],spec["weights_sha256"],"sha256"):
        subprocess.run([str(python),"-B",str(HERE/"export_reranker.py"),"--source",str(directory)],check=True)
        if not has_checksum(directory/"weights.bin",spec["weights_bytes"],spec["weights_sha256"],"sha256"):
            raise RuntimeError("Converted v3.5 weights failed verification.")
    return python


class DownloadError(OSError):
    """A public file could not be fetched or verified."""


def has_checksum(path, size, expected, algorithm):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.new("sha1" if algorithm == "git-blob" else algorithm)
    if algorithm == "git-blob":
        digest.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def cached_download(path, url, size, expected, algorithm):
    path = Path(path)
    if has_checksum(path, size, expected, algorithm):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        temporary = None
        try:
            request = Request(url, headers={"User-Agent":"Artemis-II-classroom-image-search"})
            with urlopen(request, timeout=60) as src, NamedTemporaryFile(dir=path.parent, delete=False) as dest:
                temporary = Path(dest.name)
                written = 0
                while chunk := src.read(1024*1024):
                    written += len(chunk)
                    if written > size:
                        raise DownloadError(f"Unexpected size for {path.name}")
                    dest.write(chunk)
            if not has_checksum(temporary, size, expected, algorithm):
                raise DownloadError(f"Checksum mismatch for {path.name}")
            os.replace(temporary,path)
            return path
        except (URLError, TimeoutError, ConnectionError, DownloadError) as exc:
            permanent = isinstance(exc,HTTPError) and 400 <= exc.code < 500 and exc.code not in (408,429)
            if attempt == 2 or permanent:
                raise DownloadError(f"Could not download {url}: {exc}") from exc
            time.sleep(1 + attempt)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
