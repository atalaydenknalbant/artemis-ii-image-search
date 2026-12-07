# Artemis II image search

Find NASA Artemis II photographs by describing a lunar feature, an object, or a scene. The browser searches 11,235 active exposures and shows each matching photograph with its description and available NASA evidence. You can also look up an exact NASA image ID or the name of a crew member pictured in a photo.

![Browser search for a bracelet at Orion’s window, with the same photograph retrieved using separate and joint embeddings](media/search-demo.gif)

## Architecture

![Separate image and annotation embeddings and a joint embedding for the same NASA photo, with query encoding, similarity filtering, and optional reranking](Architecture/01%20system%20architecture.png)

For the Ohm crater query shown in the figure, photo `ART002E009585` ranked 41st with equal image and annotation weights and 4th with joint encoding. Both ranks were measured before reranking. [Technical methods](Architecture/Methods.md)

## Run on Windows

Install Python 3.12 and Node.js 22.12 or later with npm. Open the search in Chrome or Edge with hardware acceleration and WebGPU support for `shader-f16`.

```powershell
git clone https://github.com/atalaydenknalbant/artemis-ii-image-search.git
cd artemis-ii-image-search
.\lunar_search\start_search.bat
```

The launcher verifies the pinned models and opens the [local search page](http://127.0.0.1:8765/). First launch downloads about 2.41 GB of model files and converts the Text Small and Jina v3.5 weights for browser inference. Converted weights use about 2.38 GB of additional disk space. Later launches reuse the files.

Under **Photo embeddings**, choose **Separate image and annotation** to adjust the relative weight of pixels and annotations. **Joint image and annotation** encodes the full photo and its reviewed text together in 1 vector. Click a NASA image ID in the results table to open the original.

**Minimum similarity** starts at **0.20** and adjusts from −1.00 to 1.00 in steps of 0.01. The results update as you move it. The cutoff applies to the combined cosine in separate mode and the joint cosine in joint mode. At −1.00, the full embedding ranking is available. Exact NASA IDs and crew names use catalog lookups.

Choose **Without reranking** for the embedding order or **With Jina v3.5** to score candidate annotations on WebGPU. Choose **With Jina m0 (WebGPU)** to score candidate photos in the browser or **With Jina m0 (local CUDA)** to score them on the local server. Each reranker can reorder up to 12 photos that meet the cutoff. Other qualifying photos keep their embedding order.

To enable browser m0, install `onnx` and the packages in `lunar_search/requirements.txt` in your Python environment, then run:

```powershell
python .\lunar_search\export_m0.py
```

The exporter verifies Jina’s checkpoint and saves the FP16 graphs and external weights in the local model cache. Open or reload the search page and select the WebGPU option. The export runs on CPU and generates about 4.42 GB of weights. During a search the browser reads the candidate photos from the local server and runs the vision tower, decoder, and scoring head locally on WebGPU.

For CUDA m0, use a Python environment with CUDA enabled PyTorch, Transformers 5.17, and the packages in `lunar_search/requirements.txt`. Stop any running search server, activate that environment, and run the same launcher. On first use m0 downloads and verifies about 4.90 GB of files. The local server keeps the model in GPU memory for later searches.

## Review the annotations

```powershell
.\Proposal\Annotations\start_image_review.bat
```

Use **←** and **→** to step through the photographs, or enter a NASA ID. The viewer displays the original, capture time, description, tags, crew names when identified, and transcript context when available. Expand **Text paired with this image for search** to inspect the embedding text. The viewer also includes the 106 archived records. [Local viewer](http://127.0.0.1:8767/image_review.html) · [Annotation CSV](Proposal/Annotations/artemis2_image_annotations.csv)

## Data and retrieval

The active index covers 11,235 photographs. The separate mode uses an image matrix from Omni Small and an annotation matrix from Text Small. The joint mode uses 1 Omni Small matrix. Each vector has 1,024 values. The 3 matrices total 138.06 MB, and the browser fetches the matrices for the selected mode. Both modes encode queries with Text Small on WebGPU. [Index manifest](lunar_search/index/manifest.json) · [Model revisions](lunar_search/models.lock.json)

Photographs and mission records come from NASA. [Artemis II PDS archive](https://pds-geosciences.wustl.edu/missions/artemis2/index.htm) · [Lunar science reports](https://science.nasa.gov/feature/artemis-ii-preliminary-lunar-science-report/)
