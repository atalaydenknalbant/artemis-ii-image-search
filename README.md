# Artemis II image search

Search 11,235 NASA Artemis II photographs by describing a scene, naming a crew member or entering a NASA image ID. Open a result to see the full photograph, its reviewed annotation and available NASA sources.

![Full WebGPU search for Earth above the Moon’s horizon. The Artemis II patch rotates while Nemotron ranks 12 photos, then the top result opens.](media/artemis-ii-webgpu-search.gif)

[Watch the full search GIF](https://raw.githubusercontent.com/atalaydenknalbant/artemis-ii-image-search/main/media/artemis-ii-webgpu-search.gif) · Recorded in Chrome with the initial model load shortened.

For **“Earth above the Moon’s horizon,”** the joint index placed [ART002E019187](https://pds-imaging.jpl.nasa.gov/archive/archive/artemis/artemis2/artemis2_crew_camera/browse/fd06/art002e019187_nkd5015_prc_v01.png) 11th by cosine similarity. Nemotron compared the query with each of the 12 shortlisted photos and its annotation, then ranked this frame **1st**.

## Architecture

![Figure 2 from Figma. A NASA photo and its reviewed annotation enter the joint or separate indexes. The browser encodes the query, compares vectors and ranks the results.](Architecture/artemis-ii-figma.png)

**Figure 2** shows the original experiment. With the original annotations, frame `ART002E021206` ranked 1st in joint mode and 40th in separate mode. The current app uses revised annotations, and Nemotron now reorders the shortlist in both modes.

**GPT-6.3 Astra** produced the final photo descriptions and tags. Reviewers checked names and visible details against the photographs and NASA records. The [annotation CSV](Proposal/Annotations/artemis2_image_annotations.csv) distinguishes people in the frame from photographers and transcript speakers.

**Jina Embeddings v5 Omni Small Retrieval** encodes a photo and its annotation together by default. In separate mode it encodes the photo alone. **Jina Embeddings v5 Text Small Retrieval** encodes the query in the browser and supplies the annotation vectors for separate mode.

[Open the full resolution Figma export](Architecture/artemis-ii-figma.png) · [Current ranking diagram and measured results](Architecture/Methods.md)

## Run on Windows

Install Python 3.12 and Node.js 22.12 or later with npm. Open the search in Chrome or Edge with hardware acceleration and WebGPU support for `shader-f16`.

```powershell
git clone https://github.com/atalaydenknalbant/artemis-ii-image-search.git
cd artemis-ii-image-search
.\lunar_search\start_search.bat
```

The launcher verifies the pinned models and opens the [local search page](http://127.0.0.1:8765/). First launch downloads about 2.41 GB of model files and converts the Text Small and Jina v3.5 weights for browser inference. Converted weights use about 2.38 GB of additional disk space. Later launches reuse the files.

The demo uses the default **Joint image and annotation** mode, **NVIDIA Nemotron-3.5-Rerank-1B-BF16** and a minimum similarity of **0.20**. To reproduce it, [prepare Nemotron](#prepare-nemotron) before searching. You can also select **Without reranking** to start with the embedding results.

## Search controls

Choose **Separate image and annotation** to adjust how much each input contributes. Click a NASA image ID in the results table to open the photo.

**Minimum similarity** adjusts from −1.00 to 1.00 in steps of 0.01. The cutoff applies before reranking. It uses the joint cosine in joint mode and the weighted average of the 2 cosines in separate mode. Exact NASA IDs and crew names use catalog lookups.

**NVIDIA Nemotron-3.5-Rerank-1B-BF16** ranks up to 12 candidates using the query, each photo and its reviewed annotation. **Jina Reranker v3.5** uses annotations to rank the shortlist in separate mode and break cosine ties in joint mode. Photos beyond the shortlist keep their embedding order.

The Artemis II patch appears during a search. Click it to play or pause the animation. The app follows your device’s motion preference until you choose a setting in this browser.

The counter tracks each photo Nemotron evaluates. Results appear when ranking finishes. **Rank 1 of 12** means the photo placed 1st on that shortlist. **Joint cosine** shows the original similarity used to select candidates.

## Prepare Nemotron

Run these commands from the project folder to install the export dependencies and prepare the browser model.

```powershell
python -m pip install onnx -r .\lunar_search\requirements.txt
python .\lunar_search\export_nemotron.py
```

The exporter verifies NVIDIA’s Nemotron-3.5-Rerank-1B-BF16 checkpoint and writes about 3.11 GB of FP16 ONNX weights to the local model cache. The final feedforward projection uses FP32 computation for score accuracy. Rerun the exporter to refresh an older cache, then reload the search page. The browser resizes each full frame to a maximum of 560 pixels along its longest edge, then pairs it with the query and the reviewed annotation in a WebGPU worker.

## Review the annotations

```powershell
.\Proposal\Annotations\start_image_review.bat
```

Use **←** and **→** to step through the photographs, or enter a NASA ID. The viewer displays the original, capture time, description, tags, crew names when identified, and transcript context when available. Expand **Text paired with this image for search** to inspect the embedding text. The viewer also includes the 106 archived records. [Local viewer](http://127.0.0.1:8767/image_review.html) · [Annotation CSV](Proposal/Annotations/artemis2_image_annotations.csv)

## Data and retrieval

The active index covers 11,235 photographs. The separate mode uses an image matrix from Omni Small and an annotation matrix from Text Small. The joint builder resizes each full frame with Lanczos and encodes it with its annotation using a budget of 1,280 visual tokens. Each vector has 1,024 values. The 3 matrices total 138.06 MB, and the browser fetches the matrices for the selected mode. Both modes encode queries with Text Small on WebGPU. [Index manifest](lunar_search/index/manifest.json) · [Model revisions](lunar_search/models.lock.json)

Photographs and mission records come from NASA. [Artemis II PDS archive](https://pds-geosciences.wustl.edu/missions/artemis2/index.htm) · [Lunar science reports](https://science.nasa.gov/feature/artemis-ii-preliminary-lunar-science-report/)
