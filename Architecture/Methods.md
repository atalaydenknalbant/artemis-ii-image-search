# Artemis II retrieval method

![Separate and joint embedding architectures, minimum similarity, and optional reranking for the same NASA exposure](<01 system architecture.png>)

## Documents and visual evidence

The release contains 11,341 distinct NASA exposures. Each CSV row records a frame ID, original image URL, acquisition metadata, a visual description, and tags. Human feedback informed the annotation drafts produced with GPT-6.2 Astra. Pictured crew, photographer credits, and transcript speakers have separate fields. Nearby speech supplies time context. A caption or report figure that identifies the exact exposure provides stronger evidence for a specific subject. The active index contains 11,235 photos. The annotation viewer includes the 106 archived frames as well. [Annotation data](../Proposal/Annotations/artemis2_image_annotations.csv) · [NASA science reports](https://science.nasa.gov/feature/artemis-ii-preliminary-lunar-science-report/)

## Separate visual and text indexes

Jina v5 Omni Small encodes each verified full RGB photograph with a constant image document prefix. Images are resized onto a 32 pixel grid within a budget of 512 visual tokens. Jina v5 Text Small independently encodes each reviewed text annotation with its document prefix. Last token pooling and L2 normalization produce 1,024 values on each side. Both matrices share the same 11,235 catalog rows. The browser validates their byte counts, SHA256 checksums, model revisions and catalog alignment. [Visual builder](../lunar_search/build_image_index.py) · [Annotation builder](../lunar_search/build_annotation_index.py) · [Omni Small model card](https://huggingface.co/jinaai/jina-embeddings-v5-omni-small-retrieval)

## Joint image and annotation index

Omni Small receives the image and its reviewed text in the same document. Its vision tower processes 16 × 16 pixel patches and merges 2 × 2 patch groups into visual tokens. The 28 layer decoder processes the visual tokens and the annotation tokens together. The last token produces 1 normalized vector of 1,024 values for the exposure. [Joint index builder](../lunar_search/build_image_index.py)

## Browser scoring and result selection

Text Small encodes the query into a unit vector on WebGPU. The browser reads the chosen index matrices from IndexedDB into RAM. In separate mode, image weight *w* sets the similarity to *w* × image cosine + (1 − *w*) × annotation cosine. In joint mode, similarity is the dot product of the query and joint unit vectors. Moving either slider reuses the computed cosine values. [Browser scoring](../lunar_search/web/retrieval.js) · [Text Small model card](https://huggingface.co/jinaai/jina-embeddings-v5-text-small-retrieval)

The browser keeps photos whose embedding similarity meets or exceeds the user’s minimum, initially 0.20. The slider spans −1.00 to 1.00 in steps of 0.01. With reranking enabled, v3.5 scores up to 12 qualifying annotations together on WebGPU. Jina m0 scores the candidate photos against the query using an FP16 ONNX export on browser WebGPU or the Transformers checkpoint on local CUDA. The remaining qualifying photos keep their embedding order. Exact NASA IDs and crew names use their catalog lookups. [Browser photo reranker](../lunar_search/web/rerank-m0-webgpu.js) · [Local photo reranker](../lunar_search/rerank_m0.py)

On an RTX 4090 Laptop GPU, the WebGPU and CUDA m0 paths scored the same 48 query and photo pairs across 4 shortlists. The mean absolute score difference was 0.016, the maximum was 0.061, and both backends chose the same top photo for 3 of 4 queries. Separate runs with the query encoder unloaded showed peak VRAM increases of 8.37 GiB in Chrome WebGPU and 5.85 GiB in CUDA, measured against each run’s GPU baseline. Warm reranking took 27.3 to 30.9 seconds on WebGPU and 4.5 to 5.5 seconds on CUDA per 12 photos. The comparison includes differences in image resizing and numeric precision.

## Measured example

NASA’s preliminary science report identifies Ohm crater in ART002E009585. For the query “Long bright rays spreading outward from Ohm crater,” the browser measured an image cosine of 0.3370 and an annotation cosine of 0.5755. At image weight 0.50, the combined score was 0.4563, placing the frame 41st. Joint encoding scored it 0.5504 and placed it 4th. Both scores pass the default cutoff. Only the joint ranking puts this exposure within the 12 candidates eligible for reranking. These are measurements for this query and exposure. [Original NASA image](https://pds-imaging.jpl.nasa.gov/archive/archive/artemis/artemis2/artemis2_crew_camera/browse/fd06/art002e009585_nkd5015_prc_v01.png) · [NASA report, figure 5.17A](https://assets.science.nasa.gov/content/dam/science/missions/artemis/artemis-ii-prelimsci-report-/Artemis%20II_Preliminary%20Science%20Report.pdf#page=61)

The vector strips show the first 8 values of this frame’s image, annotation, and joint embeddings. The photograph is credited to NASA and the Artemis II crew. The workstation pictogram is by Katzenbaer. [Pictogram](https://openclipart.org/download/16905) · [STIX typefaces](https://github.com/stipub/stixfonts) · [OpenAI mark](https://openai.com/brand/) · [Jina wordmark](https://jina.ai/logo-Jina-1024.zip)
