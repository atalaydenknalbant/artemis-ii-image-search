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

The browser keeps photos whose embedding similarity meets or exceeds the user’s minimum, initially 0.20. The slider spans −1.00 to 1.00 in steps of 0.01. An optional reranker scores up to 12 qualifying photos on WebGPU. Jina Reranker v3.5 receives the query and the reviewed annotation. NVIDIA Nemotron-3.5-Rerank-1B-BF16 receives the query and a candidate document containing the full photo and its reviewed annotation. The browser resizes the image to a maximum of 560 pixels on its longest edge. Its FP16 ONNX export runs the Pixtral vision encoder, bidirectional Ministral 3 language tower, and scoring head. Nemotron ranks the shortlist by relevance in both modes, using embedding similarity to break ties. Jina v3.5 ranks the shortlist in separate mode and breaks exact cosine ties in joint mode. The cutoff always applies to embedding similarity before reranking. Photos outside the shortlist retain their original order. Exact NASA IDs and crew names use their catalog lookups. [Candidate selection and ordering](../lunar_search/web/retrieval.js) · [Nemotron inputs](../lunar_search/web/rerank-nemotron.js) · [NVIDIA model card](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16)

In the earlier photo only benchmark on an RTX 4090 Laptop GPU, Nemotron scored 48 query and photo pairs across 4 shortlists in Chrome. With the query encoder unloaded, peak VRAM increased by 3.92 GiB above the run’s baseline. Warm reranking took 3.9 to 5.1 seconds per 12 photos.

## Measured example

NASA’s preliminary science report identifies Ohm crater in ART002E009585. For the query “Long bright rays spreading outward from Ohm crater,” the browser measured an image cosine of 0.3370 and an annotation cosine of 0.5755. At image weight 0.50, the combined score was 0.4563, placing the frame 41st. Joint encoding scored it 0.5504 and placed it 4th. Both scores pass the default cutoff. Only the joint ranking puts this exposure within the 12 candidates eligible for reranking. These are measurements for this query and exposure. [Original NASA image](https://pds-imaging.jpl.nasa.gov/archive/archive/artemis/artemis2/artemis2_crew_camera/browse/fd06/art002e009585_nkd5015_prc_v01.png) · [NASA report, figure 5.17A](https://assets.science.nasa.gov/content/dam/science/missions/artemis/artemis-ii-prelimsci-report-/Artemis%20II_Preliminary%20Science%20Report.pdf#page=61)

The vector strips show the first 8 values of this frame’s image, annotation, and joint embeddings. The photograph is credited to NASA and the Artemis II crew. The workstation pictogram is by Katzenbaer. [Pictogram](https://openclipart.org/download/16905) · [STIX typefaces](https://github.com/stipub/stixfonts) · [OpenAI mark](https://openai.com/brand/) · [Jina wordmark](https://jina.ai/logo-Jina-1024.zip)
