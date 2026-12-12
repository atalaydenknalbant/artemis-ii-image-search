# Artemis II retrieval method

![The browser retrieves ART002E019187 with a joint vector or separate photo and annotation vectors. Nemotron reorders the top 12 qualifying exposures.](01%20system%20architecture.png)

## Documents and visual evidence

The release contains 11,341 distinct NASA exposures. Each CSV row records a frame ID, original image URL, acquisition metadata, a visual description, and tags. GPT-6.3 Astra produced the final descriptions and tags. Reviewers checked crew names and visible details against the photographs and NASA records.

Pictured crew, photographer credits, and transcript speakers have separate fields. Nearby speech provides context. A NASA caption or report figure that identifies the exact exposure provides stronger evidence for a specific subject. The active index contains 11,235 photos. The annotation viewer includes the 106 archived frames as well. [Annotation data](../Proposal/Annotations/artemis2_image_annotations.csv) · [NASA science reports](https://science.nasa.gov/feature/artemis-ii-preliminary-lunar-science-report/)

## Separate visual and text indexes

Jina v5 Omni Small encodes each verified full RGB photograph with a constant image document prefix. Images are resized onto a 32 pixel grid within a budget of 512 visual tokens. Jina v5 Text Small independently encodes each reviewed text annotation with its document prefix. Last token pooling and L2 normalization produce 1,024 values on each side. Both matrices share the same 11,235 catalog rows. The browser validates their byte counts, SHA256 checksums, model revisions and catalog alignment. [Visual builder](../lunar_search/build_image_index.py) · [Annotation builder](../lunar_search/build_annotation_index.py) · [Omni Small model card](https://huggingface.co/jinaai/jina-embeddings-v5-omni-small-retrieval)

## Joint image and annotation index

Omni Small receives the full frame followed by its complete reviewed annotation. The joint builder uses Lanczos resampling to fit the frame to a 32 pixel grid with a budget of 1,280 visual tokens. The vision tower processes 16 × 16 pixel patches and merges 2 × 2 patch groups into visual tokens. The 28 layer decoder processes the visual tokens and the annotation tokens together. The last token produces 1 normalized vector of 1,024 values for the exposure. [Joint index builder](../lunar_search/build_image_index.py)

## Browser scoring and result selection

Text Small encodes the query into a unit vector on WebGPU. The browser reads the chosen index matrices from IndexedDB into RAM. In separate mode, image weight *w* sets the similarity to *w* × image cosine + (1 − *w*) × annotation cosine. In joint mode, similarity is the dot product of the query and joint unit vectors. Moving either slider reuses the computed cosine values. [Browser scoring](../lunar_search/web/retrieval.js) · [Text Small model card](https://huggingface.co/jinaai/jina-embeddings-v5-text-small-retrieval)

The browser keeps photos whose embedding similarity meets or exceeds the user’s minimum, initially 0.20. The slider spans −1.00 to 1.00 in steps of 0.01. An optional reranker scores up to 12 qualifying photos on WebGPU. Jina Reranker v3.5 receives the query and the reviewed annotation. NVIDIA Nemotron-3.5-Rerank-1B-BF16 receives the query and a candidate document containing the full photo and its reviewed annotation. The browser resizes the image to a maximum of 560 pixels on its longest edge. Its FP16 ONNX export runs the Pixtral vision encoder, bidirectional Ministral 3 language tower, and scoring head. Nemotron ranks the shortlist by relevance in both modes, using embedding similarity to break ties. Jina v3.5 ranks the shortlist in separate mode and breaks exact cosine ties in joint mode. The cutoff always applies to embedding similarity before reranking. Photos outside the shortlist retain their original order. Exact NASA IDs and crew names use their catalog lookups. [Candidate selection and ordering](../lunar_search/web/retrieval.js) · [Nemotron inputs](../lunar_search/web/rerank-nemotron.js) · [NVIDIA model card](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16)

## How to read the demo

The [browser recording](../media/artemis-ii-webgpu-search.gif) and the diagram above use the query **“Earth above the Moon’s horizon”**. The photograph is [ART002E019187](https://pds-imaging.jpl.nasa.gov/archive/archive/artemis/artemis2/artemis2_crew_camera/browse/fd06/art002e019187_nkd5015_prc_v01.png), taken with a Nikon D5 at 80 mm on April 6, 2026 at 22:30:53 UTC. A blue crescent Earth appears above the curved lunar horizon.

The diagram shows the actual frame prepared for the joint encoder at 1,376 × 928 pixels. The inset magnifies 4 adjacent patches that form 1 visual token. This frame uses 1,247 visual tokens in joint mode and 486 in separate mode. Each colored strip shows 16 components of a stored vector. The outlined row identifies this frame in the joint matrix.

We ran the same query in Chrome on WebGPU with a cutoff of 0.20. The ranks below refer to individual exposures before grouping. Separate mode gave the photo and annotation equal weight.

| Index | Initial similarity | Rank before Nemotron | Rank after Nemotron |
| :--- | ---: | ---: | ---: |
| Joint | 0.6923 | 11 | 1 |
| Separate | 0.6233 | 63 | 63 |

The separate index gave the photo a cosine of 0.4859 and its annotation a cosine of 0.7608. The combined score placed it outside the 12 candidates Nemotron could reorder. In joint mode the same photo reached the shortlist. Its displayed cosine stayed at 0.6923 when Nemotron moved it to 1st. This example illustrates how the shortlist affects a single search.

## Earlier measurements

In an earlier benchmark using photos alone on an RTX 4090 Laptop GPU, Nemotron scored 48 query and photo pairs across 4 shortlists in Chrome. With the query encoder unloaded, peak VRAM increased by 3.92 GiB above the run’s baseline. Warm reranking took 3.9 to 5.1 seconds per 12 photos.

The original annotation set produced different results for the same horizon query. In that WebGPU test, [ART002E021206](https://pds-imaging.jpl.nasa.gov/archive/archive/artemis/artemis2/artemis2_crew_camera/browse/fd06/art002e021206_nkd5015_prc_v01.png) ranked 1st by joint cosine (0.7031) and 40th with equal image and annotation weights (0.6300). The current demo uses the revised annotations and rebuilt vectors.

## Credits

Photographs by NASA and the Artemis II crew. The workstation pictogram is by Katzenbaer. [Pictogram](https://openclipart.org/download/16905) · [STIX typefaces](https://github.com/stipub/stixfonts) · [OpenAI mark](https://openai.com/brand/) · [Jina wordmark](https://jina.ai/logo-Jina-1024.zip)
