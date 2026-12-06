# Artemis II retrieval method

![Computation graph of the joint document encoder, query encoder, and text reranker](<01 system architecture.png>)

## Documents and visual evidence

The release contains 11,341 distinct NASA exposures. Each CSV row records a frame ID, original image URL, acquisition metadata, a visual description, and tags. Human feedback informed the annotation drafts produced with GPT-6.2 Astra. Pictured crew, photographer credits, and transcript speakers have separate fields. Nearby speech supplies time context. A caption or report figure that identifies the exact exposure provides stronger evidence for a specific subject. The active index contains 11,235 photos. The annotation viewer includes the 106 archived frames as well. [Annotation data](../Proposal/Annotations/artemis2_image_annotations.csv) · [NASA science reports](https://science.nasa.gov/feature/artemis-ii-preliminary-lunar-science-report/)

## Joint document encoding

For each active photo, Jina v5 Omni Nano receives the full RGB frame and its `paired_annotation_text` in a single document sequence. The offline build uses aspect preserving bicubic resizing on a 32 pixel grid with a budget of 512 visual tokens. Its 12 layer Qwen3-VL vision tower processes 16 × 16 pixel patches. A learned 2 × 2 spatial merger creates the visual tokens that occupy the image slots in the prompt. Bidirectional EuroBERT layers process the visual tokens and annotation tokens together. The last nonpadding hidden state is L2 normalized to produce a 768 dimensional vector. [Document encoder](https://huggingface.co/jinaai/jina-embeddings-v5-omni-nano-retrieval) · [Index provenance](../lunar_search/index/manifest.json)

The published matrix has 11,235 rows and 768 columns stored as little endian float32 values. Each row is aligned with a photo ID. The browser checks the catalog and vector hashes against the manifest, caches the assets in IndexedDB when available, and loads them into memory for search. [Index loading and exact ranking](../lunar_search/web/index-cache.js)

## Retrieval and reranking

An exact image ID uses the active catalog. A crew name uses the depicted person records. A descriptive query goes through Jina v5 Text Nano on WebGPU. The browser normalizes the query vector and compares it with every row of the matrix. The dot product equals cosine similarity because both vectors have unit length. Query constraints may narrow the eligible results. The shortlist takes the union of the top 192 eligible frames and the top 64 eligible frames with source evidence, keeping each exposure once. [Retrieval](../lunar_search/web/retrieval.js) · [Query planning](../lunar_search/web/query-plan.js)

Jina Reranker v2 scores the query paired with the full annotation, the visual description and tags, and each available source passage. The mean of the first 2 scores is the base score. A NASA passage can raise the neural score according to its evidence weight. The final relevance also incorporates coverage of the query terms in the record. For a query naming a mapped feature, relevance is 0.65 times the neural score plus 0.35 times term coverage. For other descriptive queries with zero coverage of the weighted terms, relevance is at most 0.35. Supported results must reach both 0.44 and the best supported relevance minus 0.12. A visually relevant candidate can consequently disappear from the final results when its text omits the queried detail. [Reranking implementation](../lunar_search/web/rerank.js) · [Configured thresholds](../lunar_search/web/search-policy.json)

## Example in the diagram

The query “Long bright rays spreading outward from Ohm crater” produced 68 candidates. The 3 highest supported relevance scores were 0.627 for ART002E009585, 0.394 for ART002E010014, and 0.287 for ART002E010009. The cutoff was 0.507 and ART002E009585 qualified. NASA’s preliminary science report identifies Ohm crater and its extended rays in that exposure. These numbers describe this query on the published index. [Original NASA image](https://pds-imaging.jpl.nasa.gov/archive/archive/artemis/artemis2/artemis2_crew_camera/browse/fd06/art002e009585_nkd5015_prc_v01.png) · [NASA report, figure 5.17A](https://assets.science.nasa.gov/content/dam/science/missions/artemis/artemis-ii-prelimsci-report-/Artemis%20II_Preliminary%20Science%20Report.pdf#page=61)

The inset shows 4 patches starting at pixel (768, 192) in the resized 864 × 576 frame. Merging patch groups gives 486 visual tokens for that photo. The matrix and query excerpts show channels 1 through 8. The highlighted matrix row is 1,119. The displayed cosines use all 768 channels. The photo is credited to NASA and the Artemis II crew. The public domain workstation pictogram is by Katzenbaer. [Pictogram](https://openclipart.org/download/16905) · [STIX typefaces](https://github.com/stipub/stixfonts) · [OpenAI mark](https://openai.com/brand/) · [Jina wordmark](https://jina.ai/logo-Jina-1024.zip)
