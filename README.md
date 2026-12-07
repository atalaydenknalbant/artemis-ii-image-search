# Artemis II image search

Find NASA Artemis II photographs by describing a lunar feature, an object, or a scene. The browser searches 11,235 active exposures and shows each matching photograph with its description and available NASA evidence. You can also look up an exact NASA image ID or the name of a crew member pictured in a photo.

![Recording of the running browser app opening the Ohm crater photograph and then a wristwatch sequence](media/search-demo.gif)

## Run on Windows

Install Python 3.12 and Node.js 22.12 or later with npm. Open the search in Chrome or Edge with hardware acceleration and WebGPU support for `shader-f16`.

```powershell
git clone https://github.com/atalaydenknalbant/artemis-ii-image-search.git
cd artemis-ii-image-search
.\lunar_search\start_search.bat
```

The launcher prepares Pillow and the JavaScript runtime, downloads the pinned browser model files on the first run (about 1.02 GB), and opens the [local search page](http://127.0.0.1:8765/). Subsequent launches reuse verified local files. The vector index ships in the repository. Missing photographs are fetched from NASA when needed and checked against their recorded size and MD5.

Try `Long bright rays spreading outward from Ohm crater`, `A wristwatch floating in front of Earth`, or the frame ID `ART002E009585`. **More examples** displays all 10 suggested queries. **Group sequences** lets you browse related exposures together.

## Review the annotations

In the search results, open a photo labeled **Matched crop** and choose **View matched crop** to inspect the area that matched your description. Choose **View full photo** to see its surroundings.

```powershell
.\Proposal\Annotations\start_image_review.bat
```

Use **←** and **→** to step through the photographs, or enter a NASA ID. The viewer displays the original, capture time, description, tags, crew names when identified, and transcript context when available. Expand **Text paired with this image for search** to inspect the embedding text. The viewer also includes the 106 archived records. [Local viewer](http://127.0.0.1:8767/image_review.html) · [Annotation CSV](Proposal/Annotations/artemis2_image_annotations.csv)

## Data and retrieval

| Data | Contents |
| --- | --- |
| Collection | 11,341 exposures with 109 annotation columns. The crew camera collection contributes 10,329 images and Orion cameras contribute 1,012. |
| Active search index | 11,235 unit vectors with 768 values per photo. The float32 vector matrix occupies 34.51 MB. |
| Photo region index | 44,940 overlapping crops encoded from original pixels. The float16 vectors occupy 69.03 MB. Regional color measurements occupy 1.21 MB. |
| Archived exposures | 99 white frames and 7 frames obscured by glare. |

GPT-6.2 Astra drafted descriptions, and human reviewers corrected or flagged details. Jina v5 Omni Nano encodes each photograph together with its final annotation. In the browser, Jina v5 Text Nano compares a search with the full photo index. Jina Reranker v2 checks descriptions and source passages. A visible object can qualify through the image embedding even when the annotation omits its name. Open a result to see the photograph and the evidence behind the match. [Technical methods](Architecture/Methods.md) · [Index manifest](lunar_search/index/manifest.json) · [Browser model revisions](lunar_search/models.lock.json)

For ordinary descriptions, the browser can compare several meanings of a word using Princeton WordNet 3.0. It chooses the meaning that best fits the initial image results. Searches that cover much of the archive also use recorded subjects, such as celestial bodies visible in the photographs. Large result sets can be paged with or without sequence grouping. An apparent spelling error leaves the entered text in place. [Visual search implementation](lunar_search/web/visual-search.js) · [WordNet license](https://wordnet.princeton.edu/license-and-commercial-use)

![Retrieval model showing the image patches, reviewed text, joint encoder, browser search and relevance cutoff](<Architecture/01 system architecture.png>)

Photographs and mission records come from NASA. [Artemis II PDS archive](https://pds-geosciences.wustl.edu/missions/artemis2/index.htm) · [Lunar science reports](https://science.nasa.gov/feature/artemis-ii-preliminary-lunar-science-report/)
