# arXiv Radar

**Spend less time searching for papers and more time reading them.**

Tell arXiv Radar what you study. It ranks recent papers by how closely they match your interests and shows the most relevant sentence from each abstract.

**[Open arXiv Radar](https://arxiv-radar.streamlit.app)** · Free to use · No account or API key required

![A seven-day Hybrid search in high-energy astrophysics. The first paper matches gamma ray bursts with a score of 0.727 and shows a passage from the abstract.](docs/hybrid-search.png)

*A seven-day search in high-energy astrophysics found 25 matches among 142 submissions. Your results will change as new papers arrive.*

[Quick start](#quick-start) · [Search modes](#choose-a-search-mode) · [FAQ](#frequently-asked-questions) · [Technical details](#technical-details)

## What you can do

- **Follow several topics at once.** Each paper appears once, with its strongest matching topic.
- **Decide what to read.** Skim the quoted passage and up to three keywords, expand the abstract or open the PDF.
- **Check what you might have missed.** See which papers ranked highly in a second search but fell outside your results.
- **Try related search terms.** Preview the papers you could find by adding an abbreviation or a different word form.
- **Save a reading list.** Download every match, including links, scores, full abstracts and the settings you used.

## Quick start

To try the search pictured above, [open the app](https://arxiv-radar.streamlit.app) and select **Start radar scan**. The example is already filled in.

1. In the sidebar, enter one [arXiv category code](https://arxiv.org/category_taxonomy) under **arXiv category**.
2. Enter specific topics under **Research interests**. Separate them with commas or put each on a new line.
3. Start with **7 days**, **Hybrid** and a **minimum score of 0.45**. Select **Start radar scan**.
4. Open **Full abstract** to read a passage in context. Select a paper title to visit arXiv.
5. If **What might you have missed?** appears, review the extra papers. Tick **Include in download** for any you want to keep. The Markdown download includes all pages of matches and any extras you selected.

### Searches to try

| Field | Category | Copy into Research interests |
| --- | --- | --- |
| High-energy astrophysics | `astro-ph.HE` | `supernova remnants, gamma-ray bursts` |
| Machine learning | `cs.LG` | `low-rank adaptation, model quantization` |
| Language processing | `cs.CL` | `multilingual retrieval, machine translation` |
| Neuroscience | `q-bio.NC` | `visual perception, neural decoding` |
| Quantum physics | `quant-ph` | `single-photon sources, optical cavities` |

Keep words together when they describe one idea. For example, `pulsar timing` is one topic. Entering `pulsar, timing` lets a paper match either topic independently.

## Choose a search mode

| Mode | When to use it | Starting score |
| --- | --- | --- |
| **Hybrid** | Start here. It considers the meaning of the title and abstract and gives extra weight to words you used. | 0.45 |
| **Semantic** | Try this when authors use different terms for the same idea. It compares your topic with the meaning of the abstract. | 0.50 |
| **Keyword** | Use this for specific terms such as `JWST` or `QLoRA`. It counts topic words in the abstract and needs no model download. | 0.50 |

A paper appears if **any one** of your topics meets the minimum score. The best matches come first, with newer papers first in a tie. Compare scores within the same mode. The scores measure similarity and shouldn't be read as probabilities.

## What might you have missed?

Radar checks the top 10 results of a second ranking on the same submissions and topics. It removes papers already on any page of your main results. For example, a paper about gamma-ray bursts might use only “GRB” in its title. Its abstract could rank second in Semantic search while its Hybrid score of 0.446 falls just below your 0.45 minimum.

| Your scan | Second ranking | Minimum for the second ranking |
|---|---|---:|
| Hybrid | Semantic | 0.50 |
| Semantic | Hybrid | 0.45 |
| Keyword or Keyword fallback | Keyword matching in titles | 0.50 |

Your slider controls the main results. The extra papers keep their original rank in the second search. Each shows why the main search excluded it. You can still review these suggestions when your main search returns zero matches.

Selecting a paper adds it to a separate section of your download. Your selections last until you start a new scan. This check can surface useful leads, but it only covers the same category and date range.

## Try related search terms

When authors write “gamma-ray bursts (GRBs)”, Radar can try `gamma ray burst GRB` as an extra topic. It also checks word forms such as `supernovae` for `supernova`. Each suggestion links to a paper that uses the wording.

1. Open **Try related search terms** when it appears. The number beside each term counts the extra matches it would add to your last scan.
2. Select one or more terms to preview up to ten titles. The total counts each new paper once, even when several terms find it. Review the titles because abbreviations can have several meanings.
3. Choose **Add to research interests** to append the terms in the sidebar. Your results and download stay the same until you select **Start radar scan** again. The rolling date window may change between scans.

Radar tests up to 16 candidate terms using the same papers, mode and minimum score. It shows up to five suggestions with distinct sets of new matches, prioritizing those that recover papers from **What might you have missed?** If none add matches, this section stays hidden. All suggestions use the titles and abstracts already fetched for your scan.

## Frequently asked questions

**Why did I get no results?**

- **No new submissions** — Check the category code and extend **Days back** up to 14 days. The date filter uses the first submission date, so a revision of an older paper won't count as new.
- **No matches** — Lower **Minimum score** by 0.05 and scan again. Raise it if your reading list gets too long.

**Why is my first scan slow?**

The app fetches papers from arXiv and may need to download the matching model. Busy categories can take longer. Try a shorter window or **Keyword** mode. If arXiv reports too many requests, wait a few minutes before retrying.

**What does “Keyword fallback” mean?**

The model couldn't load or run. The app switched to keyword matching and kept your minimum score. You can still read and download the results.

**Is the quoted sentence a summary?**

It's a passage from the original abstract chosen for its similarity to your topic. It might describe the background or methods. Check the full abstract or paper for the authors' conclusions.

**Where do my search terms go?**

On the hosted app, the Streamlit server compares your topics with the papers. Only the category and dates go into the arXiv query. If you run the app locally, your computer handles the comparison.

**Why does my download show earlier settings?**

The report reflects your last completed scan. Select **Start radar scan** after changing the sidebar to update the results and download.

## Technical details

<details>
<summary><strong>Architecture and scoring</strong></summary>

![arXiv metadata and research topics feed the selected scoring mode. The app keeps the best topic for each paper, filters by score and exports the ranked matches.](architecture.png)

[Diagram source](docs/architecture.dot) · [Streamlit interface](main.py) · [Retrieval and ranking](utils.py)

The app pages through the [arXiv API](https://info.arxiv.org/help/api/user-manual.html), caches public metadata for up to an hour and applies a rolling 1–14 day window in UTC. It scores each paper separately for each topic before choosing the highest score.

**Hybrid and Semantic** use cosine similarity between normalized embeddings from a pinned version of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The model runs on the CPU and uses the first 256 word pieces of long abstracts for similarity. The first download is anonymous. A host that clears its cache may need to download the weights again.

**Hybrid** combines title similarity (40%), abstract similarity (40%) and word coverage (20%). Coverage is the average fraction of distinct topic words found in the title and in the full abstract. It accounts for hyphens and simple plurals and ignores common connecting words. If the title is missing, the abstract supplies both fields.

The first result in the screenshot scores **0.727** for `gamma ray bursts` based on these three components.

```text
0.40 × 0.735  +  0.40 × 0.583  +  0.20 × 1.000  ≈  0.727
```

**Semantic** uses abstract similarity alone. **Keyword** divides the number of distinct topic words found in the abstract by the number in the topic, ignoring punctuation and case. It requires at least one matching word.

</details>

<details>
<summary><strong>Install and run locally</strong></summary>

Use Python 3.10–3.12 and Git. From a terminal, clone the repository and create a virtual environment.

```bash
git clone https://github.com/devimisra/arxiv-radar.git
cd arxiv-radar
python -m venv venv
```

Activate the environment with `source venv/bin/activate` on macOS or Linux, or `.\venv\Scripts\Activate.ps1` in Windows PowerShell. Then run the following commands.

```bash
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

Open the local URL printed by Streamlit. Fetching new papers requires internet access. You can also deploy `main.py` on Streamlit Community Cloud with the secrets section empty.

</details>

<details>
<summary><strong>Search from Python</strong></summary>

After installation, run this example from the repository directory to print the top five matches from the last seven days.

```python
from datetime import datetime, timedelta, timezone

from utils import fetch_arxiv_papers, load_embedding_model, rank_papers

now = datetime.now(timezone.utc)
cutoff = now - timedelta(days=7)
papers = fetch_arxiv_papers("astro-ph.HE", cutoff.date(), now.date())
recent = [paper for paper in papers if cutoff <= paper.published <= now]
topics = ("supernova remnants", "gamma-ray bursts")

matches = rank_papers(recent, topics, threshold=0.45, model=load_embedding_model())
for match in matches[:5]:
    print(match.paper.title, match.topic, round(match.score, 3))
    print(match.excerpt, match.paper.url)
```

For Semantic search, pass `hybrid=False` alongside the model. For Keyword search, omit the `model` argument. Set `threshold=0.50` to match the starting score for either mode.

To check for additional papers, use `rank_with_comparison` from `utils` with the same arguments. It returns `(matches, comparison)`. When a comparison is available, `comparison.missed` contains each extra paper’s rank in the second search and its best topic and score in each search.

Each item in `comparison.suggestions` contains a proposed `term` with its source and a tuple of additional papers in `additions`. See [how Radar finds terms](terminology.py).

</details>

<details>
<summary><strong>Benchmark results and tests</strong></summary>

The [benchmark](benchmarks/retrieval.json) contains **40 synthetic papers and 15 queries** in three categories. Each query is evaluated against every paper in its category. Grades are 2 for a direct match, 1 for a related paper and 0 otherwise. We used these examples to choose the starting cutoff, so the results are a check on this dataset and may differ on new searches.

| Mode | Minimum score | MRR | Hit@3 | Precision@3 | Recall@3 | NDCG@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Semantic | None | 0.736 | 0.933 | 0.533 | 0.533 | 0.526 |
| Hybrid | None | 0.867 | 1.000 | 0.667 | 0.683 | 0.738 |
| Semantic | 0.45 | 0.656 | 0.800 | 0.378 | 0.378 | 0.397 |
| Hybrid | 0.45 | 0.733 | 0.800 | 0.400 | 0.389 | 0.516 |
| Semantic | 0.50 | 0.567 | 0.667 | 0.311 | 0.300 | 0.319 |
| Hybrid | 0.50 | 0.533 | 0.600 | 0.289 | 0.267 | 0.361 |

Without a cutoff, Hybrid placed a relevant paper in the first three results for all 15 queries. At 0.45, it did so for 12. This is why lowering the cutoff can help when a search returns too few papers.

The [evaluation script](evaluate.py) averages each metric across queries. Grades 1 and 2 both count as relevant.

- **MRR** averages the reciprocal rank of the first relevant paper. A search with no relevant result scores zero.
- **Hit@3** measures the fraction of searches with a relevant paper in the top three.
- **Precision@3** divides relevant papers in the first three positions by three. Empty slots count as misses.
- **Recall@3** measures the fraction of all relevant papers for a query that appear in the top three.
- **NDCG@3** compares the top three with the ideal ordering, giving more credit to direct matches near the top. It uses gain `2^grade − 1` and discount `1 / log2(rank + 1)`.

After installing the app dependencies, run the tests and reproduce the comparison.

```bash
python -m pip install pytest
python -m pytest -m "not model"  # Offline tests
python -m pytest                 # Includes the MiniLM tests
python evaluate.py               # Reproduce the table
python evaluate.py --k 5 --threshold 0.40 --verbose
```

[GitHub Actions](https://github.com/devimisra/arxiv-radar/actions/workflows/test.yml) runs the tests on pushes and pull requests to `main`.

</details>
