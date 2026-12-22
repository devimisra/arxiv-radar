# arXiv Radar

[Open the Streamlit app](https://arxiv-radar.streamlit.app) · [Browse arXiv categories](https://arxiv.org/category_taxonomy) · [Test results](https://github.com/devimisra/arxiv-radar/actions/workflows/test.yml)

Find recent arXiv papers by research topic. Each result shows the topic that matched best, a sentence quoted from the abstract, up to three keywords and links to the paper and PDF. You can download the complete ranked list as Markdown.

**No account, API key or paid inference service is required.** The app retrieves public metadata from arXiv. It scores papers on the machine running Streamlit. The search terms you enter are used there, and only the category and date range go into the arXiv query.

## Find papers

1. Enter one category, such as `astro-ph.HE`, and one or more topics separated by commas or new lines. Try `supernova remnants, gamma-ray bursts`.
2. Select a window of 1–14 days. Start with **Hybrid** and a minimum score of **0.45**. Raise it for a shorter reading list or lower it to explore more papers.
3. Select **Start radar scan**. Results are ordered by score, then by most recent submission. Open **Full abstract** to read the quote in context.
4. **Download all matches** saves every page of results with the original settings and scan time. Changing the sidebar only affects the next scan.

## How matching works

| Mode and default cutoff | How the score is calculated | What it needs |
| --- | --- | --- |
| **Hybrid** · 0.45 | 40% title similarity, 40% abstract similarity and 20% word coverage | A cached MiniLM model or an anonymous first download |
| Semantic · 0.50 | Cosine similarity between the abstract and each topic | The same MiniLM model |
| Keyword · 0.50 | Fraction of distinct words from a topic that appear in the abstract, ignoring case and punctuation | No model or model download |

Hybrid uses cosine similarity between normalized MiniLM embeddings. For each topic it also measures the fraction of distinct topic words found in the title and in the abstract, then averages those two fractions. This handles hyphens and simple plurals and ignores common connecting words. If a title is missing, the abstract supplies both fields.

For example, a title similarity of 0.70, abstract similarity of 0.50 and word coverage of 0.75 give a hybrid score of `0.40 × 0.70 + 0.40 × 0.50 + 0.20 × 0.75 = 0.63`. Results and downloads show the three components for the winning topic.

Each topic gets its own score. The highest score wins and must meet the selected cutoff. Keyword mode requires at least one matching word. Scores are ranking signals and have different meanings across modes. A score of 0.63 does not imply a 63% probability of relevance.

The app compares the winning topic with sentences from the abstract and quotes the closest one. It ranks individual terms and short phrases by frequency, giving extra weight to the title. A matching sentence may describe background or methods. Check the paper for the authors' conclusions.

### Data and model availability

- arXiv Radar pages through the [arXiv API](https://info.arxiv.org/help/api/user-manual.html) by first submission date and applies a rolling UTC cutoff. A revision of an older paper does not count as a new submission. Public metadata is cached for up to one hour. Fetching new records requires internet access.
- The first Hybrid or Semantic scan with papers may download a pinned revision of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) into the local Hugging Face cache. The model runs on the CPU. Hosts with temporary storage may need to download it again after restarting. MiniLM considers the first 256 word pieces of long abstracts for similarity. Hybrid word coverage uses the entire abstract.
- If the model cannot load or run, the app labels the scan **Keyword fallback** and keeps the selected threshold. Choose **Keyword** directly to skip all model access. There are no text generation requests or per-paper inference fees.

## Run locally

Use Python 3.10–3.12. From the repository directory, run the following in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

Open the local URL printed by Streamlit. The same entry point works on Streamlit Community Cloud. Leave the app secrets empty.

## Use the pipeline from Python

```python
from datetime import datetime, timedelta, timezone
from utils import fetch_arxiv_papers, load_embedding_model, rank_papers

now = datetime.now(timezone.utc)
cutoff = now - timedelta(days=7)
papers = fetch_arxiv_papers("astro-ph.HE", cutoff.date(), now.date())
recent = [paper for paper in papers if cutoff <= paper.published <= now]
topics = ("supernova remnants", "gamma-ray bursts")

# Pass hybrid=False for abstract-only similarity. Omit model for keyword search.
matches = rank_papers(recent, topics, threshold=0.45, model=load_embedding_model())
for match in matches[:5]:
    print(match.paper.title, match.topic, round(match.score, 3))
    print(match.excerpt, match.paper.url)
```

## Tests and ranking evaluation

```bash
python -m pip install pytest
python -m pytest -m "not model"  # Offline, including simulated arXiv and Streamlit scans
python -m pytest                 # Also evaluates the actual MiniLM model
python evaluate.py               # Compare the two MiniLM ranking methods
python evaluate.py --k 5 --threshold 0.40 --verbose
```

The [benchmark](benchmarks/retrieval.json) contains 40 synthetic title and abstract pairs and 15 queries across three categories. Each query is evaluated against every paper in its category. Grades are 2 for a direct match, 1 for a related paper and 0 for an unlisted paper. These judgments are illustrative. The benchmark is small and was used to choose the starting cutoff, so its scores cannot establish performance on unseen searches.

The evaluation uses the same ranking code as the app and reports both modes before filtering, at 0.50 and at the selected cutoff. It averages each metric across queries. A relevant paper has grade 1 or 2.

| Metric | What it measures |
| --- | --- |
| MRR | Reciprocal rank of the first relevant paper, averaged across searches. A search with no relevant result scores zero. |
| Hit@K | Fraction of queries with at least one relevant paper in the first K positions. |
| Precision@K | Relevant papers in the first K positions divided by K. Empty slots count as misses. |
| Recall@K | Fraction of all relevant papers in the category retrieved in the first K positions. |
| NDCG@K | Rank quality relative to the ideal ordering, with gain `2^grade − 1` discounted by `log2(rank + 1)`. |

GitHub Actions runs the offline tests and the model evaluation on changes to `main`. Model tests use cached weights when available and otherwise download them anonymously. The suite also checks date filtering, keyword fallback, excerpt extraction, pagination and exports.
