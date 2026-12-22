# arXiv Radar

[Open the Streamlit app](https://arxiv-radar.streamlit.app) · [Browse arXiv categories](https://arxiv.org/category_taxonomy) · [Test results](https://github.com/devimisra/arxiv-radar/actions/workflows/test.yml)

Find recent arXiv papers by research topic. Each result shows the topic that matched best, a sentence quoted from the abstract, up to three keywords and links to the paper and PDF. You can download the complete ranked list as Markdown.

**No account, API key or paid inference service is required.** The app retrieves public metadata from arXiv. It scores papers on the machine running Streamlit. The search terms you enter are used there, and only the category and date range go into the arXiv query.

## Find papers

1. Enter one category, such as `astro-ph.HE`, and one or more topics separated by commas or new lines. Try `supernova remnants, gamma-ray bursts`.
2. Select a window of 1–14 days and a search mode. Start with a minimum score of 0.50 and lower it if you get too few matches.
3. Select **Start radar scan**. Results are ordered by score, then by most recent submission. Open **Full abstract** to read the quote in context.
4. **Download all matches** saves every page of results with the original settings and scan time. Changing the sidebar only affects the next scan.

## How matching works

| Mode | How the score is calculated | What it needs |
| --- | --- | --- |
| Semantic | Cosine similarity between the abstract and each topic, using normalized MiniLM vectors | A cached model or an anonymous first download |
| Keyword | Fraction of distinct words from a topic that appear in the abstract, ignoring case and punctuation | No model or model download |

The highest scoring topic determines whether a paper passes the threshold. In keyword mode at least one word must match. Scores from the two modes have different meanings. Neither is a probability.

The app compares the winning topic with sentences from the abstract and quotes the closest one. It ranks individual terms and short phrases by frequency, giving extra weight to the title. A matching sentence may describe background or methods. Check the paper for the authors' conclusions.

### Data and model availability

- arXiv Radar pages through the [arXiv API](https://info.arxiv.org/help/api/user-manual.html) by first submission date and applies a rolling UTC cutoff. A revision of an older paper does not count as a new submission. Public metadata is cached for up to one hour. Fetching new records requires internet access.
- The first semantic scan with papers may download a pinned revision of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) into the local Hugging Face cache. The model runs on the CPU. Hosts with temporary storage may need to download it again after restarting. MiniLM considers the first 256 word pieces of long abstracts for ranking.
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

# Omit the model argument for keyword search.
matches = rank_papers(recent, topics, threshold=0.5, model=load_embedding_model())
for match in matches[:5]:
    print(match.paper.title, match.topic, round(match.score, 3))
    print(match.excerpt, match.paper.url)
```

## Tests

```bash
python -m pip install pytest
python -m pytest -m "not model"  # Offline, including simulated arXiv and Streamlit scans
python -m pytest               # Also evaluates the actual MiniLM model
```

The model test uses cached weights when available and otherwise downloads them anonymously. It checks the production ranking function against a small reference set using mean reciprocal rank and hit rate at three. The rest of the suite covers date filtering, keyword search, extraction, error handling, pagination and exports.
