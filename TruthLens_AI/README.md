# TruthLens AI 🔎

**An evidence-review assistant for checking factual claims before sharing them.**

TruthLens AI is a Python/Gradio student project. It compares a user-entered claim with **supplied source excerpts** or a **Wikipedia article**. It retrieves source text, selects sentences addressing the same factual question, and predicts whether each sentence **supports**, **contradicts**, or **does not establish** the claim.

> **Important:** TruthLens does **not** establish objective truth, verify a publisher's authenticity, search independent news sites, or reliably detect all misinformation. Wikipedia is community-edited; check the article's citations. NLI confidence scores are *not probabilities that news is true or false*.

## The problem and my motivation

False claims can spread quickly, while it is easy to trust a convincing-looking article without checking its source. This project focuses on **transparent verification assistance**, not an unexplained "fake news" score. Users can inspect the actual evidence and decide whether they need to investigate further.

## Features

- Enter one short factual claim.
- Paste up to two evidence excerpts with publisher names and optional links **or** retrieve an encyclopedia article from Wikipedia.
- Detect a rough claim type (location, date, number, event/status, or general).
- Rank sentences with semantic similarity and fact-focused heuristics.
- Mark evidence **Compare**, **Review**, or **Skip**; send only appropriate sentences to the NLI classifier.
- Show original evidence wording, links, edit-date metadata where available, predicted relationship, and an explanation.
- Display a cautious summary if excerpts disagree or available evidence is insufficient.

## How it works

```text
User claim + evidence mode
        |
        v
Paste excerpts OR retrieve a Wikipedia article
        |
        v
Identify claim focus + split into source sentences
        |
        v
Rank candidates using embeddings and fact-focused rules
        |
        v
Evidence relevance: Compare / Review / Skip
        |
        v
NLI model: entailment / contradiction / neutral
        |
        v
Source-linked summary + visible review warnings
```

## Technology

| Tool | Role |
|---|---|
| Python | Application logic |
| Gradio | Interactive webpage |
| Hugging Face Transformers + PyTorch | NLI classification using `cross-encoder/nli-MiniLM2-L6-H768` |
| Sentence Transformers | Semantic similarity using `sentence-transformers/all-MiniLM-L6-v2` |
| spaCy (`en_core_web_sm`) | Sentence structure, grammatical subjects, named entities |
| Wikimedia API + Requests | Optional Wikipedia article retrieval |
| Pandas / NumPy | Evidence table and embeddings |

## Run in Google Colab (recommended)

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload **`TruthLens_AI_Final_Colab.ipynb`**.
3. Run the setup cell and follow any **Runtime → Restart session** instruction if prompted after installation.
4. Run the remaining cells in order. The first run downloads pretrained models.
5. Open the **last** Gradio link (not a previous experimental link).
6. Test `The Eiffel Tower is located in Berlin, Germany.` with **Wikipedia article** mode and topic `Eiffel Tower`.

Only the **final** interface is launched in this notebook. The lengthy research notebook in `notebooks/` records earlier experiments and is not required to run the final demo.

## Run locally

Use Python 3.11 or 3.12 if available; package combinations are known to change.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python app.py
```

Open the local URL printed by Gradio. A public temporary share link is used only when running `app.py` from Colab. Do **not** upload private sources to a public demo.

## Testing and results

- **Stage 1:** Three basic fictional claim/evidence examples matched their expected labels.
- **Stage 2:** On 12 *fictional teaching cases*, predicted labels matched **10/12** expectations. This is **not** a general accuracy benchmark.
- **Stages 3–9:** Added Wikipedia retrieval, multiple excerpts, source-family warnings, relevance filtering, sentence selection, and a Gradio interface.
- **Final demonstrated location test:** The app selected the Eiffel Tower's Paris location sentence and classified it as contradicting the Berlin claim. Off-topic height and visitor details were skipped.

Details and repeatable test steps: [`tests/MANUAL_TEST_PLAN.md`](tests/MANUAL_TEST_PLAN.md).

## Known limitations and ethics

- **Source authenticity:** Pasted publisher names and URLs are not verified. Wikipedia is not a second independent publisher.
- **Model error:** NLI can confidently mislabel missing evidence as contradiction; the original proposed-vs-completed test demonstrates this.
- **Heuristic filtering:** The relevance gate can exclude useful sentences or permit off-topic ones.
- **Bias and context:** The tool may miss context, time boundaries, and different definitions; human review remains essential.
- **Privacy:** Temporary public Gradio demos must not be used with private or sensitive material.
- **Transparency:** Conclusions are limited to relationships between text excerpts, never claims of verified truth.

## Future improvements

1. Retrieve evidence from **multiple independent primary and news sources**, with publication dates and provenance.
2. Evaluate on a larger human-reviewed set, including incorrect sources and breaking news.
3. Improve chronology and coreference handling; allow a user to flag wrong evidence selections.
4. Offer a deployable service with privacy controls and documented model versioning.

## Repository and presentation

- Main notebook: `TruthLens_AI_Final_Colab.ipynb`
- Standalone script: `app.py`
- Learning history: `notebooks/TruthLens_AI_Stages_1_to_9_Research_Log.ipynb`
- Slides: `presentation/TruthLens_AI_Final_Showcase.pptx`

**GitHub repository URL:** _Add your link here after uploading the project._

**Deployment:** A Colab Gradio share link is temporary and not a permanent deployment.
