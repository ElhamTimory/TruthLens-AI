# TruthLens AI

**AI-assisted claim review with transparent evidence and human judgment.**

TruthLens AI helps people examine specific factual claims against reference text, review the exact evidence behind NLP assessments, and understand what remains uncertain. It grew from an AI ethics investigation of misinformation and the importance of verifying information before publishing or sharing it.

![TruthLens AI Ethical Evidence Dashboard, fictional museum example](assets/truthlens_stage10_demo.webp)

## Project overview

**Problem:** AI-generated text and ordinary online misinformation can look credible even when incorrect. A confident model label does not establish the truth of a news claim.

**Solution:** TruthLens compares a claim with supplied evidence or an introductory Wikipedia article, selects relevant sentences, and provides a cautious assessment with an **Ethical Evidence Dashboard**. The user sees the supporting or contradicting excerpts, source limitations, and human fact-checking guidance.

**Motivation:** The project connects natural language processing to responsible AI: tools should help people evaluate information, not replace their responsibility to verify it.

## Features

- **Claim review:** Enter one factual claim.
- **Evidence sources:** Paste up to two source excerpts, or retrieve one Wikipedia article.
- **Fact-focused sentence selection:** Identify location, date, quantity, or event/status claims; use embeddings, spaCy and transparent rules to identify relevant text.
- **NLI text comparison:** Predict whether selected evidence entails, contradicts, or does not establish the claim.
- **Multi-source comparison:** Show when supplied excerpts disagree; source independence is not assumed.
- **Ethical Evidence Dashboard:** Explain source origin, conflicting information, limitations, and what a human should check next.
- **Transparency:** Display source URLs and available metadata dates, original evidence sentences, model labels, and review/skip decisions.

### Workflow

```text
User claim
   ↓
User-provided evidence OR Wikipedia article
   ↓
Sentence extraction + semantic ranking + claim-type focus
   ↓
Compare, review, or skip each relevant sentence
   ↓
MiniLM NLI text relationship prediction
   ↓
Evidence table + uncertainty + Ethical Evidence Dashboard
   ↓
Human verifies original sources before relying on the claim
```

## Technologies

| Technology | Purpose |
|---|---|
| Python | Application and data processing |
| Gradio | Interactive web interface |
| Hugging Face Transformers / PyTorch | `cross-encoder/nli-MiniLM2-L6-H768` model for NLI |
| Sentence Transformers | `sentence-transformers/all-MiniLM-L6-v2` embeddings |
| spaCy (`en_core_web_sm`) | Parsing and named entities |
| Requests / Wikimedia API | Optional Wikipedia retrieval |
| Pandas / NumPy | Evidence tables and numeric operations |

## Setup: Google Colab

1. Open `TruthLens_AI_Stage10_Colab.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Run the notebook cells in order. The setup cell installs dependencies and the first run downloads pretrained models.
3. If installation changes already-loaded packages, restart the Colab runtime and run the cells again.
4. Open the Gradio demo link produced by the final cell. The link is temporary and depends on the Colab session.

## Setup: local Python

The project was exercised in Google Colab. Local installation may depend on your operating system and compatible AI package versions.

```bash
python -m venv .venv
# On Windows: .venv\Scripts\activate
# On macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python app.py
```

Open the local URL printed by Gradio. The standalone app does not create a public share link by default; `TRUTHLENS_SHARE=true` enables sharing when deliberately configured. Public demos must not contain private information.

## Demonstration and evaluation

**Fictional conflicting-source test:**

- Claim: `The Riverside Museum is open on Mondays.`
- Source A (fictional museum website): `The Riverside Museum is open on Mondays from 10 a.m. to 4 p.m.`
- Source B (fictional town newsletter): `The Riverside Museum is closed on Mondays for maintenance.`
- Observed output: **Conflicting text evidence** with source-origin warnings and a human verification checklist.

**Wikipedia location test:**

- Claim: `The Eiffel Tower is located in Berlin, Germany.`
- Mode: `Wikipedia article`; topic: `Eiffel Tower`.
- Observed in Stage 9: the selected direct location excerpt identified **Paris, France**, contradicting the claim, while unrelated height/visitor details were skipped.

**Development test result:** The NLI system matched expected labels on **10 of 12 fictional teaching cases (83.3%)** in Stage 2. This is not validated real-world detection accuracy. Stage 10's dashboard logic passes **5 offline regression tests**.

Run the offline tests with:

```bash
python -m pip install pandas pytest
python -m pytest tests/test_dashboard.py -q
```

## Ethics and limitations

- **Not a truth detector:** NLI scores describe a predicted relationship between texts, not a probability that an article is factual.
- **No source authentication:** Pasted URLs, publisher names, and source independence are not verified. Wikipedia is one community-edited source family.
- **Model errors:** Incorrect predictions can receive high model scores; the project observed errors involving unrelated subjects and plans versus completed events.
- **Selection errors:** A relevance filter may miss useful sentences or select weak evidence.
- **Dates and context:** A last-edit timestamp is not an event or publication date.
- **Human accountability:** The reader or publisher must verify primary sources before sharing or relying on conclusions.
- **Privacy:** Public Gradio links are inappropriate for personal or sensitive information.

## 2027+ research direction

As generative text, synthetic audio, images, and coordinated AI narratives become easier to produce, provenance and explainable verification become increasingly important. The current implementation is **text-based**. Longer-term research possibilities include multiple independent primary sources, C2PA provenance checks for media, multilingual support, and evaluation on human-reviewed claims. These are future research directions, not features of this release.

Research background:

- [NIST: Reducing Risks Posed by Synthetic Content](https://www.nist.gov/publications/reducing-risks-posed-synthetic-content-overview-technical-approaches-digital-content)
- [C2PA Content Credentials explainer](https://spec.c2pa.org/specifications/specifications/2.4/explainer/Explainer.html)
- [Microsoft Responsible AI principles](https://www.microsoft.com/en-us/ai/principles-and-approach/)

## Project files

```text
TruthLens_AI_Final_Submission/
├── app.py
├── TruthLens_AI_Stage10_Colab.ipynb
├── requirements.txt
├── README.md
├── .gitignore
├── assets/
│   └── truthlens_stage10_demo.webp
├── docs/
│   ├── ETHICAL_DESIGN.md
│   └── TEST_RESULTS.md
├── tests/
│   └── test_dashboard.py
└── presentation/
    └── TruthLens_AI_Final_Showcase.pptx
```

The repository source code, notebook, dashboard screenshot, automated tests, and presentation are included together in this release. A temporary Gradio URL is not a permanent deployment.
 
