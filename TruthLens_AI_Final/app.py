"""TruthLens AI | Stage 10 Ethical Evidence Review.

A learning-focused NLP application that compares claims with supplied excerpts or
Wikipedia article text. It does not establish factual truth, authenticate
sources, detect all AI-generated misinformation, or replace human fact-checking.

Setup:
    python -m pip install -r requirements.txt
    python -m spacy download en_core_web_sm
    python app.py

On a local computer the default link is private (localhost). Use the
TRUTHLENS_SHARE=true environment variable only if a public temporary demo is
intended, with non-sensitive test data.
"""


# Import the packages we need for our NLP model.
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Name of the pretrained model on Hugging Face.
MODEL_NAME = "cross-encoder/nli-MiniLM2-L6-H768"

# Select the GPU if Colab offers one; otherwise use the CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Download the tokenizer and the pretrained NLI classification model.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

# Move the model to the chosen device and turn on evaluation mode.
model.to(device)
model.eval()

print("AI model loaded successfully!")
print("Running on:", device)
print("Model categories:", model.config.id2label)

# Import the two NLP libraries and NumPy for the similarity calculation.
import numpy as np
import spacy
from sentence_transformers import SentenceTransformer

# The encoder creates a numerical vector for each text.
SEMANTIC_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
semantic_encoder = SentenceTransformer(SEMANTIC_MODEL_NAME, device=str(device))

# This model is trained to recognize English syntax and sentence subjects.
syntax_nlp = spacy.load("en_core_web_sm")

print("Semantic similarity model loaded:", SEMANTIC_MODEL_NAME)
print("spaCy parser loaded: en_core_web_sm")
print("GPU available:", torch.cuda.is_available())

# Compare a claim and an excerpt
def compare_claim_to_evidence(claim, evidence):
    """Compare one factual claim against a supplied reference excerpt."""

    # Make sure both input fields contain text.
    if not claim.strip() or not evidence.strip():
        raise ValueError("Both a claim and an evidence excerpt are required.")

    # Convert the reference excerpt and claim into model input tokens.
    # The evidence is the 'premise'; the claim is the 'hypothesis'.
    encoded = tokenizer(
        evidence,
        claim,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )
    encoded = {name: value.to(device) for name, value in encoded.items()}

    # Predict the relationship without updating the model's parameters.
    with torch.no_grad():
        prediction = model(**encoded).logits[0]

    # Convert raw classification values to scores for each category.
    probabilities = torch.softmax(prediction, dim=-1).cpu().tolist()
    scores = {
        model.config.id2label[i].lower(): float(score)
        for i, score in enumerate(probabilities)
    }

    # Choose the category with the largest model score.
    best_category = max(scores, key=scores.get)

    # Translate model terminology into language for the user.
    explanations = {
        "entailment": "Supported by the supplied excerpt",
        "contradiction": "Contradicted by the supplied excerpt",
        "neutral": "Not established by the supplied excerpt",
    }

    return {
        "category": best_category,
        "assessment": explanations.get(best_category, best_category),
        "scores": scores,
        "note": "This compares text only; it does not verify the source or prove truth.",
    }

# Retrieve Wikipedia excerpts
# Standard Python helpers and an HTTP client for Wikimedia.
import re
import requests
from html import unescape

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

# Wikimedia API requests include a descriptive User-Agent for this educational demo.
WIKI_HEADERS = {
    "User-Agent": "TruthLensAI-StudentDemo/0.3 (https://colab.research.google.com/; educational project)",
    "Accept": "application/json",
}


def wiki_api_call(parameters):
    '''Request Wikimedia API data, raising a clear error if retrieval fails.'''
    params = {"format": "json", "formatversion": "2", **parameters}
    try:
        response = requests.get(
            WIKIPEDIA_API, params=params, headers=WIKI_HEADERS, timeout=15
        )
        response.raise_for_status()  # Do not treat an HTTP error as evidence.
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(
            "Could not retrieve information from Wikipedia. "
            "Check Colab's internet connection and retry. "
            f"Technical detail: {exc}"
        ) from exc

    if "error" in data:
        raise RuntimeError(f"Wikipedia returned an API error: {data['error']}")
    return data


def search_wikipedia(topic, limit=5):
    '''Find candidate Wikipedia articles about a topic, not a truth verdict.'''
    if not topic.strip():
        raise ValueError("Enter a search topic such as 'Eiffel Tower'.")

    payload = wiki_api_call({
        "action": "query",
        "list": "search",
        "srsearch": topic.strip(),
        "srlimit": min(max(int(limit), 1), 5),
        "srnamespace": 0,  # Encyclopedia articles, not discussion pages.
    })
    return [
        {"title": item["title"], "pageid": item["pageid"]}
        for item in payload.get("query", {}).get("search", [])
    ]


def get_wikipedia_page(title):
    '''Retrieve a plain-text article introduction, URL, and edit timestamp.'''
    payload = wiki_api_call({
        "action": "query",
        "prop": "extracts|info|revisions",
        "titles": title,
        "redirects": 1,
        "exintro": 1,          # Intro only, not the full long article.
        "explaintext": 1,      # Plain text, not raw HTML.
        "inprop": "url",     # Include the exact page URL in the API response.
        "rvprop": "timestamp", # Last revision timestamp, NOT publication date.
        "rvlimit": 1,
    })

    pages = payload.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        raise ValueError("No encyclopedia page was returned for that title.")

    page = pages[0]
    revisions = page.get("revisions", [])
    return {
        "title": page.get("title", title),
        "url": page.get("fullurl", ""),
        "last_edited": revisions[0].get("timestamp") if revisions else None,
        "excerpt": unescape(page.get("extract", "")).strip(),
        "source_type": "Community-edited encyclopedia",
    }

print("Wikipedia retrieval functions are ready.")

# Track source families
from urllib.parse import urlparse
from collections import Counter
import pandas as pd

def publisher_group(source):
    """Group related pages by source family for a duplication warning."""
    # The caller may provide a group like 'Wikipedia' for all wiki pages.
    explicit_group = source.get("source_group", "").strip()
    if explicit_group:
        return explicit_group.lower()

    # Otherwise use the website domain when a URL is available.
    url = source.get("url", "").strip()
    hostname = urlparse(url).hostname if url else None
    if hostname:
        return hostname.lower().removeprefix("www.")

    # A publisher name is only a fallback; it isn't proof of independence.
    return source.get("publisher", "Unknown publisher").strip().lower()

def summarize_evidence_categories(categories):
    """Summarize evidence relationships, not factual truth."""
    labels = set(categories)
    if "entailment" in labels and "contradiction" in labels:
        return "MIXED: Supplied excerpts support and contradict the claim."
    if "contradiction" in labels:
        return "CONTRADICTED by at least one excerpt; check the original source."
    if "entailment" in labels:
        return "SUPPORTED by at least one excerpt; fact-checking is still required."
    return "INSUFFICIENT: No supplied excerpt establishes the claim."

# Detect evidence relevance
import re

# The original Stage 6 filtering thresholds are teaching heuristics,
# not validated cutoffs or guarantees of factual accuracy.
LOW_SIMILARITY = 0.38
AUTO_COMPARE_SIMILARITY = 0.50

def extract_main_subject(text):
    '''Try to find the grammatical subject of the first sentence.

    Returns a phrase, its grammatical head word, and a flag for success.
    This is a helper, NOT an independent fact-checker.
    '''
    doc = syntax_nlp(text.strip())
    if not doc:
        return {"phrase": "", "head": "", "found": False}

    first_sentence = next(iter(doc.sents), doc)
    subject = next(
        (token for token in first_sentence
         if token.dep_ in ("nsubj", "nsubjpass", "csubj")),
        None,
    )
    if subject is None:
        return {"phrase": "", "head": "", "found": False}

    # A noun chunk often includes modifiers such as "Riverside Museum".
    chunk = next((chunk for chunk in doc.noun_chunks if chunk.root == subject), None)
    phrase = chunk.text if chunk else subject.text
    return {
        "phrase": phrase,
        "head": subject.lemma_.lower(),
        "found": True,
    }

def has_phrase(text, phrase):
    '''Check if a subject phrase occurs as consecutive words (case-insensitive).'''
    if not phrase.strip():
        return False
    phrase_words = re.findall(r"[a-z0-9]+", phrase.lower())
    # Drop leading articles so that 'the Eiffel Tower' matches 'Eiffel Tower'.
    while phrase_words and phrase_words[0] in {"the", "a", "an"}:
        phrase_words.pop(0)
    if not phrase_words:
        return False
    text_words = re.findall(r"[a-z0-9]+", text.lower())
    size = len(phrase_words)
    return any(text_words[i:i + size] == phrase_words
               for i in range(len(text_words) - size + 1))

def automatic_gate(claim, excerpt, similarity, claim_subject=None):
    '''Decide what to do with evidence; never declare a fact true or false.

    similarity is the output of a separate embedding model.
    '''
    if not claim.strip() or not excerpt.strip():
        return {"gate": "Skip", "reason": "Empty claim or excerpt"}

    claim_info = claim_subject or extract_main_subject(claim)
    evidence_info = extract_main_subject(excerpt)
    shared_subject_phrase = has_phrase(excerpt, claim_info["phrase"])
    same_subject_head = (
        claim_info["found"] and evidence_info["found"]
        and claim_info["head"] == evidence_info["head"]
    )

    if similarity < LOW_SIMILARITY:
        gate = "Skip"
        reason = "Low semantic similarity to the claim"
    elif not claim_info["found"] or not evidence_info["found"]:
        gate = "Review"
        reason = "Unable to identify both sentence subjects reliably"
    elif same_subject_head and similarity >= AUTO_COMPARE_SIMILARITY:
        # Compare full subject phrases when possible, not just a shared noun like 'museum'.
        # If the claim's named subject is absent from the excerpt, be cautious.
        if shared_subject_phrase or len(claim_info["phrase"].split()) <= 1:
            gate = "Compare"
            reason = "Similar topic and matching grammatical subject"
        else:
            gate = "Review"
            reason = "Subject head matches, but exact subject phrase is not present"
    elif same_subject_head:
        gate = "Review"
        reason = "Matching subject, but semantic similarity is borderline"
    elif shared_subject_phrase:
        gate = "Review"
        reason = "Claim subject is mentioned, but excerpt centers on a different subject"
    else:
        gate = "Skip"
        reason = "Different subjects and claim subject is not mentioned"

    return {
        "gate": gate,
        "reason": reason,
        "evidence_subject": evidence_info["phrase"],
        "claim_subject": claim_info["phrase"],
    }

# Identify the factual question
# Stage 9: Transparent, testable helpers for specific factual questions.
import re

# A few words that help us recognize the exact kind of fact in a claim.
_EVENT_WORDS = ("open", "closed", "close", "canceled", "cancelled", "approved",
                "announced", "launched", "finished", "completed", "built",
                "held", "scheduled", "happened", "occurred", "proposed", "plans")
_PLAN_WORDS = ("plan", "planned", "proposal", "proposed", "hopes to", "will build", "next year")
_DONE_WORDS = ("finished", "completed", "has built", "have built", "is complete", "already built")
_LOCATION_DISTRACTORS = ("replica", "replicas", "most visited", "visitor", "tourist",
                         "tallest", "highest", "largest", "photograph", "film", "engraved", "inspired")
_NUMBER_TOPICS = {
    "height": ("height", "high", "tall", "metres", "meters", "feet"),
    "price": ("cost", "price", "admission", "fee", "ticket", "dollars"),
    "population": ("population", "residents", "inhabitants"),
    "budget": ("budget", "funding", "allocated", "spending", "approved"),
    "attendance": ("attendance", "visitors", "attendees", "people attended"),
}


def claim_fact_type(claim):
    """Estimate what information a claim asks us to verify."""
    text = claim.lower().strip()
    if re.search(r"\b(located|situated|based|lies|stands)\b", text) or re.search(
        r"\b(?:is|was|are|were)\s+(?:currently\s+)?(?:in|at|near)\b", text
    ) or re.search(r"\bwhere\s+(?:is|was|are|were)\b", text):
        return "location"
    # Currency and numerical attributes take precedence over generic 'approved' verbs.
    if (re.search(r"\$|\b\d+(?:\.\d+)?\s*(?:million|billion|percent|%|meters|metres|feet)\b", text)
            or any(word in text for word in ("how much", "how many", "costs", "budget", "population", "height"))):
        return "number"
    if (re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
            or any(word in text for word in ("on april", "on may", "on june", "on july", "on january",
                                               "on february", "on march", "on august", "on september",
                                               "on october", "on november", "on december", "date of"))):
        return "date"
    if any(re.search(r"\b" + re.escape(word) + r"\b", text) for word in _EVENT_WORDS):
        return "event/status"
    return "general"


def complete_source_sentences(passage, max_chars=25000, max_sentences=100):
    """Split on *sentence-ending punctuation* instead of spaCy's raw boundaries.

    A Wikipedia pronunciation note (e.g. 'Tour Eiffel [..]') fooled the Stage 7
    sentence parser. The sentence containing '... in Paris, France.' was cut in
    half. This more conservative splitter keeps the full sentence intact.
    Whitespace is normalized; the wording and factual claims are not rewritten.
    The rule is imperfect around abbreviations and quotations, so review output.
    """
    if not isinstance(passage, str) or not passage.strip():
        return []
    cleaned = re.sub(r"\s+", " ", passage[:max_chars]).strip()
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z"“(])', cleaned)
    results = []
    for part in parts:
        piece = part.strip()
        if len(re.findall(r"\b\w+\b", piece)) >= 4 and piece not in results:
            results.append(piece)
        if len(results) >= max_sentences:
            break
    return results


def _has_place_entity(text):
    """spaCy can find place names; that alone does *not* establish location."""
    return any(entity.label_ in {"GPE", "LOC", "FAC"} for entity in syntax_nlp(text).ents)


def _number_aspect(text):
    """A rough check to avoid comparing visitor totals with a height claim."""
    lower = text.lower()
    for aspect, expressions in _NUMBER_TOPICS.items():
        if any(exp in lower for exp in expressions):
            return aspect
    return None


def _plan_vs_complete(claim, sentence):
    """Known NLI weakness: a plan doesn't prove whether something is completed."""
    claim_text, evidence_text = claim.lower(), sentence.lower()
    claim_done = any(term in claim_text for term in _DONE_WORDS)
    claim_planned = any(term in claim_text for term in _PLAN_WORDS)
    evidence_done = any(term in evidence_text for term in _DONE_WORDS)
    evidence_planned = any(term in evidence_text for term in _PLAN_WORDS)
    return (claim_done and evidence_planned) or (claim_planned and evidence_done)


def fact_focus_match(claim, sentence, fact_type=None):
    """Mark a sentence as Direct, Ambiguous or Off-topic for this *specific fact*.

    A Direct label only authorizes a text relationship check using NLI.
    It does NOT mean that the sentence or publisher is accurate.
    """
    fact_type = fact_type or claim_fact_type(claim)
    claim_subject = extract_main_subject(claim)
    subject_present = has_phrase(sentence, claim_subject["phrase"])
    lower = sentence.lower()

    # No explicit reference to the claim subject: do not auto-compare.
    # This can miss coreference ('it', 'the structure'); err on the cautious side.
    if not subject_present:
        return "Off-topic", "Claim subject is not explicitly named in the sentence"

    if fact_type == "location":
        if any(term in lower for term in _LOCATION_DISTRACTORS):
            return "Off-topic", "Mentions the place in a different context (e.g., height or replicas)"
        if not _has_place_entity(sentence):
            return "Ambiguous", "No recognizable named place stated as location evidence"
        # These expressions say where the subject is, not merely where someone visited it.
        relation = (re.search(r"\b(?:located|situated|stands|lies|based)\b.{0,65}\b(?:in|at|on|near)\b", lower)
                    or re.search(r"\b(?:is|are|was|were)\s+(?:in|at|on|near)\b", lower)
                    or re.search(r"\b(?:is|was|are|were)\s+(?:a|an)\b.{0,145}\b(?:in|at|on)\b", lower))
        if relation:
            return "Direct", "Sentence names the subject and states a geographic relationship"
        return "Ambiguous", "Mentions a place but does not clearly state the subject's location"

    if fact_type == "date":
        dates = [e for e in syntax_nlp(sentence).ents if e.label_ in {"DATE", "TIME"}]
        if dates and any(w in lower for w in _EVENT_WORDS):
            return "Direct", "Sentence names the subject and an event date/time"
        return "Ambiguous", "Date or matching event context is missing"

    if fact_type == "number":
        has_amount = bool(re.search(r"\b\d[\d,.]*\b|\$", sentence))
        claim_aspect, evidence_aspect = _number_aspect(claim), _number_aspect(sentence)
        if has_amount and (not claim_aspect or claim_aspect == evidence_aspect):
            return "Direct", "Sentence addresses the relevant numeric attribute"
        if claim_aspect and evidence_aspect and claim_aspect != evidence_aspect:
            return "Off-topic", "Sentence gives a different numeric attribute"
        return "Ambiguous", "No clear amount for the requested numeric attribute"

    if fact_type == "event/status":
        if _plan_vs_complete(claim, sentence):
            return "Ambiguous", "A plan/proposal does not establish a completed action"
        if any(w in lower for w in _EVENT_WORDS):
            return "Direct", "Sentence names the subject and discusses an event or status"
        return "Ambiguous", "Sentence does not state a corresponding event or status"

    return "Direct", "General statement with the claim subject explicitly mentioned"

print("Stage 9: claim-focus and complete-sentence helpers are ready.")

# Rank, select, and compare evidence
# Stage 9: Combine evidence selection, relevance review, and the original NLI model.
from collections import Counter
import numpy as np
import pandas as pd


def rank_evidence_stage9(claim, passage, max_sentences=100):
    """Rank source sentences without changing their factual wording."""
    sentences = complete_source_sentences(passage, max_sentences=max_sentences)
    if not sentences:
        return []
    # Sentence embeddings estimate similarity of meaning; not factual accuracy.
    vectors = semantic_encoder.encode(
        [claim] + sentences, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    similarities = np.dot(vectors[1:], vectors[0])
    subject = extract_main_subject(claim)
    focus = claim_fact_type(claim)
    candidates = []
    for number, (sentence, sim) in enumerate(zip(sentences, similarities), 1):
        fact_match, fact_reason = fact_focus_match(claim, sentence, focus)
        subject_present = has_phrase(sentence, subject["phrase"])
        # The bonuses are transparent *ranking heuristics*, not model probabilities.
        bonus = {"Direct": 0.36, "Ambiguous": 0.02, "Off-topic": -0.25}[fact_match]
        score = float(sim) + bonus + (0.12 if subject_present else 0)
        candidates.append({
            "sentence_number": number, "sentence": sentence,
            "semantic_similarity": float(sim), "subject_mentioned": subject_present,
            "fact_type": focus, "fact_match": fact_match, "fact_reason": fact_reason,
            "selection_score": round(score, 3),
        })
    return sorted(candidates, key=lambda r: (-r["selection_score"], r["sentence_number"]))


def review_sentences_by_source_stage9(claim, sources, top_per_source=3, show=True):
    """Return the same format as Stage 7, plus details about the fact being checked.

    The familiar Stage 8 Gradio code can use this function without restructuring
    the rest of the application. Sources remain unverified until checked by a person.
    """
    if not claim.strip():
        raise ValueError("Enter one factual claim.")
    top_per_source = max(1, min(int(top_per_source), 5))
    rows = []
    for source_num, src in enumerate(sources, 1):
        candidates = rank_evidence_stage9(claim, src.get("excerpt", ""))
        for item in candidates[:top_per_source]:
            evidence = item["sentence"]
            similarity = item["semantic_similarity"]
            fact_match = item["fact_match"]
            gate_decision = automatic_gate(claim, evidence, similarity)
            gate = gate_decision["gate"]
            reason = item["fact_reason"]

            # A sentence about something else must not be treated as contradiction.
            if fact_match == "Off-topic":
                gate, reason = "Skip", "Off-topic for this claim: " + reason
            elif fact_match == "Ambiguous":
                # Even a high NLI score is not enough if the sentence does not
                # directly answer the location/date/number/event question.
                gate = "Review" if item["subject_mentioned"] else "Skip"
                reason = "Fact focus unclear: " + reason
            elif gate == "Skip":
                # Directly useful sentence, but weak embedding or parsing signal:
                # show it to a person instead of discarding potentially key evidence.
                gate = "Review" if item["subject_mentioned"] else "Skip"
                reason = "Direct fact cue, but relevance model disagreed: " + gate_decision["reason"]
            elif gate == "Review":
                # Allow direct comparison only for a strong, explicit location sentence.
                # Never force certainty for chronology, dates, or other unclear details.
                location_statement = (item["fact_type"] == "location"
                                      and item["subject_mentioned"]
                                      and similarity >= 0.38
                                      and not any(w in evidence.lower() for w in _LOCATION_DISTRACTORS))
                if location_statement:
                    gate = "Compare"
                    reason = "Direct geographic statement; subject explicitly named (parser override)"
                else:
                    reason = "Relevant fact but automatic gate requests review: " + gate_decision["reason"]
            else:
                reason = "Specific fact matched; " + gate_decision["reason"]

            predicted = "Not assessed"
            score = None
            suggestion_only = False
            if gate == "Compare":
                outcome = compare_claim_to_evidence(claim, evidence)
                predicted = outcome["category"]
                score = round(outcome["scores"][predicted], 3)
            elif gate == "Review" and item["subject_mentioned"] and similarity >= 0.60:
                # A provisional NLI result may help reviewers; it is NOT in the verdict.
                outcome = compare_claim_to_evidence(claim, evidence)
                predicted = outcome["category"]
                score = round(outcome["scores"][predicted], 3)
                suggestion_only = True

            rows.append({
                "source_number": source_num,
                "publisher": src.get("publisher", "Unknown"),
                "source_group": publisher_group(src),
                "url": src.get("url", ""),
                "date_kind": src.get("date_kind", "Not provided"),
                "date": src.get("date", "Not provided"),
                "sentence_number": item["sentence_number"],
                "sentence": evidence,
                "similarity": round(similarity, 3),
                "subject_mentioned": item["subject_mentioned"],
                "selection_score": item["selection_score"],
                "fact_type": item["fact_type"],
                "fact_match": item["fact_match"],
                "gate": gate,
                "reason": reason,
                "NLI_result": predicted,
                "NLI_model_score": score,
                "suggestion_only": suggestion_only,
            })

    table = pd.DataFrame(rows)
    if show:
        if table.empty:
            print("No relevant evidence extracted; no truth assessment is possible.")
        else:
            display(table[["publisher", "sentence", "fact_type", "fact_match",
                           "gate", "reason", "NLI_result", "NLI_model_score"]])
            assessed = table[table["gate"] == "Compare"]
            print("\nDetected claim focus:", claim_fact_type(claim))
            print("Auto-compared:", len(assessed), "| Human review:",
                  sum(table["gate"] == "Review"), "| Skipped:", sum(table["gate"] == "Skip"))
            print("Text relation summary:", summarize_evidence_categories(assessed["NLI_result"]))
            print("Warning: The NLI score is NOT a measure of source credibility or truth.")
    return table

print("Stage 9 fact-focused evidence ranking and cautious review are ready.")

# Format the Gradio results
# Stage 8: Web-app data preparation and cautious result formatting.
import pandas as pd
import html
from collections import Counter

# These columns make the evidence and the model's limitations visible.
STAGE8_COLUMNS = [
    "Publisher", "Source URL", "Date / date type", "Selected evidence sentence",
    "Claim focus", "Fact match", "Relevance decision", "Reason", "NLI text relationship",
    "NLI label score (not truth probability)", "Human review required"
]


def stage8_empty_table():
    """Always return a dataframe with the same columns for Gradio."""
    return pd.DataFrame(columns=STAGE8_COLUMNS)


def stage8_prepare_table(stage7_table):
    """Convert Stage 7's detailed results into reader-friendly columns."""
    if stage7_table is None or stage7_table.empty:
        return stage8_empty_table()

    rows = []
    for _, item in stage7_table.iterrows():
        gate = item["gate"]
        nli_label = item["NLI_result"]
        is_provisional = bool(item["suggestion_only"])
        if nli_label == "Not assessed":
            relationship = "Not assessed"
        else:
            relationship = str(nli_label).title()
            if is_provisional:
                relationship += " (suggestion only)"
        score = item["NLI_model_score"]
        score_str = "" if pd.isna(score) else f"{float(score):.3f}"
        date_kind = str(item.get("date_kind", "Not provided"))
        date_value = str(item.get("date", "Not provided"))
        rows.append({
            "Publisher": str(item["publisher"]),
            "Source URL": str(item["url"]),
            "Date / date type": f"{date_kind}: {date_value}",
            "Selected evidence sentence": str(item["sentence"]),
            "Claim focus": str(item.get("fact_type", "General")),
            "Fact match": str(item.get("fact_match", "Not tested")),
            "Relevance decision": str(gate),
            "Reason": str(item["reason"]),
            "NLI text relationship": relationship,
            "NLI label score (not truth probability)": score_str,
            "Human review required": "Yes" if gate == "Review" else "No",
        })
    return pd.DataFrame(rows, columns=STAGE8_COLUMNS)


def truthlens_stage8_review(claim, mode, wiki_topic,
                            publisher1, url1, evidence1,
                            publisher2, url2, evidence2):
    """Evaluate a claim against reference text and return summary + evidence table.

    IMPORTANT: NLI predicts relations between texts, not the truth of news.
    """
    claim = (claim or "").strip()
    if not claim:
        return "**Please enter a claim first.**", stage8_empty_table()
    if len(claim) > 2000:
        return "**Claim is too long.** Use one short, checkable factual statement.", stage8_empty_table()

    try:
        sources = []
        source_note = ""
        if mode == "Wikipedia article":
            # User supplies a TITLE/TOPIC; we do not pretend to search news.
            topic = (wiki_topic or "").strip()
            if not topic:
                return "**Enter a Wikipedia article topic or title.**", stage8_empty_table()
            candidates = search_wikipedia(topic, limit=3)
            if not candidates:
                return "**No Wikipedia article was found.** Try a more precise title.", stage8_empty_table()
            # Be transparent about which search result the program selected.
            chosen = candidates[0]["title"]
            page = get_wikipedia_page(chosen)
            if not page.get("excerpt"):
                return "**The selected Wikipedia article has no text excerpt.**", stage8_empty_table()
            sources.append({
                "publisher": "Wikipedia: " + page["title"],
                "source_group": "Wikipedia",
                "url": page["url"],
                "date_kind": "Last Wikipedia edit (NOT publication date)",
                "date": page["last_edited"] or "Not provided",
                "excerpt": page["excerpt"][:18000],
            })
            source_note = (
                "**Retrieved article:** " + html.escape(page["title"]) + "\n\n"
                "**Reminder:** Wikipedia is community-edited, and this is only one "
                "source family. Follow its citations to original records.\n\n"
            )
        else:
            # Only work with evidence the user actually enters.
            manual_inputs = [
                (publisher1, url1, evidence1),
                (publisher2, url2, evidence2),
            ]
            for number, (publisher, url, excerpt) in enumerate(manual_inputs, start=1):
                excerpt = (excerpt or "").strip()
                if not excerpt:
                    continue
                sources.append({
                    "publisher": (publisher or "").strip() or f"User-provided source {number}",
                    "url": (url or "").strip(),
                    "date_kind": "Not provided by user",
                    "date": "Not provided",
                    "excerpt": excerpt[:18000],
                })
            source_note = ("**Evidence origin:** Pasted by the user; links and "
                           "publisher names were **not** authenticated.\n\n")
            if not sources:
                return "**Paste at least one evidence excerpt.**", stage8_empty_table()

        # Use the latest Stage 9 fact-focused sentence-ranking and NLI pipeline.
        stage7_table = review_sentences_by_source_stage9(
            claim, sources, top_per_source=3, show=False
        )
        display_table = stage8_prepare_table(stage7_table)
        if stage7_table.empty:
            return (source_note + "**Insufficient evidence:** No usable sentences were "
                    "selected. Do not treat this as proof that the claim is false."), display_table

        compared = stage7_table[stage7_table["gate"] == "Compare"]
        reviews = stage7_table[stage7_table["gate"] == "Review"]
        skipped = stage7_table[stage7_table["gate"] == "Skip"]
        counts = Counter(compared["NLI_result"])
        if counts.get("entailment") and counts.get("contradiction"):
            conclusion = "**Mixed automatic text comparisons:** both support and contradiction were predicted."
        elif counts.get("contradiction"):
            conclusion = "**Contradicted by a compared excerpt:** verify the exact sentence and source."
        elif counts.get("entailment"):
            conclusion = "**Supported by a compared excerpt:** independent fact-checking is still needed."
        else:
            conclusion = "**Insufficient automatically comparable evidence.**"

        # Different pages on the same domain are not independent corroboration.
        families = len(set(stage7_table["source_group"]))
        review_msg = ("**Human review:** " + str(len(reviews)) +
                      " sentence(s) require manual attention. Provisional suggestions "
                      "were excluded from the summary.\n\n") if len(reviews) else ""
        summary = (
            source_note + (f"**Detected claim focus:** {claim_fact_type(claim)}\n\n" if "claim_fact_type" in globals() else "") + conclusion + "\n\n" + review_msg +
            f"**Selected sentences:** {len(compared)} auto-compared; "
            f"{len(reviews)} need review; {len(skipped)} skipped.\n\n"
            f"**Source families shown:** {families} (not verified independence).\n\n"
            "**Caution:** Scores in the table are NLI label scores, NOT probabilities "
            "that news is true or false. The app does not authenticate sources."
        )
        return summary, display_table
    except (ValueError, RuntimeError, KeyError, requests.RequestException) as exc:
        # Network failures or missing evidence do not imply that a claim is false.
        return ("**Could not complete evidence review.** " +
                html.escape(str(exc)) +
                "\n\nNo truth assessment was made."), stage8_empty_table()

print("Stage 8 processing functions are ready.")

# Stage 10: Ethical evidence dashboard
# This code reads the Stage 9 table instead of asking another AI to invent explanations.
# The result is an evidence-assessment aid, NOT a true/false fact-checking service.

import html
from urllib.parse import urlparse


def _safe_text(value, limit=300):
    """Normalize displayed text and escape HTML; keep source wording unchanged."""
    raw = ' '.join(str(value or '').split())[:limit]
    # Escape formatting characters that could interrupt Markdown emphasis/links.
    raw = raw.replace('\\', '\\\\').replace('`', '\\`')
    return html.escape(raw, quote=True)


def _human_verification_steps(focus):
    """Give simple, specific research actions, not a manufactured truth verdict."""
    by_focus = {
        'location': [
            'Check an official map, geographic registry, or the place’s own website.',
            'Confirm that the evidence describes the same place, not a replica or related landmark.',
        ],
        'date': [
            'Find the original dated announcement or event record.',
            'Separate the event date from the publication date and any last-edit timestamp.',
        ],
        'number': [
            'Locate the original dataset, financial record, or official measurement.',
            'Check units, time period, definitions, and whether the figures were updated.',
        ],
        'event/status': [
            'Check whether the source reports a plan, a prediction, or an event that already happened.',
            'Confirm the latest status from primary records or direct statements.',
        ],
        'general': [
            'Find the original source or supporting record for the specific claim.',
            'Check whether independent, current sources describe the same fact.',
        ],
    }
    return by_focus.get(focus, by_focus['general']) + [
        'Open the original link and read the surrounding context, not only the selected excerpt.',
        'Do not publish or share the claim as verified when sources disagree or evidence is missing.',
    ]


def build_ethical_dashboard(claim, mode, evidence_table):
    """Convert a visible evidence table into a transparent, human-reviewable summary.

    Important: each prediction is a model text relationship, and source identity,
    independence, and factual correctness are NOT authenticated here.
    """
    focus = claim_fact_type(claim) if (claim or '').strip() else 'general'
    wiki = mode == 'Wikipedia article'
    if evidence_table is None or evidence_table.empty:
        rows = []
    else:
        rows = evidence_table.to_dict(orient='records')

    compared = [r for r in rows if r.get('Relevance decision') == 'Compare']
    reviews = [r for r in rows if r.get('Relevance decision') == 'Review']
    skipped = [r for r in rows if r.get('Relevance decision') == 'Skip']
    labels = {str(r.get('NLI text relationship', '')).lower().strip() for r in compared}

    if 'entailment' in labels and 'contradiction' in labels:
        result = 'Conflicting text evidence'
        explanation = 'Selected excerpts gave both supporting and contradicting model predictions. Do not choose a winner based on the scores.'
    elif 'contradiction' in labels:
        result = 'Contradicted by selected text'
        explanation = 'At least one selected excerpt conflicts with the claim according to the NLP model. Check the source before drawing a factual conclusion.'
    elif 'entailment' in labels:
        result = 'Supported by selected text'
        explanation = 'At least one selected excerpt supports the claim according to the NLP model. Independent source verification is still needed.'
    else:
        result = 'Insufficient automatically comparable evidence'
        explanation = 'The selected excerpts did not establish the claim. Lack of evidence is not proof that a claim is false.'

    if wiki:
        provenance = (
            'Wikipedia article retrieved by this notebook. Only **one community-edited source family** was used. '
            'Read the cited primary sources. A last-edit date is **not** a publication date.'
        )
    else:
        provenance = (
            'Excerpts and publisher names were **entered by the user**. Publisher identities and URLs are not authenticated, '
            'even if a URL is present. Two labels or domains do **not** prove independent reporting.'
        )

    # Publisher URLs are evidence pointers, not trustworthiness guarantees.
    source_records = {(str(r.get('Publisher', '')), str(r.get('Source URL', '')), str(r.get('Date / date type', ''))) for r in rows}
    sources_display = []
    for publisher, url, date_info in sorted(source_records):
        source_name = _safe_text(publisher or 'Unnamed source', 120)
        if url.strip():
            parsed = urlparse(url.strip())
            scheme_ok = parsed.scheme in {'http', 'https'} and bool(parsed.netloc)
            url_note = f'URL supplied: `{_safe_text(url, 180)}` (not authenticated)' if scheme_ok else 'URL supplied but not a valid HTTP(S) link'
        else:
            url_note = 'No URL supplied'
        sources_display.append(f'- **{source_name}**: {url_note}. Date information: {_safe_text(date_info, 140)}.')

    examples = []
    for r in compared[:3]:
        label = str(r.get('NLI text relationship', 'Not assessed')).strip()
        sentence = _safe_text(r.get('Selected evidence sentence', ''), 260)
        publisher = _safe_text(r.get('Publisher', 'Source'), 80)
        examples.append(f'- **{label}** from {publisher}: “{sentence}”')
    if not examples:
        examples = ['- No evidence sentence received an automatic supporting or contradicting comparison.']

    flags = []
    if wiki:
        flags.append('One encyclopedia source family cannot establish independent corroboration.')
    else:
        flags.append('Pasted text and claimed publishers may be inaccurate, incomplete, or impersonated.')
    if reviews:
        flags.append(f'{len(reviews)} sentence(s) require human review and were excluded from automatic conclusions.')
    if skipped:
        flags.append(f'{len(skipped)} sentence(s) were skipped; useful evidence can be missed by the filter.')
    if not compared:
        flags.append('No automatically comparable evidence was available.')
    if compared:
        flags.append('NLI label scores can be high even when the model prediction is wrong.')
    flags.append('Do not use this dashboard as a substitute for original reporting or professional verification.')

    steps = _human_verification_steps(focus)
    lines = [
        '## Ethical evidence dashboard',
        f'**Text-evidence assessment:** {result}',
        explanation,
        f'**Claim focus:** `{_safe_text(focus, 40)}`  |  **Automatically compared:** {len(compared)}  |  **Needs review:** {len(reviews)}  |  **Skipped:** {len(skipped)}',
        '\n### Source provenance and independence',
        provenance,
        *(sources_display or ['- No sources were available for inspection.']),
        '\n### Why the model gave this assessment',
        *examples,
        '\n### What remains uncertain',
        *(f'- {flag}' for flag in flags),
        '\n### What to verify next (human checklist)',
        *(f'{i}. {step}' for i, step in enumerate(steps, 1)),
        '\n**Responsibility reminder:** TruthLens supports verification; the person or organization publishing a claim remains responsible for checking its accuracy.',
    ]
    return '\n\n'.join(lines)


def truthlens_stage10_review(claim, mode, wiki_topic,
                             publisher1, url1, evidence1,
                             publisher2, url2, evidence2):
    """Preserve Stage 9's two outputs and add a third ethical dashboard output."""
    summary, table = truthlens_stage8_review(
        claim, mode, wiki_topic, publisher1, url1, evidence1,
        publisher2, url2, evidence2
    )
    # If retrieval failed or no claim was given, do not manufacture an assessment.
    if not (claim or '').strip() or 'Could not complete evidence review' in summary:
        return summary, table, '**Review unavailable:** No claim assessment was completed. Check the inputs or network connection.'
    return summary, table, build_ethical_dashboard(claim, mode, table)

print('Stage 10 ethical dashboard is ready. The Stage 9 models remain unchanged.')

# Stage 10: One Gradio app with a third output for ethical guidance.
# The old Stage 9 interface is not launched, preventing duplicate output views.
import gradio as gr

with gr.Blocks(title='TruthLens AI — Ethical Evidence Review') as truthlens_demo:
    gr.Markdown('# 🔎 TruthLens AI | Ethical Evidence Review')
    gr.Markdown(
        'An AI-assisted **evidence reviewer**, not an automatic truth detector. '
        'Compare a specific claim with supplied evidence or one Wikipedia article, '
        'then inspect the source limitations and the human fact-checking checklist.'
    )
    claim_input = gr.Textbox(
        label='Claim to investigate',
        value='The Riverside Museum is open on Mondays.',
        lines=2,
        placeholder='Enter one specific, checkable factual claim',
    )
    mode_input = gr.Radio(
        choices=['Paste evidence', 'Wikipedia article'],
        value='Paste evidence', label='Evidence source mode'
    )
    wiki_topic_input = gr.Textbox(
        label='Wikipedia topic / article title (used only in Wikipedia mode)',
        value='Eiffel Tower', placeholder='Example: Eiffel Tower',
    )
    gr.Markdown('### Reference excerpts (only used in Paste evidence mode)')
    with gr.Row():
        with gr.Column():
            publisher1_input = gr.Textbox(label='Source 1 publisher', value='Fictional museum website')
            url1_input = gr.Textbox(label='Source 1 URL (optional)', value='')
            evidence1_input = gr.Textbox(
                label='Source 1 excerpt', lines=4,
                value='The Riverside Museum is open on Mondays from 10 a.m. to 4 p.m.'
            )
        with gr.Column():
            publisher2_input = gr.Textbox(label='Source 2 publisher', value='Fictional town newsletter')
            url2_input = gr.Textbox(label='Source 2 URL (optional)', value='')
            evidence2_input = gr.Textbox(
                label='Source 2 excerpt', lines=4,
                value='The Riverside Museum is closed on Mondays for maintenance.'
            )

    run_button = gr.Button('Review evidence', variant='primary')
    summary_output = gr.Markdown(label='Cautious evidence summary')
    table_output = gr.Dataframe(label='Selected evidence and model decisions', interactive=False)
    dashboard_output = gr.Markdown(label='Ethical evidence dashboard')
    gr.Markdown(
        '**Model interpretation:** Compare means a text relationship was assessed; '
        'Review means human attention is needed; Skip means not assessed. '
        'High NLI scores are **not truth probabilities**. '
        'Do not submit private information into a public demo.'
    )
    run_button.click(
        fn=truthlens_stage10_review,
        inputs=[claim_input, mode_input, wiki_topic_input,
                publisher1_input, url1_input, evidence1_input,
                publisher2_input, url2_input, evidence2_input],
        outputs=[summary_output, table_output, dashboard_output],
    )

# Keep the local demo private unless the user explicitly enables public sharing.
# Google Colab generally needs a share link; the notebook launches its own UI.
if __name__ == "__main__":
    import os
    share_publicly = os.getenv("TRUTHLENS_SHARE", "false").lower() in {"1", "true", "yes"}
    truthlens_demo.launch(share=share_publicly, show_error=True)

