"""
topic_extractor.py
------------------
Extracts topics from papers using two complementary approaches:
  1. spaCy  → noun phrase / entity extraction per paper (fine-grained)
  2. BERTopic → corpus-level topic clusters (coarse, semantic)

Returns per-paper topic lists used to build the co-occurrence graph.
"""

import re
import sys
import spacy
from sklearn.feature_extraction.text import CountVectorizer
from fetcher import Paper

# Load spaCy model (run: python -m spacy download en_core_web_sm)
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    import subprocess
    model_url = (
        "https://github.com/explosion/spacy-models/releases/download/"
        "en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl"
    )
    subprocess.run([sys.executable, "-m", "pip", "install", model_url], check=True)
    nlp = spacy.load("en_core_web_sm")


# ── spaCy Topic Extraction ────────────────────────────────────

STOPWORDS = {
    "paper", "work", "study", "result", "method", "approach",
    "model", "data", "system", "problem", "task", "set",
    "use", "show", "propose", "present", "base", "new",
    "state", "art", "performance", "experiment", "evaluation",
    "results", "methods", "models", "systems", "tasks", "sets",
    "we", "our", "ours", "this", "these", "those", "their",
    "using", "based", "different", "various", "several",
    "the", "a", "an", "input", "inputs", "output", "outputs",
    "training", "testing", "baseline", "baselines", "feature",
    "features", "layer", "layers", "framework", "analysis",
}

BROAD_PHRASES = {
    "neural network", "neural networks", "deep learning", "machine learning",
    "transfer learning", "representation learning", "computer vision",
    "medical image", "medical images", "medical imaging", "artificial intelligence",
    "large number", "small number", "number", "gaussian",
}

def extract_spacy_topics(paper: Paper, top_n: int = 10) -> list[str]:
    """
    Extract key noun phrases and named entities from a paper's abstract
    using spaCy. Returns cleaned, deduplicated topic strings.
    """
    text = paper.abstract
    doc = nlp(text[:10000])   # limit for speed

    candidates = set()

    # Noun chunks (e.g., "neural network", "image segmentation")
    for chunk in doc.noun_chunks:
        phrase = _clean_phrase(chunk.text)
        if phrase and len(phrase.split()) >= 2:
            candidates.add(phrase)

    # Named entities (ORG, GPE excluded; PRODUCT, WORK_OF_ART kept)
    for ent in doc.ents:
        if ent.label_ not in {"GPE", "PERSON", "DATE", "CARDINAL", "ORDINAL"}:
            phrase = _clean_phrase(ent.text)
            if phrase:
                candidates.add(phrase)

    # Score by frequency in text (simple heuristic)
    scored = []
    text_lower = text.lower()
    for phrase in candidates:
        freq = text_lower.count(phrase.lower())
        scored.append((phrase, freq))

    scored.sort(key=lambda x: -x[1])
    return [p for p, _ in scored[:top_n]]


def _clean_phrase(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9\s\-]", "", text).strip().lower()
    if text in BROAD_PHRASES:
        return ""
    words = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    if not words or len(words) > 5:
        return ""
    if len(words) == 1 and len(words[0]) < 4:
        return ""
    phrase = " ".join(words)
    if phrase in BROAD_PHRASES:
        return ""
    return phrase


# ── BERTopic Corpus-Level Topic Extraction ────────────────────

def extract_bertopic_topics(
    papers: list[Paper],
    min_topic_size: int = 3,
) -> tuple[list[list[str]], object]:
    """
    Run BERTopic over all paper abstracts.
    Returns:
      - per_paper_topics: list[list[str]]  — topic labels per paper
      - topic_model: BERTopic             — fitted model (for inspection)
    """
    print("[topic_extractor] Running BERTopic on corpus...")

    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer

    abstracts = [p.abstract for p in papers]

    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    vectorizer = CountVectorizer(
        ngram_range=(1, 3),
        stop_words="english",
        min_df=2,
    )

    topic_model = BERTopic(
        embedding_model=embedding_model,
        vectorizer_model=vectorizer,
        min_topic_size=min_topic_size,
        nr_topics="auto",
        verbose=False,
        calculate_probabilities=True,
    )

    topics, probs = topic_model.fit_transform(abstracts)

    # Map each paper to its BERTopic topic keywords
    per_paper_topics = []
    topic_info = topic_model.get_topic_info()

    for i, topic_id in enumerate(topics):
        if topic_id == -1:
            # Outlier — use top keywords from closest topic
            per_paper_topics.append([])
            continue

        topic_words = topic_model.get_topic(topic_id)
        if topic_words:
            keywords = [word for word, _ in topic_words[:5]]
            per_paper_topics.append(keywords)
        else:
            per_paper_topics.append([])

    print(f"[topic_extractor] BERTopic found {len(topic_info)-1} topics.")
    return per_paper_topics, topic_model


# ── Combined Topic Extraction ─────────────────────────────────

def extract_all_topics(
    papers: list[Paper],
    min_topic_size: int = 3,
    use_bertopic: bool = False,
) -> tuple[list[dict], object | None]:
    """
    Combines spaCy (fine-grained) + BERTopic (semantic clusters)
    for each paper. Returns enriched paper records.
    """
    print("[topic_extractor] Extracting spaCy topics per paper...")
    spacy_topics_per_paper = [extract_spacy_topics(p) for p in papers]

    if use_bertopic:
        bertopic_topics_per_paper, topic_model = extract_bertopic_topics(
            papers, min_topic_size
        )
    else:
        bertopic_topics_per_paper = [[] for _ in papers]
        topic_model = None

    enriched = []
    for i, paper in enumerate(papers):
        spacy_t = spacy_topics_per_paper[i]
        bert_t = bertopic_topics_per_paper[i]

        # Merge: deduplicate, prefer longer/more specific phrases
        combined = list(dict.fromkeys(spacy_t + bert_t))[:15]

        enriched.append({
            "arxiv_id": paper.arxiv_id,
            "title": paper.title,
            "year": paper.year,
            "topics": combined,
            "spacy_topics": spacy_t,
            "bertopic_topics": bert_t,
        })

    return enriched, topic_model
