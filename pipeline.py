"""
pipeline.py
-----------
Orchestrates the full research gap detection pipeline:
  fetcher → ingestion → topic extraction → graph → gap detection → explanation
"""

import json
import os
from fetcher import fetch_papers, Paper
from topic_extractor import extract_all_topics
from graph_builder import build_cooccurrence_graph, detect_gaps, get_graph_stats, graph_to_dict
from config import MAX_PAPERS

CACHE_VERSION = "v7"

GENERIC_TOPIC_TERMS = {
    "input", "inputs", "output", "outputs", "training", "testing",
    "baseline", "baselines", "feature", "features", "layer", "layers",
    "framework", "analysis", "the input", "the training", "the baselines",
    "neural network", "neural networks", "deep learning", "machine learning",
    "transfer learning", "representation learning", "computer vision",
    "medical image", "medical images", "medical imaging", "artificial intelligence",
    "large number", "small number", "number", "gaussian",
}

ALLOWED_SINGLE_WORD_TOPICS = {
    "nlp", "bert", "transformer", "transformers",
}


def run_pipeline(
    query: str,
    max_papers: int = MAX_PAPERS,
    top_gaps: int = 10,
    explain_top_n: int = 3,
    cache_dir: str = "./cache",
    use_cache: bool = True,
    use_bertopic: bool = False,
) -> dict:
    """
    Full end-to-end pipeline.

    Returns a dict with:
      - papers: list of paper dicts
      - enriched_papers: papers + topic lists
      - graph: serialized graph for visualization
      - graph_stats: summary statistics
      - gaps: list of detected gaps
      - explanations: RAG explanations for top N gaps
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(
        cache_dir,
        f"{CACHE_VERSION}_{_slugify(query)}_{max_papers}docs_{top_gaps}gaps_{explain_top_n}exp.json",
    )

    if use_cache and os.path.exists(cache_file):
        print(f"[pipeline] Loading cached results from {cache_file}")
        with open(cache_file) as f:
            return json.load(f)

    # ── Step 1: Fetch papers ──────────────────────────────────
    papers = fetch_papers(query, max_results=max_papers)

    # ── Step 2: Extract topics (spaCy, optionally BERTopic) ───
    enriched_papers, topic_model = extract_all_topics(
        papers,
        use_bertopic=use_bertopic,
    )
    enriched_papers, approved_topics = _filter_topics_with_groq(
        enriched_papers,
        query,
        max_topics=80,
    )

    # ── Step 3: Build co-occurrence graph ─────────────────────
    G, topic_to_papers = build_cooccurrence_graph(enriched_papers)
    graph_stats = get_graph_stats(G)
    graph_dict = graph_to_dict(G)

    # ── Step 4: Detect gaps ───────────────────────────────────
    candidate_gaps = detect_gaps(G, topic_to_papers, top_n=max(top_gaps * 10, 60))
    gaps = _validate_gaps_with_groq(candidate_gaps, query, papers, top_gaps)

    # ── Step 5: Optional RAG explanations ─────────────────────
    explanations = []
    if explain_top_n > 0:
        from ingestion import ingest_papers, get_or_create_collection
        from gap_explainer import explain_gap, get_collection

        collection = get_or_create_collection()
        ingest_papers(papers, collection)
        rag_collection = get_collection()
        for gap in gaps[:explain_top_n]:
            explanation = explain_gap(gap, rag_collection)
            explanations.append(explanation)

    # ── Package results ───────────────────────────────────────
    result = {
        "query": query,
        "num_papers": len(papers),
        "papers": [
            {
                "title": p.title,
                "arxiv_id": p.arxiv_id,
                "year": p.year,
                "url": p.url,
                "authors": p.authors[:3],
            }
            for p in papers
        ],
        "enriched_papers": enriched_papers,
        "approved_topics": approved_topics,
        "graph": graph_dict,
        "graph_stats": graph_stats,
        "gaps": [
            {
                "topic_a": g.topic_a,
                "topic_b": g.topic_b,
                "gap_score": g.gap_score,
                "gap_type": g.gap_type,
                "cooccurrence_count": g.cooccurrence_count,
                "papers_with_a": g.papers_with_a[:5],
                "papers_with_b": g.papers_with_b[:5],
                "validation_reason": g.validation_reason,
            }
            for g in gaps
        ],
        "explanations": [
            {
                "topic_a": e.topic_a,
                "topic_b": e.topic_b,
                "gap_score": e.gap_score,
                "gap_type": e.gap_type,
                "current_state": e.current_state,
                "why_gap_exists": e.why_gap_exists,
                "intersection_potential": e.intersection_potential,
                "research_directions": e.research_directions,
                "challenges": e.challenges,
                "supporting_papers": e.supporting_papers,
            }
            for e in explanations
        ],
    }

    # Cache to disk
    with open(cache_file, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[pipeline] Done. Results cached to {cache_file}")
    return result


def _filter_topics_with_groq(enriched_papers: list[dict], query: str, max_topics: int = 80):
    """
    Validate topic names before graph construction so the graph and gaps use
    the same cleaned topic universe.
    """
    from collections import Counter
    from gap_explainer import validate_topics_for_graph

    topic_counts = Counter(
        topic
        for paper in enriched_papers
        for topic in paper.get("topics", [])
        if _is_specific_topic(topic)
    )
    candidate_topics = [
        topic
        for topic, count in topic_counts.most_common()
        if count >= 2
    ][:max_topics]

    approved = {}
    batch_size = 20
    for i in range(0, len(candidate_topics), batch_size):
        batch = candidate_topics[i:i + batch_size]
        approved.update(validate_topics_for_graph(batch, query))

    approved_set = set(approved)
    filtered_papers = []
    for paper in enriched_papers:
        topics = [topic for topic in paper.get("topics", []) if topic in approved_set]
        filtered = dict(paper)
        filtered["topics"] = topics
        filtered_papers.append(filtered)

    print(f"[pipeline] Groq approved {len(approved_set)} of {len(candidate_topics)} graph topics.")
    return filtered_papers, approved


def _validate_gaps_with_groq(gaps, query: str, papers: list[Paper], top_n: int):
    """
    Filter candidate gaps before they reach the UI.
    Deterministic guards run first; Groq is the final relevance judge.
    """
    from gap_explainer import validate_gap_relevance

    validated = []
    attempts = 0
    max_attempts = max(top_n * 6, 30)
    for gap in gaps:
        if len(validated) >= top_n:
            break
        if not _passes_basic_relevance_checks(gap):
            continue

        attempts += 1
        if attempts > max_attempts:
            break

        is_valid, reason = validate_gap_relevance(gap, query, papers)
        print(
            f"[pipeline] Groq validation: {gap.topic_a} ↔ {gap.topic_b} "
            f"=> {'valid' if is_valid else 'rejected'} ({reason})"
        )
        if is_valid:
            gap.validation_reason = reason
            validated.append(gap)

    return validated


def _passes_basic_relevance_checks(gap) -> bool:
    if gap.cooccurrence_count <= 0:
        return False
    if len(gap.papers_with_a) < 2 or len(gap.papers_with_b) < 2:
        return False
    if not (_is_specific_topic(gap.topic_a) and _is_specific_topic(gap.topic_b)):
        return False
    if _near_duplicate_terms(gap.topic_a, gap.topic_b):
        return False
    overlap_ratio = gap.cooccurrence_count / max(
        min(len(gap.papers_with_a), len(gap.papers_with_b)),
        1,
    )
    if overlap_ratio > 0.55:
        return False
    return True


def _is_specific_topic(topic: str) -> bool:
    import re

    normalized = " ".join(re.findall(r"[a-z0-9]+", topic.lower()))
    words = normalized.split()
    if not words or len(words) > 5:
        return False
    if words[0] in {"the", "a", "an"}:
        return False
    if normalized in GENERIC_TOPIC_TERMS:
        return False
    if any(word in GENERIC_TOPIC_TERMS for word in words):
        return False
    if len(words) == 1 and normalized not in ALLOWED_SINGLE_WORD_TOPICS:
        return False
    return True


def _near_duplicate_terms(topic_a: str, topic_b: str) -> bool:
    import difflib
    import re

    def normalize(text: str) -> str:
        text = text.lower()
        replacements = {
            "images": "image",
            "imaging": "image",
            "networks": "network",
            "models": "model",
            "methods": "method",
        }
        words = [replacements.get(w, w) for w in re.findall(r"[a-z0-9]+", text)]
        return " ".join(words)

    a = normalize(topic_a)
    b = normalize(topic_b)
    if a == b:
        return True
    if a in b or b in a:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.82


def _slugify(text: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "_", text.lower())[:50]


# ── CLI entry point ───────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Research Gap Finder")
    parser.add_argument("query", help="Research topic to analyze")
    parser.add_argument("--papers", type=int, default=40)
    parser.add_argument("--gaps", type=int, default=10)
    parser.add_argument("--explain", type=int, default=3)
    args = parser.parse_args()

    result = run_pipeline(
        query=args.query,
        max_papers=args.papers,
        top_gaps=args.gaps,
        explain_top_n=args.explain,
    )

    print("\n=== TOP GAPS ===")
    for g in result["gaps"][:5]:
        print(f"  [{g['gap_score']:.2f}] {g['topic_a']} ↔ {g['topic_b']} ({g['gap_type']})")
