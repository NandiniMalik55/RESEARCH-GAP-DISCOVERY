"""
gap_explainer.py
----------------
RAG-powered gap explanation.
Retrieves relevant paper chunks from ChromaDB and uses Groq
to explain why a gap exists and suggest research directions.
"""

import chromadb
import json
from groq import Groq
from dataclasses import dataclass
from embeddings import embed_text
from graph_builder import Gap
from config import (
    GROQ_API_KEY,
    LLM_MODEL,
    LLM_TEMPERATURE,
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    RAG_TOP_K,
)

groq_client: Groq | None = None


@dataclass
class GapExplanation:
    topic_a: str
    topic_b: str
    gap_score: float
    gap_type: str
    current_state: str
    why_gap_exists: str
    intersection_potential: str
    research_directions: list[str]
    challenges: str
    supporting_papers: list[str]
    retrieved_chunks: list[str]


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return client.get_or_create_collection(COLLECTION_NAME)


def _embed(text: str) -> list[float]:
    return embed_text(text)


# ── RAG Retrieval ─────────────────────────────────────────────

def retrieve_chunks(
    topic_a: str,
    topic_b: str,
    collection: chromadb.Collection,
    k: int = RAG_TOP_K,
) -> list[dict]:
    """
    Triple-query strategy:
      - Query for topic_a alone
      - Query for topic_b alone
      - Query for "topic_a and topic_b" combined
    Merges, deduplicates, re-ranks results.
    """
    queries = [topic_a, topic_b, f"{topic_a} and {topic_b}"]
    seen_ids = set()
    all_chunks = []

    for query in queries:
        try:
            results = collection.query(
                query_embeddings=[_embed(query)],
                n_results=min(k, collection.count()),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            print(f"[explainer] Query failed: {e}")
            continue

        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            cid = meta.get("chunk_id", doc[:30])
            if cid not in seen_ids:
                seen_ids.add(cid)
                all_chunks.append({
                    "text": doc,
                    "title": meta.get("title", "Unknown"),
                    "year": meta.get("year", ""),
                    "arxiv_id": meta.get("arxiv_id", ""),
                    "url": meta.get("url", ""),
                    "distance": dist,
                })

    # Re-rank: boost chunks mentioning both topics
    def relevance_score(chunk):
        text = chunk["text"].lower()
        has_a = topic_a.lower() in text
        has_b = topic_b.lower() in text
        priority = 0 if (has_a and has_b) else (1 if (has_a or has_b) else 2)
        return (priority, chunk["distance"])

    all_chunks.sort(key=relevance_score)
    return all_chunks[:k]


# ── Prompt Builder ────────────────────────────────────────────

def _build_prompt(topic_a: str, topic_b: str, chunks: list[dict]) -> str:
    context_blocks = []
    for i, chunk in enumerate(chunks[:6]):
        context_blocks.append(
            f"[Excerpt {i+1}] From: \"{chunk['title']}\" ({chunk['year']})\n"
            f"{chunk['text']}\n"
        )
    context = "\n".join(context_blocks)

    return f"""You are an expert research analyst specializing in identifying gaps in academic literature.

Two research topics rarely appear together in published papers:
- Topic A: {topic_a}
- Topic B: {topic_b}

Below are relevant excerpts from research papers in this field.
Analyze them carefully and respond with EXACTLY this structure (use these headers):

## CURRENT STATE
What does existing research say about each topic individually? Be specific and cite excerpt numbers.

## WHY THE GAP EXISTS
Why haven't these topics been studied together? Consider: different research communities, methodological barriers, different assumptions, lack of datasets, historical reasons.

## INTERSECTION POTENTIAL
What new knowledge or applications could emerge from studying these topics together?

## RESEARCH DIRECTIONS
Provide exactly 3 specific, actionable research questions:
1. [Research question 1]
2. [Research question 2]
3. [Research question 3]

## CHALLENGES
What practical and theoretical obstacles would researchers face?

---
Paper Excerpts:
{context}

Important: Base your analysis on the excerpts. Do not invent papers or results not present above.
"""


# ── LLM Call ─────────────────────────────────────────────────

def _call_llm(prompt: str) -> str:
    client = _get_groq_client()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise research analyst. "
                    "Ground your analysis in the provided excerpts. "
                    "Be specific and academic in tone."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=LLM_TEMPERATURE,
    )
    return response.choices[0].message.content


def validate_gap_relevance(gap: Gap, query: str, papers: list) -> tuple[bool, str]:
    """
    Use Groq as a relevance gate before a candidate gap is displayed.
    Both individual topics and the topic pair must pass.
    Returns (is_valid, reason).
    """
    topic_a_titles = _matching_titles(gap.topic_a, papers)
    topic_b_titles = _matching_titles(gap.topic_b, papers)
    overlap_ratio = gap.cooccurrence_count / max(
        min(len(gap.papers_with_a), len(gap.papers_with_b)),
        1,
    )
    prompt = f"""You are validating research-gap candidates for a research gap finder.

Search topic: {query}

Candidate:
- Topic A: {gap.topic_a}
- Topic B: {gap.topic_b}
- Co-occurrence count: {gap.cooccurrence_count}
- Papers mentioning Topic A: {len(gap.papers_with_a)}
- Papers mentioning Topic B: {len(gap.papers_with_b)}
- Overlap ratio: {overlap_ratio:.2f}

Example papers for Topic A:
{_format_title_list(topic_a_titles)}

Example papers for Topic B:
{_format_title_list(topic_b_titles)}

Validate in this order:

1. Topic A quality
Reject Topic A if it is vague, generic, adjective-only, a quantity phrase, not independently researchable, or only a fragment of a larger concept.

2. Topic B quality
Reject Topic B using the same criteria.

3. Pair/gap quality
Reject the pair if:
- the two topics are near-duplicates, synonyms, spelling variants, abbreviations, or parent/child phrasing of the same idea
- one topic is a subtype of the other, e.g. graph neural networks vs graph convolutional networks
- either topic is a generic process word such as input, output, training, baseline, feature, layer, framework, method, model, or data
- either topic is a broad umbrella term such as neural networks, machine learning, deep learning, transfer learning, representation learning, computer vision, or medical imaging
- the pair is obvious, standard, or expected rather than a meaningful underexplored intersection
- there is too little evidence in the listed papers

Accept only if:
- Topic A is independently researchable
- Topic B is independently researchable
- the pair forms a specific, non-obvious, researchable intersection for this corpus

Respond with only valid JSON:
{{
  "topic_a_valid": true/false,
  "topic_a_label": "valid_topic|too_broad|generic_phrase|fragment|not_researchable",
  "topic_a_reason": "short reason",
  "topic_b_valid": true/false,
  "topic_b_label": "valid_topic|too_broad|generic_phrase|fragment|not_researchable",
  "topic_b_reason": "short reason",
  "gap_valid": true/false,
  "gap_label": "valid_gap|near_duplicate|parent_child|too_broad|generic_phrase|obvious_pairing|insufficient_evidence",
  "gap_reason": "one concise sentence"
}}
"""
    try:
        raw = _call_llm(prompt)
        parsed = _extract_json(raw)
        topic_a_valid = bool(parsed.get("topic_a_valid"))
        topic_b_valid = bool(parsed.get("topic_b_valid"))
        gap_valid = bool(parsed.get("gap_valid"))
        if topic_a_valid and topic_b_valid and gap_valid:
            return True, str(parsed.get("gap_reason", "")).strip()

        reason_parts = []
        if not topic_a_valid:
            reason_parts.append(f"Topic A rejected: {parsed.get('topic_a_reason', 'not researchable')}")
        if not topic_b_valid:
            reason_parts.append(f"Topic B rejected: {parsed.get('topic_b_reason', 'not researchable')}")
        if not gap_valid:
            reason_parts.append(f"Gap rejected: {parsed.get('gap_reason', 'not a strong research gap')}")
        return False, " ".join(reason_parts)
    except Exception as e:
        return False, f"Validation failed: {e}"


def validate_topics_for_graph(topics: list[str], query: str) -> dict[str, str]:
    """
    Validate topic names before graph construction.
    Returns {topic: reason} for topics Groq says are independently researchable.
    """
    if not topics:
        return {}

    topic_lines = "\n".join(f"- {topic}" for topic in topics)
    prompt = f"""You are cleaning topic labels for a research gap finder.

Search topic: {query}

Topic labels:
{topic_lines}

Keep a topic only if it is:
- a specific technical/research concept
- independently researchable
- not just a vague adjective, quantity phrase, or fragment
- not a generic process word like input, output, training, baseline, feature, layer, method, model, data, or framework
- not an overly broad umbrella field unless it has a clear qualifier

Reject parent-level labels that are too broad for gap discovery, such as "neural networks", "deep learning", "machine learning", "computer vision", or "medical imaging".

Respond with only valid JSON:
{{
  "topics": [
    {{"name": "exact topic label", "valid": true/false, "reason": "short reason"}}
  ]
}}
"""
    try:
        raw = _call_llm(prompt)
        parsed = _extract_json(raw)
        approved = {}
        for item in parsed.get("topics", []):
            name = str(item.get("name", "")).strip()
            if item.get("valid") and name in topics:
                approved[name] = str(item.get("reason", "Researchable topic")).strip()
        return approved
    except Exception as e:
        print(f"[explainer] Topic validation failed: {e}")
        return {}


def _matching_titles(topic: str, papers: list, limit: int = 4) -> list[str]:
    topic_lower = topic.lower()
    matches = []
    for paper in papers:
        text = f"{paper.title} {paper.abstract}".lower()
        if topic_lower in text:
            matches.append(paper.title)
        if len(matches) >= limit:
            break
    return matches


def _format_title_list(titles: list[str]) -> str:
    if not titles:
        return "- No direct title matches"
    return "\n".join(f"- {title}" for title in titles)


def _extract_json(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Groq did not return JSON.")
    return json.loads(text[start:end + 1])


def _get_groq_client() -> Groq:
    global groq_client
    if groq_client is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is required to generate gap explanations.")
        groq_client = Groq(api_key=GROQ_API_KEY)
    return groq_client


# ── Response Parser ───────────────────────────────────────────

def _parse_response(text: str) -> dict:
    sections = {
        "current_state": "",
        "why_gap_exists": "",
        "intersection_potential": "",
        "research_directions": [],
        "challenges": "",
    }

    section_map = {
        "CURRENT STATE": "current_state",
        "WHY THE GAP EXISTS": "why_gap_exists",
        "INTERSECTION POTENTIAL": "intersection_potential",
        "RESEARCH DIRECTIONS": "research_directions",
        "CHALLENGES": "challenges",
    }

    current_section = None
    current_lines = []

    for line in text.split("\n"):
        stripped = line.strip()
        matched = False

        for header, key in section_map.items():
            if header in stripped.upper():
                # Save previous section
                if current_section:
                    _save_section(sections, current_section, current_lines)
                current_section = key
                current_lines = []
                matched = True
                break

        if not matched and current_section:
            current_lines.append(line)

    if current_section:
        _save_section(sections, current_section, current_lines)

    return sections


def _save_section(sections: dict, key: str, lines: list[str]):
    content = "\n".join(lines).strip()
    if key == "research_directions":
        directions = []
        for line in lines:
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith("-")):
                clean = line.lstrip("0123456789.-) ").strip()
                if clean:
                    directions.append(clean)
        sections[key] = directions
    else:
        sections[key] = content


# ── Main Entry Point ──────────────────────────────────────────

def explain_gap(gap: Gap, collection: chromadb.Collection = None) -> GapExplanation:
    """
    Full RAG pipeline:
      1. Retrieve relevant chunks for this gap
      2. Build structured prompt
      3. Call LLM
      4. Parse structured response
    """
    if collection is None:
        collection = get_collection()

    print(f"[explainer] Explaining gap: '{gap.topic_a}' ↔ '{gap.topic_b}'")

    # 1. Retrieve
    chunks = retrieve_chunks(gap.topic_a, gap.topic_b, collection)

    if not chunks:
        return GapExplanation(
            topic_a=gap.topic_a,
            topic_b=gap.topic_b,
            gap_score=gap.gap_score,
            gap_type=gap.gap_type,
            current_state="No relevant excerpts found in the corpus.",
            why_gap_exists="Insufficient data to analyze.",
            intersection_potential="Insufficient data to analyze.",
            research_directions=[],
            challenges="Insufficient data to analyze.",
            supporting_papers=[],
            retrieved_chunks=[],
        )

    # 2. Prompt + LLM
    prompt = _build_prompt(gap.topic_a, gap.topic_b, chunks)
    raw_response = _call_llm(prompt)

    # 3. Parse
    parsed = _parse_response(raw_response)
    supporting_papers = list({c["title"] for c in chunks[:6]})

    return GapExplanation(
        topic_a=gap.topic_a,
        topic_b=gap.topic_b,
        gap_score=gap.gap_score,
        gap_type=gap.gap_type,
        current_state=parsed["current_state"],
        why_gap_exists=parsed["why_gap_exists"],
        intersection_potential=parsed["intersection_potential"],
        research_directions=parsed["research_directions"],
        challenges=parsed["challenges"],
        supporting_papers=supporting_papers,
        retrieved_chunks=[c["text"] for c in chunks[:6]],
    )
