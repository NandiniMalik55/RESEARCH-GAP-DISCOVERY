"""
graph_builder.py
----------------
Builds a topic co-occurrence graph using NetworkX.
Detects research gaps as:
  - Weak edges (topics that rarely appear together)
  - Isolated nodes (topics that rarely co-occur with anything)
  - Semantically similar but structurally distant node pairs
"""

import networkx as nx
import numpy as np
import re
from collections import defaultdict
from dataclasses import dataclass
from config import GAP_EDGE_THRESHOLD, RARE_NODE_DEGREE

NOISY_TOPIC_TERMS = {
    "our results", "results", "method", "methods", "approach", "approaches",
    "model", "models", "data", "system", "systems", "paper", "study",
    "task", "tasks", "set", "sets", "performance", "experiments",
    "input", "inputs", "output", "outputs", "training", "testing",
    "baseline", "baselines", "feature", "features", "layer", "layers",
    "framework", "analysis", "the input", "the training", "the baselines",
}

BROAD_TOPIC_TERMS = {
    "neural network", "neural networks", "deep learning", "machine learning",
    "transfer learning", "representation learning", "computer vision",
    "medical image", "medical images", "medical imaging", "artificial intelligence",
    "large number", "small number", "number", "gaussian",
}


@dataclass
class Gap:
    topic_a: str
    topic_b: str
    gap_score: float        # 0-1, higher = bigger gap
    cooccurrence_count: int
    papers_with_a: list[str]
    papers_with_b: list[str]
    gap_type: str           # "weak_edge" | "isolated_pair" | "missing_edge"
    validation_reason: str = ""


def build_cooccurrence_graph(
    enriched_papers: list[dict],
) -> tuple[nx.Graph, dict]:
    """
    Build weighted undirected graph where:
      - Nodes = topics
      - Edges = co-occurrence in same paper
      - Edge weight = number of papers they appear together
    """
    print("[graph] Building co-occurrence graph...")

    G = nx.Graph()
    co_count = defaultdict(int)
    topic_to_papers = defaultdict(list)   # topic → [paper titles]

    for paper in enriched_papers:
        topics = paper["topics"]
        title = paper["title"]

        # Track which papers contain each topic
        topics = [t for t in topics if _is_meaningful_topic(t)]

        for t in topics:
            topic_to_papers[t].append(title)
            if not G.has_node(t):
                G.add_node(t, frequency=0)
            G.nodes[t]["frequency"] = G.nodes[t].get("frequency", 0) + 1

        # Co-occurrence pairs within this paper
        for i in range(len(topics)):
            for j in range(i + 1, len(topics)):
                t1, t2 = topics[i], topics[j]
                if t1 == t2:
                    continue
                pair = tuple(sorted([t1, t2]))
                co_count[pair] += 1

    # Add edges with weights
    for (t1, t2), count in co_count.items():
        G.add_edge(t1, t2, weight=count)

    print(f"[graph] Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    return G, dict(topic_to_papers)


def detect_gaps(
    G: nx.Graph,
    topic_to_papers: dict,
    top_n: int = 20,
) -> list[Gap]:
    """
    Find research gaps using three strategies:
      1. Weak edges        — topics that DO appear together but rarely
      2. Isolated pairs    — high-degree nodes that never co-occur
      3. Missing edges     — structurally expected connections that are absent
    """
    print("[graph] Detecting research gaps...")
    gaps = []

    # ── Strategy 1: Weak edges ───────────────────────────────
    max_weight = max((d["weight"] for _, _, d in G.edges(data=True)), default=1)

    for u, v, data in G.edges(data=True):
        w = data["weight"]
        if w <= GAP_EDGE_THRESHOLD:
            freq_u = len(topic_to_papers.get(u, []))
            freq_v = len(topic_to_papers.get(v, []))
            possible_overlap = max(min(freq_u, freq_v), 1)
            overlap_rarity = 1.0 - (w / possible_overlap)
            topic_support = min((freq_u + freq_v) / 8, 1.0)
            graph_rarity = 1.0 - (w / max_weight)
            gap_score = (0.55 * overlap_rarity) + (0.30 * topic_support) + (0.15 * graph_rarity)
            gaps.append(Gap(
                topic_a=u,
                topic_b=v,
                gap_score=round(gap_score, 3),
                cooccurrence_count=w,
                papers_with_a=topic_to_papers.get(u, []),
                papers_with_b=topic_to_papers.get(v, []),
                gap_type="weak_edge",
            ))

    # ── Strategy 2: Missing edges between popular nodes ───────
    # Nodes with high frequency that never appear together
    frequent_nodes = [
        n for n, d in G.nodes(data=True)
        if d.get("frequency", 0) >= 3
    ]

    for i in range(len(frequent_nodes)):
        for j in range(i + 1, len(frequent_nodes)):
            u, v = frequent_nodes[i], frequent_nodes[j]
            if not G.has_edge(u, v):
                # Check they're not too similar (avoid noise)
                freq_u = G.nodes[u].get("frequency", 0)
                freq_v = G.nodes[v].get("frequency", 0)
                gap_score = min(freq_u, freq_v) / max(max_weight, 1)
                gap_score = min(gap_score, 0.99)

                gaps.append(Gap(
                    topic_a=u,
                    topic_b=v,
                    gap_score=round(gap_score, 3),
                    cooccurrence_count=0,
                    papers_with_a=topic_to_papers.get(u, []),
                    papers_with_b=topic_to_papers.get(v, []),
                    gap_type="missing_edge",
                ))

    # ── Strategy 3: Rare nodes (isolated topics) ──────────────
    for node in G.nodes():
        degree = G.degree(node)
        if degree < RARE_NODE_DEGREE and G.nodes[node].get("frequency", 0) >= 2:
            # Find its nearest neighbor by edge weight for pairing
            neighbors = list(G.neighbors(node))
            if neighbors:
                best_neighbor = max(
                    neighbors,
                    key=lambda n: G[node][n].get("weight", 0),
                )
                gaps.append(Gap(
                    topic_a=node,
                    topic_b=best_neighbor,
                    gap_score=round(1 - degree / 10, 3),
                    cooccurrence_count=G[node][best_neighbor].get("weight", 0),
                    papers_with_a=topic_to_papers.get(node, []),
                    papers_with_b=topic_to_papers.get(best_neighbor, []),
                    gap_type="isolated_pair",
                ))

    # Deduplicate by pair
    seen = set()
    unique_gaps = []
    for g in gaps:
        if not _is_meaningful_gap(g):
            continue
        key = tuple(sorted([g.topic_a, g.topic_b]))
        if key not in seen:
            seen.add(key)
            unique_gaps.append(g)

    # Sort by gap score descending
    unique_gaps.sort(key=lambda g: -g.gap_score)

    print(f"[graph] Found {len(unique_gaps)} candidate gaps.")
    return unique_gaps[:top_n]


def get_graph_stats(G: nx.Graph) -> dict:
    """Return summary statistics about the graph for display."""
    if G.number_of_nodes() == 0:
        return {}

    degrees = dict(G.degree())
    weights = [d["weight"] for _, _, d in G.edges(data=True)]

    return {
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "avg_degree": round(sum(degrees.values()) / len(degrees), 2),
        "max_degree_node": max(degrees, key=degrees.get),
        "avg_edge_weight": round(np.mean(weights), 2) if weights else 0,
        "density": round(nx.density(G), 4),
        "num_components": nx.number_connected_components(G),
        "top_topics": sorted(degrees.items(), key=lambda x: -x[1])[:10],
    }


def graph_to_dict(G: nx.Graph) -> dict:
    """Serialize graph to dict for Plotly/frontend rendering."""
    nodes = [
        {
            "id": n,
            "frequency": G.nodes[n].get("frequency", 1),
            "degree": G.degree(n),
        }
        for n in G.nodes()
    ]
    edges = [
        {"source": u, "target": v, "weight": d.get("weight", 1)}
        for u, v, d in G.edges(data=True)
    ]
    return {"nodes": nodes, "edges": edges}


def _is_meaningful_gap(gap: Gap) -> bool:
    if not (_is_meaningful_topic(gap.topic_a) and _is_meaningful_topic(gap.topic_b)):
        return False
    if gap.topic_a == gap.topic_b:
        return False
    if gap.gap_type == "weak_edge" and gap.gap_score < 0.4:
        return False
    return True


def _is_meaningful_topic(topic: str) -> bool:
    topic = topic.strip().lower()
    if topic in NOISY_TOPIC_TERMS or topic in BROAD_TOPIC_TERMS:
        return False
    words = topic.split()
    if not words or len(words) > 5:
        return False
    if words[0] in {"the", "a", "an"}:
        return False
    if any(word in NOISY_TOPIC_TERMS for word in words):
        return False
    if len(words) == 1 and words[0] in BROAD_TOPIC_TERMS:
        return False
    if len(words) == 1 and topic not in {"nlp", "bert", "transformer", "transformers"}:
        return False
    letters = re.sub(r"[^a-z]", "", topic)
    if len(letters) < 4:
        return False
    return True
