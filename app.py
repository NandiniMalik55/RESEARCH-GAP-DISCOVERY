"""
app.py
------
Streamlit frontend for the Research Gap Finder.
Run: streamlit run app.py
"""

import os
import html

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import networkx as nx
import json

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Research Gap Finder",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 15% 10%, rgba(99, 102, 241, 0.20), transparent 30%),
            radial-gradient(circle at 85% 0%, rgba(14, 165, 233, 0.14), transparent 28%),
            linear-gradient(180deg, #090b13 0%, #0d1020 45%, #090b13 100%);
        color: #f8fafc;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 3rem;
        padding-bottom: 3rem;
    }

    section[data-testid="stSidebar"] {
        background: #0f1220;
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }

    .hero {
        border: 1px solid rgba(148, 163, 184, 0.18);
        background:
            linear-gradient(135deg, rgba(99, 102, 241, 0.18), rgba(14, 165, 233, 0.08)),
            rgba(15, 18, 32, 0.72);
        box-shadow: 0 24px 70px rgba(0, 0, 0, 0.35);
        border-radius: 28px;
        padding: 2.2rem 2.4rem;
        margin-bottom: 1.6rem;
    }

    .eyebrow {
        display: inline-flex;
        gap: 0.45rem;
        align-items: center;
        padding: 0.35rem 0.75rem;
        border: 1px solid rgba(129, 140, 248, 0.35);
        border-radius: 999px;
        background: rgba(99, 102, 241, 0.12);
        color: #c7d2fe;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 1rem;
    }

    .main-title {
        font-size: clamp(2.4rem, 5vw, 4.4rem);
        line-height: 0.95;
        font-weight: 800;
        letter-spacing: -0.06em;
        background: linear-gradient(135deg, #f8fafc 0%, #a5b4fc 48%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.85rem;
    }

    .subtitle {
        color: #b6c2d9;
        font-size: 1.05rem;
        max-width: 720px;
        line-height: 1.7;
        margin-bottom: 0;
    }

    .search-label {
        color: #dbeafe;
        font-size: 0.85rem;
        font-weight: 700;
        margin: 0.25rem 0 0.4rem;
    }

    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input {
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.20);
        background: rgba(15, 23, 42, 0.92);
        color: #f8fafc;
        min-height: 3.15rem;
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.03);
    }

    div[data-testid="stTextInput"] input:focus,
    div[data-testid="stNumberInput"] input:focus {
        border-color: rgba(96, 165, 250, 0.85);
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.18);
    }

    div[data-testid="stButton"] > button {
        border-radius: 14px;
        min-height: 3.15rem;
        border: 0;
        font-weight: 800;
        background: linear-gradient(135deg, #fb7185 0%, #f97316 100%);
        box-shadow: 0 14px 30px rgba(249, 115, 22, 0.22);
        transition: transform 120ms ease, filter 120ms ease;
    }

    div[data-testid="stButton"] > button:hover {
        transform: translateY(-1px);
        filter: brightness(1.06);
    }

    hr {
        border-color: rgba(148, 163, 184, 0.14);
        margin: 1.7rem 0;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 0.35rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 12px;
        padding: 0.75rem 1rem;
        font-weight: 700;
        color: #cbd5e1;
    }

    .stTabs [aria-selected="true"] {
        background: rgba(99, 102, 241, 0.22);
        color: #ffffff;
    }

    .gap-card {
        background:
            linear-gradient(135deg, rgba(30, 41, 59, 0.92), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 22px;
        padding: 1.35rem 1.45rem;
        margin: 1rem 0 0.75rem;
        box-shadow: 0 18px 45px rgba(0,0,0,0.26);
    }

    .gap-score-high { color: #ff6b6b; font-weight: bold; }
    .gap-score-med  { color: #ffa500; font-weight: bold; }
    .gap-score-low  { color: #51cf66; font-weight: bold; }

    .badge {
        display: inline-block;
        padding: 4px 11px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 800;
        margin-right: 4px;
    }

    .badge-weak    { background: #ff6b6b22; color: #ff6b6b; border: 1px solid #ff6b6b55; }
    .badge-missing { background: #ffa50022; color: #ffa500; border: 1px solid #ffa50055; }
    .badge-iso     { background: #748ffc22; color: #748ffc; border: 1px solid #748ffc55; }

    .stat-box {
        background: rgba(15, 23, 42, 0.78);
        border-radius: 20px;
        padding: 1.15rem;
        text-align: center;
        border: 1px solid rgba(148, 163, 184, 0.16);
        box-shadow: 0 16px 36px rgba(0,0,0,0.20);
    }

    .stat-number {
        font-size: 2.1rem;
        line-height: 1;
        font-weight: 900;
        background: linear-gradient(135deg, #a78bfa, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .stat-label  {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: 0.45rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 700;
    }

    div[data-testid="stExpander"] {
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        background: rgba(15, 23, 42, 0.55);
    }

    div[data-testid="stDataFrame"] {
        border-radius: 14px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Settings")
    st.success("Groq key is loaded from `.env`.")

    st.divider()
    st.markdown("### About")
    st.markdown(
        "Finds underexplored intersections in research using "
        "**arXiv**, **spaCy**, **BERTopic**, **NetworkX**, and **RAG** with Groq."
    )


# ── Header ────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">AI Research Assistant</div>
        <div class="main-title">Research Gap Finder</div>
        <div class="subtitle">
            Search arXiv papers, map topic relationships, and surface promising
            underexplored intersections in a cleaner, faster workflow.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Search controls ───────────────────────────────────────────
col1, col2, col3 = st.columns([5, 1.2, 1.3])
with col1:
    st.markdown('<div class="search-label">Research topic</div>', unsafe_allow_html=True)
    query = st.text_input(
        "Topic name",
        placeholder="e.g. federated learning, medical imaging, graph neural networks...",
        label_visibility="collapsed",
    )
with col2:
    st.markdown('<div class="search-label">Documents</div>', unsafe_allow_html=True)
    max_papers = st.number_input(
        "Docs",
        min_value=5,
        max_value=200,
        value=100,
        step=25,
        help="Number of arXiv papers to fetch automatically",
    )
with col3:
    run_btn = st.button("Analyze", use_container_width=True, type="primary")


def _rank_display_gaps(gaps: list[dict], limit: int = 6) -> list[dict]:
    """Keep the most readable, non-repetitive gaps for the UI."""
    selected = []
    used_topics = set()
    sorted_gaps = sorted(
        gaps,
        key=lambda g: (
            g.get("gap_type") == "missing_edge",
            g.get("gap_score", 0),
            len(g.get("papers_with_a", [])) + len(g.get("papers_with_b", [])),
        ),
        reverse=True,
    )

    for gap in sorted_gaps:
        topic_a = gap.get("topic_a", "")
        topic_b = gap.get("topic_b", "")
        if gap.get("cooccurrence_count", 0) <= 0:
            continue
        if not (_is_readable_topic(topic_a) and _is_readable_topic(topic_b)):
            continue
        if topic_a in used_topics and topic_b in used_topics:
            continue
        if gap.get("gap_type") == "weak_edge" and gap.get("gap_score", 0) < 0.4:
            continue

        selected.append(gap)
        used_topics.update([topic_a, topic_b])
        if len(selected) >= limit:
            break

    return selected


def _is_readable_topic(topic: str) -> bool:
    noisy = {
        "our", "results", "our results", "method", "methods", "model", "models",
        "data", "system", "systems", "paper", "study", "task", "performance",
    }
    words = topic.lower().split()
    if not words or len(words) > 5:
        return False
    if topic.lower() in noisy or any(word in noisy for word in words):
        return False
    return sum(ch.isalpha() for ch in topic) >= 4


def _format_titles(titles: list[str], limit: int = 2) -> str:
    if not titles:
        return "No direct papers listed"
    clipped = [html.escape(title[:90]) for title in titles[:limit]]
    suffix = " ..." if len(titles) > limit else ""
    return "; ".join(clipped) + suffix


def _gap_key(gap: dict) -> str:
    return "|".join(sorted([gap["topic_a"], gap["topic_b"]]))


def _explain_selected_gap(result: dict, gap: dict) -> dict:
    """Run the slower RAG path only when the user asks for one gap."""
    import config
    from fetcher import fetch_papers
    from ingestion import get_or_create_collection, ingest_papers
    from gap_explainer import explain_gap, get_collection
    from graph_builder import Gap

    config.ABSTRACTS_ONLY = True
    papers = fetch_papers(result["query"], max_results=result["num_papers"])
    collection = get_or_create_collection()
    ingest_papers(papers, collection)

    gap_obj = Gap(
        topic_a=gap["topic_a"],
        topic_b=gap["topic_b"],
        gap_score=gap["gap_score"],
        cooccurrence_count=gap["cooccurrence_count"],
        papers_with_a=gap["papers_with_a"],
        papers_with_b=gap["papers_with_b"],
        gap_type=gap["gap_type"],
    )
    explanation = explain_gap(gap_obj, get_collection())
    return {
        "current_state": explanation.current_state,
        "why_gap_exists": explanation.why_gap_exists,
        "intersection_potential": explanation.intersection_potential,
        "research_directions": explanation.research_directions,
        "challenges": explanation.challenges,
    }


# ── Run pipeline ──────────────────────────────────────────────
if run_btn and query:
    import config

    if not config.GROQ_API_KEY:
        st.error("Please set `GROQ_API_KEY` in your `.env` file.")
        st.stop()

    # Apply settings to config
    config.MAX_PAPERS = max_papers
    config.ABSTRACTS_ONLY = True
    top_gaps = 8
    explain_n = 0

    from pipeline import run_pipeline

    with st.spinner(f"Fetching {max_papers} arXiv papers and analyzing gaps in fast mode..."):
        try:
            result = run_pipeline(
                query=query,
                max_papers=max_papers,
                top_gaps=top_gaps,
                explain_top_n=explain_n,
                use_bertopic=False,
            )
            st.session_state["result"] = result
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            st.stop()

# ── Display results ───────────────────────────────────────────
if "result" in st.session_state:
    result = st.session_state["result"]
    stats = result.get("graph_stats", {})

    st.markdown("---")

    # ── Stats row ─────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    def stat(col, number, label):
        col.markdown(
            f'<div class="stat-box"><div class="stat-number">{number}</div>'
            f'<div class="stat-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

    stat(c1, result["num_papers"], "Papers Analyzed")
    stat(c2, stats.get("num_nodes", 0), "Unique Topics")
    stat(c3, stats.get("num_edges", 0), "Co-occurrences")
    stat(c4, len(result["gaps"]), "Gaps Found")

    st.markdown("---")

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["🕸️ Topic Graph", "🔍 Research Gaps", "📄 Papers"])

    # ── Tab 1: Graph ──────────────────────────────────────────
    with tab1:
        st.markdown("### Topic Co-occurrence Network")
        st.caption(
            "Shows the main concepts found in the fetched arXiv papers and how often they appear together. "
            "Only topics with at least one co-occurrence are shown. Larger nodes are more common topics; "
            "thicker lines mean stronger co-occurrence."
        )

        graph_data = result["graph"]
        nodes = [n for n in graph_data["nodes"] if n.get("degree", 0) > 0]
        edges = graph_data["edges"]

        if nodes:
            st.info(
                "This view focuses on the most connected topics to stay readable. "
                "Topics without co-occurrence links are hidden. Hover a node to see its frequency and connections."
            )

            max_visible_nodes = 35
            max_labels = 14
            ranked_nodes = sorted(
                nodes,
                key=lambda n: (n.get("frequency", 0), n.get("degree", 0)),
                reverse=True,
            )
            visible_ids = {n["id"] for n in ranked_nodes[:max_visible_nodes]}
            visible_nodes = [n for n in nodes if n["id"] in visible_ids]
            visible_edges = [
                e for e in edges
                if e["source"] in visible_ids and e["target"] in visible_ids
            ]
            visible_edges = sorted(
                visible_edges,
                key=lambda e: e.get("weight", 0),
                reverse=True,
            )[:80]

            label_ids = {
                n["id"]
                for n in sorted(
                    visible_nodes,
                    key=lambda n: (n.get("frequency", 0), n.get("degree", 0)),
                    reverse=True,
                )[:max_labels]
            }

            # Build layout using NetworkX spring layout
            G_vis = nx.Graph()
            for node in visible_nodes:
                G_vis.add_node(node["id"], **node)
            for edge in visible_edges:
                G_vis.add_edge(edge["source"], edge["target"], weight=edge["weight"])

            pos = nx.spring_layout(G_vis, seed=42, k=1.4, iterations=80)

            # Edge traces (color by weight)
            max_w = max((e["weight"] for e in visible_edges), default=1)
            edge_traces = []
            for edge in visible_edges:
                x0, y0 = pos[edge["source"]]
                x1, y1 = pos[edge["target"]]
                opacity = 0.15 + 0.55 * (edge["weight"] / max_w)
                width = 0.6 + 2.8 * (edge["weight"] / max_w)
                edge_traces.append(
                    go.Scatter(
                        x=[x0, x1, None], y=[y0, y1, None],
                        mode="lines",
                        line=dict(width=width, color=f"rgba(100,120,200,{opacity})"),
                        hoverinfo="none",
                        showlegend=False,
                    )
                )

            # Node trace
            max_freq = max((n["frequency"] for n in visible_nodes), default=1)
            node_x = [pos[n["id"]][0] for n in visible_nodes]
            node_y = [pos[n["id"]][1] for n in visible_nodes]
            node_sizes = [14 + 34 * (n["frequency"] / max_freq) for n in visible_nodes]
            node_labels = [n["id"] if n["id"] in label_ids else "" for n in visible_nodes]
            node_hover = [
                f"<b>{n['id']}</b><br>Frequency: {n['frequency']}<br>Connections: {n['degree']}"
                for n in visible_nodes
            ]

            node_trace = go.Scatter(
                x=node_x, y=node_y,
                mode="markers+text",
                text=node_labels,
                textposition="top center",
                textfont=dict(size=9, color="white"),
                marker=dict(
                    size=node_sizes,
                    color=[n["frequency"] for n in visible_nodes],
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="Frequency", thickness=10),
                    line=dict(width=1, color="rgba(255,255,255,0.3)"),
                ),
                hovertext=node_hover,
                hoverinfo="text",
                showlegend=False,
            )

            fig = go.Figure(
                data=edge_traces + [node_trace],
                layout=go.Layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,15,30,1)",
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    height=640,
                    margin=dict(l=0, r=0, t=0, b=0),
                    hoverlabel=dict(bgcolor="#1a1a2e", font_color="white"),
                )
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                f"Showing {len(visible_nodes)} of {len(nodes)} topics and "
                f"{len(visible_edges)} of {len(edges)} co-occurrence links."
            )
        else:
            st.info("No graph data available.")

        # Graph stats
        if stats:
            with st.expander("Graph Statistics"):
                col_a, col_b = st.columns(2)
                col_a.metric("Density", stats.get("density", 0))
                col_a.metric("Avg Degree", stats.get("avg_degree", 0))
                col_b.metric("Components", stats.get("num_components", 0))
                col_b.metric("Avg Edge Weight", stats.get("avg_edge_weight", 0))

                if stats.get("top_topics"):
                    st.markdown("**Most Connected Topics:**")
                    top_df = pd.DataFrame(stats["top_topics"], columns=["Topic", "Connections"])
                    st.dataframe(top_df, use_container_width=True, hide_index=True)

    # ── Tab 2: Gaps ───────────────────────────────────────────
    with tab2:
        st.markdown("### Detected Research Gaps")
        st.caption(
            "Prioritized topic pairs that are common enough to matter but only weakly appear together "
            "in the fetched papers."
        )

        gaps = result["gaps"]
        if not gaps:
            st.info("No significant gaps detected. Try increasing the number of papers.")
        else:
            filtered = _rank_display_gaps(gaps, limit=6)
            if not filtered:
                st.info("No high-quality gaps passed the readability filter. Try increasing the document count.")

            st.caption(f"Showing the top {len(filtered)} non-repetitive gaps.")

            for i, g in enumerate(filtered, 1):
                score = g["gap_score"]
                score_class = "gap-score-high" if score > 0.7 else ("gap-score-med" if score > 0.4 else "gap-score-low")
                badge_class = {
                    "weak_edge": "badge-weak",
                    "missing_edge": "badge-missing",
                    "isolated_pair": "badge-iso",
                }.get(g["gap_type"], "badge-weak")

                badge_label = {
                    "weak_edge": "⚠️ Weak Co-occurrence",
                    "missing_edge": "❌ Never Co-studied",
                    "isolated_pair": "🏝️ Isolated Topic",
                }.get(g["gap_type"], g["gap_type"])

                topic_a = html.escape(g["topic_a"])
                topic_b = html.escape(g["topic_b"])
                gap_key = _gap_key(g)
                st.markdown(
                    f"""
                    <div class="gap-card">
                        <span class="{score_class}">Priority: {score:.2f}</span>
                        &nbsp;
                        <span class="badge {badge_class}">{badge_label}</span>
                        <h3 style="margin: 0.5rem 0; color: #f3f4f6;">
                            {topic_a} &nbsp;↔&nbsp; {topic_b}
                        </h3>
                        <p style="color:#b8bfd8; margin:0.4rem 0;">
                            <b>Groq relevance check:</b> {html.escape(g.get('validation_reason') or 'Marked relevant for this corpus.')}
                        </p>
                        <p style="color: #9ca3af; margin:0;">
                            Co-occurrences: <b>{g['cooccurrence_count']}</b> &nbsp;|&nbsp;
                            Papers mentioning {topic_a}: <b>{len(g['papers_with_a'])}</b> &nbsp;|&nbsp;
                            Papers mentioning {topic_b}: <b>{len(g['papers_with_b'])}</b>
                        </p>
                        <h5 style="margin:0.7rem 0 0.2rem;color:#d1d5db;">Evidence</h5>
                        <small style="color: #9ca3af;">
                            {topic_a}: {_format_titles(g['papers_with_a'])}<br>
                            {topic_b}: {_format_titles(g['papers_with_b'])}
                        </small>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if st.button("Explain this gap with Groq", key=f"explain_{gap_key}_{i}"):
                    with st.spinner("Fetching context and asking Groq to explain this gap..."):
                        try:
                            st.session_state.setdefault("gap_explanations", {})
                            st.session_state["gap_explanations"][gap_key] = _explain_selected_gap(result, g)
                        except Exception as e:
                            st.error(f"Could not explain this gap: {e}")

                explanation = st.session_state.get("gap_explanations", {}).get(gap_key)
                if explanation:
                    with st.expander("Groq explanation", expanded=True):
                        if explanation.get("current_state"):
                            st.markdown("#### Current State")
                            st.markdown(explanation["current_state"])
                        if explanation.get("why_gap_exists"):
                            st.markdown("#### Why This Gap May Exist")
                            st.markdown(explanation["why_gap_exists"])
                        if explanation.get("intersection_potential"):
                            st.markdown("#### Intersection Potential")
                            st.markdown(explanation["intersection_potential"])
                        if explanation.get("research_directions"):
                            st.markdown("#### Research Directions")
                            for j, rd in enumerate(explanation["research_directions"], 1):
                                st.markdown(f"**{j}.** {rd}")
                        if explanation.get("challenges"):
                            st.markdown("#### Challenges")
                            st.markdown(explanation["challenges"])

            # Gaps as table
            if filtered:
                with st.expander("View selected gaps as table"):
                    df = pd.DataFrame(filtered)[["topic_a", "topic_b", "gap_score", "gap_type", "cooccurrence_count"]]
                    df.columns = ["Topic A", "Topic B", "Priority", "Type", "Co-occurrences"]
                    st.dataframe(df, use_container_width=True, hide_index=True)

    # ── Tab 3: Papers ─────────────────────────────────────────
    with tab3:
        st.markdown("### Analyzed Papers")
        papers = result["papers"]

        search_filter = st.text_input("Filter papers", placeholder="Search by title or author...")
        filtered_papers = [
            p for p in papers
            if not search_filter or search_filter.lower() in p["title"].lower()
            or any(search_filter.lower() in a.lower() for a in p.get("authors", []))
        ]

        st.caption(f"Showing {len(filtered_papers)} of {len(papers)} papers")

        for paper in filtered_papers:
            with st.expander(f"📄 {paper['title']} ({paper['year']})"):
                st.markdown(f"**Authors:** {', '.join(paper.get('authors', []))}")
                st.markdown(f"**ArXiv ID:** `{paper['arxiv_id']}`")
                if paper.get("url"):
                    st.markdown(f"[📎 View on ArXiv]({paper['url']})")

                # Show topics for this paper
                enriched = next(
                    (e for e in result["enriched_papers"] if e["arxiv_id"] == paper["arxiv_id"]),
                    None
                )
                if enriched and enriched.get("topics"):
                    st.markdown("**Extracted Topics:**")
                    topic_html = " ".join([
                        f'<span style="background:#2a2a4e;padding:2px 8px;border-radius:12px;'
                        f'font-size:0.8rem;margin:2px;display:inline-block;">{t}</span>'
                        for t in enriched["topics"]
                    ])
                    st.markdown(topic_html, unsafe_allow_html=True)

    # ── Export ────────────────────────────────────────────────
    st.markdown("---")
    col_exp1, col_exp2 = st.columns(2)
    with col_exp1:
        json_str = json.dumps(result, indent=2)
        st.download_button(
            "⬇️ Download Full Results (JSON)",
            data=json_str,
            file_name=f"gaps_{result['query'].replace(' ', '_')[:30]}.json",
            mime="application/json",
            use_container_width=True,
        )
    with col_exp2:
        if result["gaps"]:
            gaps_df = pd.DataFrame(result["gaps"])[
                ["topic_a", "topic_b", "gap_score", "gap_type", "cooccurrence_count"]
            ]
            gaps_df.columns = ["Topic A", "Topic B", "Gap Score", "Type", "Co-occurrences"]
            st.download_button(
                "⬇️ Download Gaps (CSV)",
                data=gaps_df.to_csv(index=False),
                file_name="research_gaps.csv",
                mime="text/csv",
                use_container_width=True,
            )

