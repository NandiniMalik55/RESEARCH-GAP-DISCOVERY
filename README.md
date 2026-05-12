# 🔬 Research Gap Finder

Discover underexplored intersections in academic literature using:
- **spaCy** — fine-grained noun phrase & entity extraction per paper
- **BERTopic** — semantic topic clustering across the corpus
- **NetworkX** — co-occurrence graph + gap detection
- **RAG** (ChromaDB + Groq) — grounded gap explanations

---

## Project Structure

```
research_gap_finder/
├── app.py               # Streamlit frontend
├── pipeline.py          # Orchestrates full pipeline (also CLI)
├── fetcher.py           # ArXiv paper fetching + PDF extraction
├── embeddings.py        # Local SentenceTransformer embeddings
├── ingestion.py         # Chunking + embedding + ChromaDB storage (RAG store)
├── topic_extractor.py   # spaCy + BERTopic topic extraction
├── graph_builder.py     # Co-occurrence graph + gap detection (NetworkX)
├── gap_explainer.py     # RAG retrieval + Groq gap explanation
├── config.py            # All config in one place
├── requirements.txt
└── .env.example
```

---

## Setup

### 1. Clone / extract and create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download spaCy model

```bash
python -m spacy download en_core_web_sm
```

### 4. Set your Groq API key

```bash
cp .env.example .env
# Edit .env and add your key:
# GROQ_API_KEY=gsk_...
```

---

## Running

### Streamlit UI (recommended)

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.  
Type a research topic, choose the number of arXiv documents to fetch, and click **Analyze**.

### CLI

```bash
python pipeline.py "federated learning privacy" --papers 40 --gaps 10 --explain 3
```

Results are saved to `./cache/<query_slug>.json`.

---

## How the Gap Detection Works

```
ArXiv Papers
     ↓
Chunk + Embed → ChromaDB          ← RAG Store
     ↓
spaCy: noun phrases per paper
BERTopic: semantic clusters across corpus
     ↓
Combined topic list per paper
     ↓
NetworkX co-occurrence graph
  - Node = topic
  - Edge weight = papers they appear together in
     ↓
Gap Detection (3 strategies):
  1. Weak edges     → topics that rarely appear together
  2. Missing edges  → frequent topics that NEVER appear together
  3. Isolated nodes → topics with very few connections
     ↓
RAG Explanation (for top N gaps):
  - Query ChromaDB with triple-query strategy
  - Re-rank chunks (boost chunks mentioning both topics)
  - Groq explains gap + suggests research directions
```

---

## Config Reference (`config.py`)

| Setting | Default | Description |
|---|---|---|
| `MAX_PAPERS` | 60 | Papers fetched per query |
| `ABSTRACTS_ONLY` | False | True = skip PDF download (faster) |
| `CHUNK_SIZE` | 512 | Characters per chunk |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | Local SentenceTransformer model for ChromaDB |
| `LLM_MODEL` | llama-3.3-70b-versatile | Groq chat model for explanations |
| `MIN_TOPIC_SIZE` | 3 | Min docs per BERTopic cluster |
| `GAP_EDGE_THRESHOLD` | 2 | Edge weight ≤ this = gap candidate |
| `RAG_TOP_K` | 10 | Chunks retrieved per gap query |
| `LLM_TEMPERATURE` | 0.3 | Lower = more factual explanations |

---

## Tips

- Start with **Abstracts Only** mode for faster iteration — full PDFs take longer but give richer topics
- If BERTopic finds too few topics, reduce `MIN_TOPIC_SIZE` in `config.py`
- The first run downloads SentenceTransformer weights (~90MB) — subsequent runs are fast
- Results are cached to `./cache/` — re-running the same query skips re-fetching
