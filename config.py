import os
from dotenv import load_dotenv

load_dotenv()

# ── Groq LLM + local embeddings ──────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ── ArXiv ────────────────────────────────────────────────────
MAX_PAPERS = 60          # papers to fetch per query
ABSTRACTS_ONLY = False   # True = faster, less rich

# ── Chunking ─────────────────────────────────────────────────
CHUNK_SIZE = 512         # characters per chunk
CHUNK_OVERLAP = 64

# ── ChromaDB ─────────────────────────────────────────────────
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "research_papers_local_embeddings"

# ── BERTopic ─────────────────────────────────────────────────
MIN_TOPIC_SIZE = 3       # minimum docs per topic cluster
NR_TOPICS = "auto"       # or set an integer like 20

# ── Graph ────────────────────────────────────────────────────
GAP_EDGE_THRESHOLD = 2   # edges with weight <= this = gap
RARE_NODE_DEGREE = 3     # nodes with degree < this = rare topic

# ── RAG ──────────────────────────────────────────────────────
RAG_TOP_K = 10           # chunks to retrieve per gap query
LLM_TEMPERATURE = 0.3
