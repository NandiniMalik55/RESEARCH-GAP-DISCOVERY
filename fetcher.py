"""
fetcher.py
----------
Fetches papers from ArXiv and returns structured paper dicts.
Optionally downloads full PDFs and extracts text.
"""

import arxiv
import PyPDF2
import requests
import tempfile
import os
import time
from dataclasses import dataclass, field
from config import MAX_PAPERS, ABSTRACTS_ONLY


@dataclass
class Paper:
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    year: int
    url: str
    full_text: str = ""       # populated if ABSTRACTS_ONLY=False
    categories: list[str] = field(default_factory=list)


def fetch_papers(query: str, max_results: int = MAX_PAPERS) -> list[Paper]:
    """
    Search ArXiv and return Paper objects.
    Downloads PDFs if ABSTRACTS_ONLY is False.
    """
    print(f"[fetcher] Searching ArXiv for: '{query}' ({max_results} papers)")

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    client = arxiv.Client(page_size=max_results, delay_seconds=3, num_retries=3)

    papers = []
    for result in client.results(search):
        paper = Paper(
            arxiv_id=result.entry_id.split("/")[-1],
            title=result.title,
            authors=[str(a) for a in result.authors],
            abstract=result.summary.replace("\n", " "),
            year=result.published.year,
            url=result.pdf_url,
            categories=result.categories,
        )

        if not ABSTRACTS_ONLY:
            paper.full_text = _download_pdf_text(result.pdf_url, paper.arxiv_id)
            time.sleep(0.5)   # be polite to ArXiv

        papers.append(paper)
        print(f"  ✓ {paper.title[:70]}...")

    print(f"[fetcher] Fetched {len(papers)} papers.")
    return papers


def _download_pdf_text(pdf_url: str, arxiv_id: str) -> str:
    """Download a PDF and extract its text. Returns empty string on failure."""
    try:
        response = requests.get(pdf_url, timeout=20)
        response.raise_for_status()

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(response.content)
            tmp_path = tmp.name

        text = _extract_pdf_text(tmp_path)
        os.unlink(tmp_path)
        return text

    except Exception as e:
        print(f"  [fetcher] PDF download failed for {arxiv_id}: {e}")
        return ""


def _extract_pdf_text(pdf_path: str) -> str:
    """Extract text from a PDF file using PyPDF2."""
    text_parts = []
    try:
        with open(pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                try:
                    text_parts.append(page.extract_text() or "")
                except Exception:
                    continue
    except Exception as e:
        print(f"  [fetcher] PDF parse error: {e}")
    return " ".join(text_parts)
