"""
corpus.py — Corpus ingestion pipeline.

Walks data/hackerrank/, data/claude/, data/visa/, reads every
.txt/.md/.html/.json file, cleans and chunks the text, tags each
chunk with its company, and returns the chunk list.

Usage:
    python corpus.py           # print summary and exit
    from corpus import load    # import for use in other modules
"""

import os
import re
import json
import pathlib
from typing import NamedTuple

from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SUPPORTED_EXTS = {".txt", ".md", ".html", ".json"}

COMPANY_MAP = {
    "hackerrank": "HackerRank",
    "claude": "Claude",
    "visa": "Visa",
}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
class Chunk(NamedTuple):
    chunk_id: str       # "<relative_path>#<chunk_index>"
    company: str        # HackerRank | Claude | Visa | Unknown
    source_file: str    # absolute path
    text: str           # cleaned chunk text


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------
_YAML_FRONT = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)
_HTML_TAG   = re.compile(r"<[^>]+>")
_MD_IMAGE   = re.compile(r"!\[.*?\]\([^)]*\)")   # ![alt](url)
_MD_LINK    = re.compile(r"\[([^\]]+)\]\([^)]*\)")  # [text](url) -> text
_MD_CODE    = re.compile(r"`[^`]+`")              # inline code
_MD_FENCE   = re.compile(r"```.*?```", re.DOTALL) # fenced code blocks
_WHITESPACE = re.compile(r"[ \t]+")
_MULTI_NL   = re.compile(r"\n{3,}")


def _strip_yaml_frontmatter(text: str) -> str:
    """Remove the YAML front-matter block (--- ... ---) from the top of a string."""
    return _YAML_FRONT.sub("", text, count=1)


def _strip_html(text: str) -> str:
    """Replace every HTML tag with a space."""
    return _HTML_TAG.sub(" ", text)


def _clean_markdown(text: str) -> str:
    """Strip fenced code blocks, images, links, and inline code from Markdown text."""
    text = _MD_FENCE.sub(" ", text)
    text = _MD_IMAGE.sub(" ", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _MD_CODE.sub(" ", text)
    return text


def clean_text(raw: str, ext: str) -> str:
    """
    Return a plain-text version of *raw* appropriate for *ext*.

    .md  — strips YAML front-matter, HTML tags, and Markdown syntax.
    .html — strips all HTML tags.
    .json — flattens key/value text by removing JSON punctuation.
    All formats: collapses whitespace and removes excessive blank lines.
    """
    text = raw
    if ext == ".md":
        text = _strip_yaml_frontmatter(text)
        text = _strip_html(text)
        text = _clean_markdown(text)
    elif ext == ".html":
        text = _strip_html(text)
    elif ext == ".json":
        # flatten JSON to space-separated values
        try:
            obj = json.loads(text)
            text = json.dumps(obj, indent=None, ensure_ascii=False)
            text = re.sub(r'[{}\[\]",:]+', " ", text)
        except (json.JSONDecodeError, ValueError):
            pass
    # normalize whitespace
    text = _WHITESPACE.sub(" ", text)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def _chunk_words(words: list[str], size: int, overlap: int) -> list[list[str]]:
    """Split *words* into overlapping windows of *size* with *overlap* words of stride."""
    chunks = []
    step = size - overlap
    i = 0
    while i < len(words):
        chunks.append(words[i: i + size])
        if i + size >= len(words):
            break
        i += step
    return chunks


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split *text* into overlapping word-count chunks and return as a list of strings."""
    words = text.split()
    if not words:
        return []
    raw_chunks = _chunk_words(words, size, overlap)
    return [" ".join(c) for c in raw_chunks]


# ---------------------------------------------------------------------------
# Company detection
# ---------------------------------------------------------------------------
def detect_company(file_path: pathlib.Path) -> str:
    """Return the company name (HackerRank/Claude/Visa) inferred from the file path."""
    parts = file_path.parts
    for part in parts:
        key = part.lower()
        if key in COMPANY_MAP:
            return COMPANY_MAP[key]
    return "Unknown"


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------
def load(data_dir: pathlib.Path = DATA_DIR) -> list[Chunk]:
    """
    Walk *data_dir*, clean and chunk every supported file, return a flat list of Chunk objects.

    Files that cannot be read are silently skipped; empty files produce no chunks.
    """
    chunks: list[Chunk] = []
    files_loaded = 0
    errors = 0

    for root, _, files in os.walk(data_dir):
        for fname in files:
            fpath = pathlib.Path(root) / fname
            ext = fpath.suffix.lower()
            if ext not in SUPPORTED_EXTS:
                continue
            try:
                raw = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                errors += 1
                continue

            text = clean_text(raw, ext)
            if not text:
                continue

            company = detect_company(fpath)
            rel = str(fpath.relative_to(data_dir))
            file_chunks = chunk_text(text)
            files_loaded += 1

            for idx, chunk_text_ in enumerate(file_chunks):
                chunk = Chunk(
                    chunk_id=f"{rel}#{idx}",
                    company=company,
                    source_file=str(fpath),
                    text=chunk_text_,
                )
                chunks.append(chunk)

    return chunks


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def print_summary(chunks: list[Chunk]) -> None:
    """Print a human-readable summary of the loaded corpus: file counts and chunk counts per company."""
    from collections import Counter
    company_chunks = Counter(c.company for c in chunks)
    company_files: dict[str, set[str]] = {}
    for c in chunks:
        company_files.setdefault(c.company, set()).add(c.source_file)

    total_files = len({c.source_file for c in chunks})
    total_chunks = len(chunks)

    print("=" * 60)
    print("CORPUS INGESTION SUMMARY")
    print("=" * 60)
    print(f"Total files loaded : {total_files}")
    print(f"Total chunks created: {total_chunks}")
    print()
    print("Per-company breakdown:")
    print(f"  {'Company':<15} {'Files':>6}  {'Chunks':>7}")
    print(f"  {'-'*15} {'-'*6}  {'-'*7}")
    for company in sorted(company_chunks):
        files = len(company_files[company])
        ch = company_chunks[company]
        print(f"  {company:<15} {files:>6}  {ch:>7}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Loading corpus from {DATA_DIR} …")
    chunks = load()
    print_summary(chunks)
