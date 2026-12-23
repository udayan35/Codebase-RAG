"""Index = chunks + BM25 + optional dense embeddings. Persisted under data/indexes/<name>/."""
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunker import chunk_repo, tokenize


OVERVIEW_FILES = {
    "readme.md", "readme.rst", "readme.txt", "pyproject.toml", "requirements.txt",
    "package.json", "cargo.toml", "go.mod", "dockerfile", "makefile", "setup.py",
    "setup.cfg", "pom.xml", "build.gradle", "composer.json",
}


def build_project_overview(root, chunks):
    """Create a bounded, deterministic map of project docs, files, and Python symbols."""
    root = Path(root)
    paths = sorted({chunk["path"].replace("\\", "/") for chunk in chunks})
    counts = Counter(path.split("/", 1)[0] if "/" in path else "(root)" for path in paths)
    lines = ["Repository file map:", *(f"- {folder}/: {count} indexed files" for folder, count in sorted(counts.items()))]

    readme = next((path for path in paths if Path(path).name.lower() in {
        "readme.md", "readme.rst", "readme.txt"
    }), None)
    if readme:
        try:
            text = (root / readme).read_text(encoding="utf-8")
            lines.extend(["", f"Project documentation ({readme}):", text[:6000]])
        except (OSError, UnicodeDecodeError):
            pass

    grouped = defaultdict(set)
    for chunk in chunks:
        if chunk.get("symbol") and chunk["symbol"] != "module":
            grouped[chunk["path"].replace("\\", "/")].add(chunk["symbol"])

    lines.extend(["", "Indexed source files and symbols:"])
    for path in paths[:180]:
        symbols = sorted(grouped[path])
        suffix = f" - symbols: {', '.join(symbols[:12])}" if symbols else ""
        lines.append(f"- {path}{suffix}")
    if len(paths) > 180:
        lines.append(f"- ... {len(paths) - 180} additional indexed files")

    important = [path for path in paths if Path(path).name.lower() in OVERVIEW_FILES]
    if important:
        lines.extend(["", "Project configuration:"])
        remaining = 6000
        for path in important[:8]:
            try:
                text = (root / path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            text = text[:min(1800, remaining)]
            if text:
                lines.extend([f"\n--- {path} ---", text])
                remaining -= len(text)
            if remaining <= 0:
                break

    return "\n".join(lines)[:18000]


def get_embedder():
    """Local sentence-transformers model if installed (set EMBED_MODEL=none to disable)."""
    name = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    if name == "none":
        return None
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(name)
    except Exception:
        return None
    prefix = "Represent this sentence for searching relevant passages: "

    def embed(texts, query=False):
        if query:
            texts = [prefix + t for t in texts]
        return np.asarray(model.encode(texts, normalize_embeddings=True, batch_size=32))
    return embed


class Index:
    def __init__(self, chunks, emb=None, overview=""):
        self.chunks, self.emb = chunks, emb
        self.overview = overview
        self.tokens = [tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.tokens)

    @classmethod
    def build(cls, root, embedder=None):
        chunks = chunk_repo(root)
        if not chunks:
            raise ValueError("No supported source files found.")
        emb = embedder([c["text"] for c in chunks]) if embedder else None
        return cls(chunks, emb, build_project_overview(root, chunks))

    def save(self, d):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(self.chunks, f)
        with open(os.path.join(d, "overview.txt"), "w", encoding="utf-8") as f:
            f.write(self.overview)
        if self.emb is not None:
            np.save(os.path.join(d, "emb.npy"), self.emb)
        else:
            emb_path = os.path.join(d, "emb.npy")
            if os.path.exists(emb_path):
                os.remove(emb_path)

    @classmethod
    def load(cls, d, root=None):
        with open(os.path.join(d, "chunks.json"), encoding="utf-8") as f:
            chunks = json.load(f)
        p = os.path.join(d, "emb.npy")
        overview_path = os.path.join(d, "overview.txt")
        if os.path.exists(overview_path):
            with open(overview_path, encoding="utf-8") as f:
                overview = f.read()
        else:
            overview = build_project_overview(root or d, chunks)
            with open(overview_path, "w", encoding="utf-8") as f:
                f.write(overview)
        return cls(chunks, np.load(p) if os.path.exists(p) else None, overview)
