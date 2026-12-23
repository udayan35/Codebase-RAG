"""Retrieval eval: recall@k per mode on a labelled question set.
Usage: python eval.py <repo_dir> examples/eval_requests.json [k]
Each item: {"q": "...", "files": ["path/that/should/be/retrieved.py"]}"""
import json
import os
import sys

from app.index import Index, get_embedder
from app.retrieve import search


def _normalized_path(path):
    path = path.replace("\\", os.sep).replace("/", os.sep)
    return os.path.normcase(os.path.normpath(path))


repo, qfile = sys.argv[1], sys.argv[2]
k = int(sys.argv[3]) if len(sys.argv) > 3 else 5
embedder = get_embedder()
idx = Index.build(repo, embedder)
items = json.load(open(qfile, encoding="utf-8"))
modes = ["bm25"] + (["dense", "hybrid"] if idx.emb is not None else [])
print(f"{len(idx.chunks)} chunks, {len(items)} questions, k={k}")
for mode in modes:
    hit = 0
    for it in items:
        hits, _ = search(idx, it["q"], k, mode, embedder)
        expected = {_normalized_path(path) for path in it["files"]}
        hit += any(_normalized_path(h["path"]) in expected for h in hits)
    print(f"{mode:7s} recall@{k} = {hit}/{len(items)} = {hit/len(items):.2f}")
