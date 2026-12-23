import os

from .retrieve import search


def is_overview_question(question):
    q = question.lower()
    overview_terms = (
        "architect", "overall", "overview", "functionality", "functionalities", "feature",
        "component", "purpose", "capabilities", "project structure", "how does the project work",
        "how is this project", "what does this project", "what does the project",
        "explain this project", "explain the project", "describe this project", "describe the project",
        "what does this app", "what does the app", "explain this app", "explain the app",
        "describe this app", "describe the app", "main purpose", "project purpose",
        "how does this app", "how does the app",
    )
    return any(term in q for term in overview_terms)


def retrieve_context(idx, question, mode, embedder, k=6, scope="auto"):
    overview_mode = scope == "overview" or (
        scope == "auto" and is_overview_question(question)
    )
    search_query = question
    if overview_mode:
        search_query += " architecture components entry points modules features"
    hits, confident = search(
        idx, search_query, 18 if overview_mode else k, mode, embedder,
        pool=80 if overview_mode else 30,
    )
    if overview_mode:
        diverse, seen_paths = [], set()
        for hit in hits:
            path = hit["path"]
            if path not in seen_paths:
                diverse.append(hit)
                seen_paths.add(path)
            if len(diverse) == 10:
                break
        if len(diverse) < 10:
            selected = {id(hit) for hit in diverse}
            diverse.extend(hit for hit in hits if id(hit) not in selected)
            diverse = diverse[:10]
        hits = diverse
        if not hits:
            ordered_chunks = sorted(
                enumerate(idx.chunks),
                key=lambda item: (
                    0 if os.path.basename(item[1]["path"]).lower().startswith("readme") else
                    1 if item[1].get("symbol") == "module" else 2,
                    item[1]["path"],
                ),
            )
            hits = [dict(chunk, id=chunk_id) for chunk_id, chunk in ordered_chunks[:10]]
    return hits, confident, overview_mode
