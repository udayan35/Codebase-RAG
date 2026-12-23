"""Answer generation via the Groq API. No key -> retrieval-only mode."""
import os

import httpx

SYSTEM = (
    "Answer questions about a codebase using ONLY the numbered context chunks. "
    "Start with a direct answer, then explain with concise Markdown paragraphs or bullets as appropriate. "
    "Format code identifiers and paths with inline code. Cite factual claims inline like [1], [2]. "
    "If the context does not contain the answer, say you could not find it in the indexed code. "
    "Avoid generic introductions and repeated conclusions."
)

OVERVIEW_SYSTEM = (
    "Explain the repository at a high level using the project map and numbered source context. "
    "Describe its purpose, main components, responsibilities, and how they fit together. "
    "Use the project map for orientation, but ground claims in retrieved source chunks and cite them "
    "inline like [1], [2]. Mention file paths. Separate confirmed details from reasonable inferences; "
    "do not invent components that are not in the context. Organize the answer with short Markdown "
    "headings, concise paragraphs, and bullets for component lists or request flows. Use inline code "
    "for identifiers and paths. Avoid repeating the same point in a conclusion."
)

FLOW_SYSTEM = (
    "Explain the request execution flow using ONLY the numbered context chunks. "
    "Start at the likely entry point and follow supported calls toward retrieval, processing, "
    "and the response. Cite each step inline like [1]. Explain what data or result passes "
    "between steps when the code shows it. Distinguish conditional branches and do not imply "
    "an exact runtime order for independent calls. Treat this as static analysis, not proof "
    "of runtime behavior; call out gaps when a hop is not present in the context. Use concise "
    "Markdown headings or numbered steps, and inline code for paths and identifiers."
)

CONTEXT_CHAR_LIMIT = 12000
OVERVIEW_CHAR_LIMIT = 5200
OVERVIEW_CHUNK_LIMIT = 1000
FOCUSED_CHUNK_LIMIT = 1800


def _overview_excerpt(overview):
    lines = overview.splitlines()
    doc_start = next(
        (i for i, line in enumerate(lines) if line.startswith("Project documentation (")),
        len(lines),
    )
    source_start = next(
        (i for i, line in enumerate(lines) if line == "Indexed source files and symbols:"),
        len(lines),
    )
    config_start = next(
        (i for i, line in enumerate(lines) if line == "Project configuration:"),
        len(lines),
    )

    header_end = min(doc_start, source_start, config_start)
    header = "\n".join(lines[:header_end])
    docs = "\n".join(lines[doc_start + 1:source_start]) if doc_start < source_start else ""
    sources = "\n".join(lines[source_start + 1:config_start]) if source_start < config_start else ""
    config = "\n".join(lines[config_start + 1:]) if config_start < len(lines) else ""
    sections = [
        ("Repository map", header, 500),
        ("Project documentation", docs, 1500),
        ("Indexed files and symbols", sources, 2300),
        ("Project configuration", config, 800),
    ]

    result, remaining = [], OVERVIEW_CHAR_LIMIT
    for title, text, section_limit in sections:
        if not text or remaining <= len(title) + 2:
            continue
        excerpt = text[:min(section_limit, remaining - len(title) - 2)]
        result.append(f"{title}:\n{excerpt}")
        remaining -= len(result[-1]) + 2
    if not result:
        return overview[:OVERVIEW_CHAR_LIMIT]
    return "\n\n".join(result)


def _build_context(hits, overview="", history=None):
    parts = []
    remaining = CONTEXT_CHAR_LIMIT
    if overview:
        overview_text = _overview_excerpt(overview)
        section = f"Repository map (orientation; source chunks are evidence):\n{overview_text}\n\n"
        parts.append(section)
        remaining -= len(section)

    if history:
        prior = "\n".join(
            f"{message['role']}: {message['content'][:300]}"
            for message in history[-6:]
        )[-1400:]
        section = f"Recent conversation for interpreting follow-ups:\n{prior}\n\n"
        section = section[:remaining]
        parts.append(section)
        remaining -= len(section)

    chunk_limit = OVERVIEW_CHUNK_LIMIT if overview else FOCUSED_CHUNK_LIMIT
    for number, hit in enumerate(hits, 1):
        prefix = f"[{number}] "
        available = min(chunk_limit, remaining - len(prefix))
        if available <= 0:
            break
        text = hit["text"]
        if len(text) > available:
            marker = "\n...[excerpt shortened to fit Groq request limit]"
            text = text[:max(0, available - len(marker))] + marker[:available]
        part = f"{prefix}{text}\n\n"
        parts.append(part)
        remaining -= len(part)
    return "".join(parts).rstrip()


def rewrite_followup(question, history):
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return question
    prior = "\n".join(
        f"{message['role']}: {message['content'][:500]}"
        for message in history[-6:]
    )[-2400:]
    r = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        timeout=30,
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            "max_completion_tokens": 120,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Rewrite the latest user message as a standalone codebase search query using "
                        "conversation history only to resolve references. Return only the query; do not answer."
                    ),
                },
                {"role": "user", "content": f"Conversation:\n{prior}\n\nLatest message: {question}"},
            ],
        },
    )
    r.raise_for_status()
    rewritten = r.json()["choices"][0]["message"]["content"].strip()
    return rewritten or question


def answer(question, hits, overview="", history=None, flow=False):
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None

    ctx = _build_context(hits, overview, history)
    r = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        timeout=60,
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            "max_completion_tokens": 900 if overview else 800,
            "messages": [
                {
                    "role": "system",
                    "content": FLOW_SYSTEM if flow else OVERVIEW_SYSTEM if overview else SYSTEM,
                },
                {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"},
            ],
        },
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]