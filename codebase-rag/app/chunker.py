"""Code-aware chunking: Python by function/class (ast), everything else by line windows."""
import ast
import os
import re

SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build", ".next", "target", ".idea"}
LANGS = {".py": "python", ".js": "javascript", ".jsx": "javascript", ".ts": "typescript", ".tsx": "typescript",
         ".java": "java", ".go": "go", ".rs": "rust", ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp",
         ".cs": "csharp", ".php": "php", ".rb": "ruby", ".swift": "swift", ".kt": "kotlin", ".kts": "kotlin",
         ".scala": "scala", ".dart": "dart", ".ex": "elixir", ".exs": "elixir", ".lua": "lua", ".pl": "perl",
         ".html": "html", ".htm": "html", ".css": "css", ".json": "json", ".yaml": "yaml", ".yml": "yaml",
         ".toml": "toml", ".xml": "xml", ".sql": "sql", ".sh": "shell", ".bash": "shell", ".ps1": "powershell",
         ".md": "markdown", ".mdx": "markdown", ".rst": "rst"}
MAX_BYTES, WINDOW, OVERLAP, MAX_DEF_LINES = 200_000, 60, 10, 120


def iter_files(root):
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            p = os.path.join(dirpath, f)
            if ext in LANGS and os.path.getsize(p) <= MAX_BYTES:
                yield p, LANGS[ext]


def _mk(path, lang, lines, start, end, symbol):
    body = "\n".join(lines[start - 1:end])
    return {"path": path, "lang": lang, "start": start, "end": end, "symbol": symbol,
            "text": f"# {path}:{start}-{end} {symbol}\n{body}"}


def _windows(path, lang, lines, symbol="", offset=1):
    out, i = [], 0
    while i < len(lines):
        j = min(i + WINDOW, len(lines))
        if any(l.strip() for l in lines[i:j]):
            out.append(_mk(path, lang, lines, offset + i, offset + j - 1, symbol))
        if j == len(lines):
            break
        i = j - OVERLAP
    return out


def _chunk_python(path, src, lines):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return _windows(path, "python", lines)
    chunks, covered = [], set()

    def add(node, symbol):
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        end = node.end_lineno
        covered.update(range(start, end + 1))
        if end - start + 1 > MAX_DEF_LINES:  # huge def: window it
            chunks.extend(_windows(path, "python", lines[start - 1:end], symbol, start))
        else:
            chunks.append(_mk(path, "python", lines, start, end, symbol))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node, node.name)
        elif isinstance(node, ast.ClassDef):
            methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if node.end_lineno - node.lineno + 1 <= MAX_DEF_LINES or not methods:
                add(node, node.name)
            else:  # big class: header chunk + one chunk per method
                first = min(m.lineno for m in methods)
                chunks.append(_mk(path, "python", lines, node.lineno, first - 1, node.name))
                covered.update(range(node.lineno, first))
                for m in methods:
                    add(m, f"{node.name}.{m.name}")
    run_start = None
    for i in range(1, len(lines) + 2):
        if i <= len(lines) and i not in covered:
            if run_start is None:
                run_start = i
        elif run_start is not None:
            chunks.extend(_windows(path, "python", lines[run_start - 1:i - 1], "module", run_start))
            run_start = None
    return chunks


def chunk_repo(root):
    chunks = []
    for p, lang in iter_files(root):
        try:
            src = open(p, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        rel, lines = os.path.relpath(p, root), src.splitlines()
        if lang == "python":
            chunks.extend(_chunk_python(rel, src, lines))
        else:
            chunks.extend(_windows(rel, lang, lines))
    return chunks


def tokenize(text):
    """Identifier-aware tokens: verifyJWT -> verifyjwt, verify, jwt; snake_case split too."""
    toks = []
    for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        low = w.lower()
        toks.append(low)
        parts = [p for p in re.split(r"_+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", w) if p]
        if len(parts) > 1:
            toks.extend(p.lower() for p in parts)
    return toks
