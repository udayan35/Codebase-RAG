import ast
import re
from collections import defaultdict, deque

from .retrieve import search


FLOW_INTENT = re.compile(
    r"\b(?:request|api|endpoint|route)\b.{0,80}\b(?:flow|trace|handled|handle|path|sequence)\b"
    r"|\bflow\b.{0,80}\b(?:request|api|endpoint|route)\b"
    r"|\b(?:trace|follow)\b.{0,80}\b(?:request|api|call|execution)\b",
    re.IGNORECASE,
)
ENTRYPOINT = re.compile(
    r"@\s*[\w.]+\.(?:get|post|put|delete|patch|route|websocket)\s*\("
    r"|\b(?:app|router|server)\.(?:get|post|put|delete|patch|route)\s*\("
    r"|\b(?:add_url_rule|RequestMapping|urlpatterns)\b",
    re.IGNORECASE,
)
MAX_FLOW_CHUNKS = 8
MAX_CALL_DEPTH = 3


def is_request_flow_question(question):
    return bool(FLOW_INTENT.search(question))


def _parsed_tree(chunk):
    try:
        return ast.parse(chunk["text"])
    except (SyntaxError, TypeError):
        return None


def _import_bindings(chunk):
    tree = _parsed_tree(chunk)
    if tree is None:
        return {}, {}
    path_parts = chunk["path"].replace("\\", "/").split("/")
    module_parts = path_parts[:-1]
    package_parts = module_parts
    imported_modules = {}
    imported_symbols = {}

    def imported_module(level, module):
        base = package_parts[:max(0, len(package_parts) - level + 1)] if level else []
        return ".".join(base + (module.split(".") if module else []))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                imported_modules[bound] = alias.name if alias.asname else bound
        elif isinstance(node, ast.ImportFrom):
            target_module = imported_module(node.level, node.module)
            for alias in node.names:
                if node.module is None:
                    imported_modules[alias.asname or alias.name] = ".".join(
                        part for part in (target_module, alias.name) if part
                    )
                else:
                    imported_symbols[alias.asname or alias.name] = (
                        target_module, alias.name,
                    )
    return imported_modules, imported_symbols


def _called_names(chunk, module_imports=None):
    if chunk.get("lang") != "python":
        return []
    tree = _parsed_tree(chunk)
    if tree is None:
        return []
    imported_modules, imported_symbols = module_imports or ({}, {})
    imported_modules = dict(imported_modules)
    imported_symbols = dict(imported_symbols)
    local_modules, local_symbols = _import_bindings(chunk)
    imported_modules.update(local_modules)
    imported_symbols.update(local_symbols)

    path_parts = chunk["path"].replace("\\", "/").split("/")
    module_parts = path_parts[:-1]
    current_module = ".".join(module_parts)
    if path_parts[-1] != "__init__.py":
        current_module = ".".join(module_parts + [path_parts[-1][:-3]])
    references = []
    seen = set()

    class CallVisitor(ast.NodeVisitor):
        def visit_Call(self, node):
            function = node.func
            reference = None
            if isinstance(function, ast.Name):
                reference = imported_symbols.get(function.id, ("", function.id))
            elif isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name):
                base = function.value.id
                if base in imported_modules:
                    reference = (imported_modules[base], function.attr)
                elif base in {"self", "cls"} and "." in chunk.get("symbol", ""):
                    class_name = chunk["symbol"].split(".", 1)[0]
                    reference = (current_module, f"{class_name}.{function.attr}")
            if reference and reference not in seen:
                seen.add(reference)
                references.append(reference)
            self.generic_visit(node)

    CallVisitor().visit(tree)
    return references


def _is_entrypoint(chunk):
    if chunk.get("lang") != "python":
        return bool(ENTRYPOINT.search(chunk["text"]))
    try:
        tree = ast.parse(chunk["text"])
    except (SyntaxError, TypeError):
        return False

    route_names = {"get", "post", "put", "delete", "patch", "route", "websocket"}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            name = target.attr if isinstance(target, ast.Attribute) else (
                target.id if isinstance(target, ast.Name) else ""
            )
            if name.lower() in route_names:
                return True
    return False


def explain_request_flow(idx, question, mode="hybrid", embedder=None):
    """Return a bounded, entrypoint-first static call trace with source metadata."""
    candidates, confident = search(
        idx,
        question,
        k=30,
        mode=mode,
        embedder=embedder,
        pool=80,
    )
    if not candidates:
        return [], confident

    symbols = defaultdict(list)
    module_symbols = defaultdict(list)
    imports_by_path = defaultdict(lambda: ({}, {}))
    for chunk in idx.chunks:
        if chunk.get("lang") == "python":
            modules, imported = _import_bindings(chunk)
            imports_by_path[chunk["path"]][0].update(modules)
            imports_by_path[chunk["path"]][1].update(imported)
        symbol = chunk.get("symbol", "")
        if symbol and symbol != "module":
            symbols[symbol.lower()].append(chunk)
            module_parts = chunk["path"].replace("\\", "/").split("/")
            if module_parts[-1].endswith(".py"):
                module_parts[-1] = module_parts[-1][:-3]
                if module_parts[-1] == "__init__":
                    module_parts.pop()
                module_name = ".".join(module_parts)
                module_symbols[(module_name, symbol)].append(chunk)

    ranked = {
        (chunk["path"], chunk["start"], chunk["end"], chunk.get("symbol", "")): rank
        for rank, chunk in enumerate(candidates)
    }

    def key(chunk):
        return chunk["path"], chunk["start"], chunk["end"], chunk.get("symbol", "")

    entrypoints = [chunk for chunk in candidates if _is_entrypoint(chunk)]
    seeds = entrypoints[:1] or candidates[:2]
    queue = deque((chunk, 0) for chunk in seeds)
    visited = set()
    trace = []

    while queue and len(trace) < MAX_FLOW_CHUNKS:
        chunk, depth = queue.popleft()
        chunk_key = key(chunk)
        if chunk_key in visited:
            continue
        visited.add(chunk_key)
        trace.append(chunk)
        if depth >= MAX_CALL_DEPTH:
            continue

        callees = []
        seen_callees = set()
        for module_name, name in _called_names(
            chunk, imports_by_path.get(chunk["path"]),
        ):
            if module_name:
                matches = module_symbols.get((module_name, name), ())
            else:
                matches = symbols.get(name.lower(), ())
            for callee in sorted(
                matches,
                key=lambda item: (
                    ranked.get(key(item), len(candidates)),
                    item["path"],
                    item["start"],
                ),
            ):
                if key(callee) not in seen_callees:
                    seen_callees.add(key(callee))
                    callees.append(callee)
        for callee in callees:
            if key(callee) not in visited and len(trace) + len(queue) < MAX_FLOW_CHUNKS:
                queue.append((callee, depth + 1))

    if len(trace) < MAX_FLOW_CHUNKS:
        for chunk in candidates:
            if key(chunk) not in visited:
                trace.append(chunk)
                if len(trace) == MAX_FLOW_CHUNKS:
                    break
    return trace, confident
