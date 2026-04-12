"""Knowledge graph builder for arx-research.

Two paths:
1. If graphify is installed → use graphify.graph.build()
2. If not → minimal fallback: parse files, extract structure, build NetworkX graph

The graphify path is preferred. The minimal path is a fallback.
"""

from __future__ import annotations

import ast
import json
import logging
import re
from pathlib import Path
from typing import Any

import networkx as nx

logger = logging.getLogger(__name__)

# Node / edge type constants
NODE_TYPES = {"concept", "claim", "method", "metric", "dataset", "finding",
              "gap", "assumption", "function", "class"}
EDGE_TYPES = {"supports", "contradicts", "extends", "requires", "enables",
              "is_instance_of", "competes_with", "gap_in", "calls", "contains"}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_graph(
    corpus_dir: str | Path,
    output_path: str | Path | None = None,
    engine: str = "graphify",
) -> nx.DiGraph:
    """Build a knowledge graph from a corpus directory.

    Parameters
    ----------
    corpus_dir : Directory containing corpus files.
    output_path : Where to save graph.json. Defaults to corpus_dir/../research/graph.json.
    engine : ``"graphify"`` or ``"minimal"``.

    Returns
    -------
    NetworkX DiGraph with typed nodes and edges.
    """
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    if output_path is None:
        output_path = corpus_dir.parent / "research" / "graph.json"
    output_path = Path(output_path)

    if engine == "graphify":
        graph = _build_with_graphify(corpus_dir)
    else:
        graph = _build_minimal(corpus_dir)

    # Detect communities
    _detect_communities(graph)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_graph(graph, output_path)

    logger.info(
        "Graph built: %d nodes, %d edges, saved to %s",
        graph.number_of_nodes(), graph.number_of_edges(), output_path,
    )
    return graph


def load_graph(path: str | Path) -> nx.DiGraph:
    """Load a graph from graph.json."""
    path = Path(path)
    with open(path) as f:
        data = json.load(f)
    return _from_dict(data)


def save_graph(graph: nx.DiGraph, path: str | Path) -> None:
    """Save a graph to graph.json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _to_dict(graph)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# graphify path
# ---------------------------------------------------------------------------

def _build_with_graphify(corpus_dir: Path) -> nx.DiGraph:
    """Build graph using the graphify library."""
    try:
        import graphifyy  # noqa: F401
        # Use graphify's build function
        from graphifyy.graph import build as graphify_build
        result = graphify_build(str(corpus_dir))
        if isinstance(result, nx.DiGraph):
            return result
        # If graphify returns a different format, convert
        return _convert_graphify_result(result)
    except ImportError:
        logger.warning(
            "graphify not installed, falling back to minimal graph builder"
        )
        return _build_minimal(corpus_dir)
    except Exception as exc:
        logger.warning(
            "graphify build failed (%s), falling back to minimal builder", exc
        )
        return _build_minimal(corpus_dir)


def _convert_graphify_result(result: Any) -> nx.DiGraph:
    """Convert a graphify result to a NetworkX DiGraph."""
    # Placeholder for graphify-specific conversion
    if hasattr(result, "graph"):
        return result.graph
    return nx.DiGraph()


# ---------------------------------------------------------------------------
# Minimal fallback builder
# ---------------------------------------------------------------------------

def _build_minimal(corpus_dir: Path) -> nx.DiGraph:
    """Build a minimal knowledge graph without graphify.

    Reads .md/.txt files for concepts, .py files for AST structure.
    """
    graph = nx.DiGraph()
    node_counter = 0

    for file_path in sorted(corpus_dir.rglob("*")):
        if file_path.is_dir():
            continue

        suffix = file_path.suffix.lower()
        rel_path = str(file_path.relative_to(corpus_dir))

        if suffix in (".md", ".txt"):
            node_counter = _extract_markdown(
                graph, file_path, rel_path, node_counter
            )
        elif suffix == ".py":
            node_counter = _extract_python(
                graph, file_path, rel_path, node_counter
            )
        else:
            logger.debug("Skipping unsupported file type: %s", suffix)

    return graph


def _make_node_id(counter: int) -> str:
    """Generate a node ID like node_001."""
    return f"node_{counter:03d}"


def _extract_markdown(
    graph: nx.DiGraph, file_path: Path, rel_path: str, counter: int
) -> int:
    """Extract concepts and claims from a markdown file.

    Extracts:
    - Headings as concept nodes
    - Bold terms as concept nodes
    - Lines starting with digits/bullets containing claims
    - Relationships between headings and their content
    """
    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        logger.warning("Failed to read %s: %s", file_path, exc)
        return counter

    lines = text.split("\n")
    current_heading_id: str | None = None
    current_heading_level = 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Headings → concept nodes
        heading_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            counter += 1
            nid = _make_node_id(counter)
            graph.add_node(
                nid,
                label=title,
                type="concept",
                source_file=rel_path,
                content=title,
                degree=0,
            )
            # Link to parent heading
            if current_heading_id and level > current_heading_level:
                graph.add_edge(
                    current_heading_id, nid,
                    type="contains", tag="EXTRACTED",
                )
            current_heading_id = nid
            current_heading_level = level
            continue

        # Numbered/bulleted claims
        claim_match = re.match(
            r"^(?:\d+[\.\)]\s*|-\s*|\*\s*)(.{20,})$", stripped
        )
        if claim_match:
            claim_text = claim_match.group(1).strip()
            # Determine claim type
            ctype = "claim"
            if any(kw in claim_text.lower() for kw in ("method", "algorithm", "approach", "technique")):
                ctype = "method"
            elif any(kw in claim_text.lower() for kw in ("metric", "score", "measure", "accuracy")):
                ctype = "metric"

            counter += 1
            nid = _make_node_id(counter)
            graph.add_node(
                nid,
                label=claim_text[:80],
                type=ctype,
                source_file=rel_path,
                content=claim_text,
                degree=0,
            )
            if current_heading_id:
                graph.add_edge(
                    current_heading_id, nid,
                    type="supports", tag="EXTRACTED",
                )
            continue

        # Bold terms → concept nodes
        bold_terms = re.findall(r"\*\*(.+?)\*\*", stripped)
        for term in bold_terms:
            if len(term) < 3 or len(term) > 80:
                continue
            counter += 1
            nid = _make_node_id(counter)
            graph.add_node(
                nid,
                label=term,
                type="concept",
                source_file=rel_path,
                content=term,
                degree=0,
            )
            if current_heading_id:
                graph.add_edge(
                    current_heading_id, nid,
                    type="contains", tag="EXTRACTED",
                )

    return counter


def _extract_python(
    graph: nx.DiGraph, file_path: Path, rel_path: str, counter: int
) -> int:
    """Extract structure from a Python file using the ast module.

    Extracts:
    - Class definitions as concept nodes
    - Function/method definitions as method nodes
    - Call relationships as edges
    """
    try:
        source = file_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(file_path))
    except (SyntaxError, Exception) as exc:
        logger.warning("Failed to parse %s: %s", file_path, exc)
        return counter

    # Module-level node
    counter += 1
    module_id = _make_node_id(counter)
    graph.add_node(
        module_id,
        label=file_path.stem,
        type="concept",
        source_file=rel_path,
        content=f"Python module: {file_path.stem}",
        degree=0,
    )

    func_ids: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            counter += 1
            nid = _make_node_id(counter)
            docstring = ast.get_docstring(node) or ""
            graph.add_node(
                nid,
                label=node.name,
                type="class",
                source_file=rel_path,
                content=f"class {node.name}: {docstring[:100]}",
                degree=0,
            )
            graph.add_edge(module_id, nid, type="contains", tag="EXTRACTED")
            func_ids[node.name] = nid

        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            counter += 1
            nid = _make_node_id(counter)
            docstring = ast.get_docstring(node) or ""
            graph.add_node(
                nid,
                label=node.name,
                type="method",
                source_file=rel_path,
                content=f"def {node.name}: {docstring[:100]}",
                degree=0,
            )
            graph.add_edge(module_id, nid, type="contains", tag="EXTRACTED")
            func_ids[node.name] = nid

    # Add call edges
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            caller = _get_enclosing_function(tree, node)
            callee = _get_call_name(node)
            if caller and callee and caller in func_ids and callee in func_ids:
                graph.add_edge(
                    func_ids[caller], func_ids[callee],
                    type="calls", tag="EXTRACTED",
                )

    return counter


def _get_enclosing_function(tree: ast.AST, target: ast.AST) -> str | None:
    """Find the name of the function enclosing a given AST node."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            for child in ast.walk(node):
                if child is target:
                    return node.name
    return None


def _get_call_name(node: ast.Call) -> str | None:
    """Extract the function name from a Call node."""
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


# ---------------------------------------------------------------------------
# Community detection
# ---------------------------------------------------------------------------

def _detect_communities(graph: nx.DiGraph) -> None:
    """Run community detection and annotate nodes with community IDs.

    Uses networkx greedy_modularity_communities as a portable fallback.
    Tries graspologic Leiden first if available.
    """
    if graph.number_of_nodes() == 0:
        return

    undirected = graph.to_undirected()

    # Try graspologic Leiden first
    try:
        from graspologic.partition import leiden as leiden_partition
        partition = leiden_partition(undirected)
        for node_id, comm_id in partition.items():
            if node_id in graph:
                graph.nodes[node_id]["community"] = comm_id
        logger.info("Community detection: Leiden (graspologic)")
        return
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("Leiden failed (%s), falling back to greedy modularity", exc)

    # Fallback to networkx greedy modularity
    try:
        from networkx.algorithms.community import greedy_modularity_communities
        communities = greedy_modularity_communities(undirected)
        for comm_id, members in enumerate(communities):
            for node_id in members:
                graph.nodes[node_id]["community"] = comm_id
        logger.info("Community detection: greedy_modularity (networkx)")
    except Exception as exc:
        # Last resort: single community
        logger.warning("Community detection failed (%s), assigning all to community 0", exc)
        for node_id in graph.nodes:
            graph.nodes[node_id]["community"] = 0

    # Update degree attribute
    for node_id in graph.nodes:
        graph.nodes[node_id]["degree"] = graph.degree(node_id)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def _to_dict(graph: nx.DiGraph) -> dict[str, Any]:
    """Convert a NetworkX DiGraph to a JSON-serializable dict."""
    nodes = []
    for nid, attrs in graph.nodes(data=True):
        node = {"id": nid, **attrs}
        nodes.append(node)

    edges = []
    for src, dst, attrs in graph.edges(data=True):
        edge = {"source": src, "target": dst, **attrs}
        edges.append(edge)

    return {
        "nodes": nodes,
        "edges": edges,
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
    }


def _from_dict(data: dict[str, Any]) -> nx.DiGraph:
    """Reconstruct a NetworkX DiGraph from a JSON dict."""
    graph = nx.DiGraph()
    for node in data.get("nodes", []):
        nid = node.pop("id")
        graph.add_node(nid, **node)
    for edge in data.get("edges", []):
        src = edge.pop("source")
        dst = edge.pop("target")
        graph.add_edge(src, dst, **edge)
    return graph
