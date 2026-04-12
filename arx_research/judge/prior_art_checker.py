"""Prior art checker for arx-research invention mode.

Searches the knowledge graph for claims similar to a proposed invention.
Returns similarity assessment and citations to existing work.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import networkx as nx

logger = logging.getLogger(__name__)


@dataclass
class SimilarWork:
    """A piece of existing work similar to the proposed invention."""
    node_id: str
    title: str
    similarity: float  # 0.0–1.0
    description: str = ""
    source_file: str = ""


@dataclass
class PriorArtResult:
    """Result of a prior art check."""
    prior_art_found: bool = False
    similar_works: list[SimilarWork] = field(default_factory=list)
    novelty_assessment: str = ""
    max_similarity: float = 0.0


def check_prior_art_in_graph(
    claim_text: str,
    graph: nx.DiGraph,
    similarity_threshold: float = 0.8,
) -> PriorArtResult:
    """Search the knowledge graph for claims similar to the invention.

    This is a heuristic keyword-overlap check — not semantic similarity.
    The LLM-based prior art agent provides deeper analysis.

    Parameters
    ----------
    claim_text : The invention claim to check against.
    graph : The knowledge graph to search.
    similarity_threshold : Above this, prior art is considered found.

    Returns
    -------
    PriorArtResult with similar works and novelty assessment.
    """
    if not claim_text or graph.number_of_nodes() == 0:
        return PriorArtResult(novelty_assessment="No graph to check against.")

    # Extract keywords from the claim
    claim_words = _extract_keywords(claim_text)
    if not claim_words:
        return PriorArtResult(novelty_assessment="Could not extract keywords from claim.")

    similar_works: list[SimilarWork] = []

    for node_id, attrs in graph.nodes(data=True):
        node_type = attrs.get("type", "")
        # Skip finding nodes (those are our own outputs)
        if node_type == "finding":
            continue

        node_content = attrs.get("content", attrs.get("label", ""))
        if not node_content:
            continue

        node_words = _extract_keywords(node_content)
        if not node_words:
            continue

        similarity = _keyword_similarity(claim_words, node_words)

        if similarity > 0.2:  # Only record if there's some overlap
            similar_works.append(SimilarWork(
                node_id=node_id,
                title=attrs.get("label", node_id),
                similarity=similarity,
                description=node_content[:200],
                source_file=attrs.get("source_file", ""),
            ))

    # Sort by similarity descending
    similar_works.sort(key=lambda w: w.similarity, reverse=True)

    # Trim to top 10
    similar_works = similar_works[:10]

    max_sim = similar_works[0].similarity if similar_works else 0.0
    prior_art_found = max_sim >= similarity_threshold

    if prior_art_found:
        top = similar_works[0]
        novelty = (
            f"Prior art found: [{top.node_id}] '{top.title}' "
            f"(similarity={top.similarity:.2f}) from {top.source_file}"
        )
    elif similar_works:
        novelty = (
            f"Related work exists but below threshold. "
            f"Most similar: [{similar_works[0].node_id}] "
            f"(similarity={similar_works[0].similarity:.2f})"
        )
    else:
        novelty = "No similar work found in the knowledge graph."

    return PriorArtResult(
        prior_art_found=prior_art_found,
        similar_works=similar_works,
        novelty_assessment=novelty,
        max_similarity=max_sim,
    )


def _extract_keywords(text: str) -> set[str]:
    """Extract meaningful keywords from text (lowercased, stopwords removed)."""
    stopwords = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "as", "into", "through", "during", "before", "after", "above",
        "below", "between", "out", "off", "over", "under", "again",
        "further", "then", "once", "here", "there", "when", "where", "why",
        "how", "all", "both", "each", "few", "more", "most", "other",
        "some", "such", "no", "nor", "not", "only", "own", "same", "so",
        "than", "too", "very", "just", "because", "but", "and", "or", "if",
        "this", "that", "these", "those", "it", "its", "they", "them",
        "their", "we", "our", "you", "your", "he", "she", "his", "her",
    }

    words = set()
    for word in text.lower().split():
        # Strip punctuation
        cleaned = "".join(c for c in word if c.isalnum())
        if cleaned and len(cleaned) > 2 and cleaned not in stopwords:
            words.add(cleaned)

    return words


def _keyword_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Compute Jaccard similarity between two keyword sets."""
    if not set_a or not set_b:
        return 0.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)
