"""Sample RAG implementation for testing."""

from dataclasses import dataclass


@dataclass
class Chunk:
    """A text chunk from a document."""
    text: str
    source: str
    embedding: list[float] | None = None


def retrieve(query: str, chunks: list[Chunk], top_k: int = 5) -> list[Chunk]:
    """Retrieve the top-k most relevant chunks for a query."""
    # Placeholder: in production this would use cosine similarity
    return chunks[:top_k]


def generate(query: str, context: list[Chunk]) -> str:
    """Generate an answer given a query and retrieved context."""
    context_text = "\n".join(c.text for c in context)
    return f"Answer to '{query}' based on {len(context)} chunks."
