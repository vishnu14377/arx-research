"""Inventor agent — generates novel hypotheses at the edges of the knowledge graph."""

from arx_research.agents.base import BaseResearchAgent


class InventorAgent(BaseResearchAgent):
    """Generate novel hypotheses that do NOT exist in any source.

    Operates at temperature 1.0 for maximum creativity.
    Targets sparse graph regions and missing edges.
    """

    role = "inventor"
