"""Scoper agent — evaluates whether research direction should narrow or expand."""

from arx_research.agents.base import BaseResearchAgent


class ScoperAgent(BaseResearchAgent):
    """Evaluate research scope after N cycles.

    Checks if research is too narrow (missing areas) or too broad (shallow).
    Recommends scope adjustment.
    Default temperature: 0.4
    """

    role = "scoper"
