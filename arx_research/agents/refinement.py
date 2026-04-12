"""Refinement agent — sharpens verified inventions for publication."""

from arx_research.agents.base import BaseResearchAgent


class RefinementAgent(BaseResearchAgent):
    """Take a verified invention and sharpen it to its minimal, publishable form.

    Operates at temperature 0.5.
    """

    role = "refinement"
