"""Prior art scout agent — searches for existing work matching an invention."""

from arx_research.agents.base import BaseResearchAgent


class PriorArtAgent(BaseResearchAgent):
    """Search for existing work that already does what the invention proposes.

    Operates at temperature 0.3.
    """

    role = "prior_art"
