"""Explorer agent — generates bold, non-obvious hypotheses."""

from arx_research.agents.base import BaseResearchAgent


class ExplorerAgent(BaseResearchAgent):
    """Generate bold, non-obvious hypotheses about the corpus.

    Looks for connections between distant graph communities.
    Default temperature: 0.9
    """

    role = "explorer"
