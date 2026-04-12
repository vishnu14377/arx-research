"""Verifier agent — writes and runs code that tests invention claims."""

from arx_research.agents.base import BaseResearchAgent


class VerifierAgent(BaseResearchAgent):
    """Write verification scripts that computationally test invention claims.

    Operates at temperature 0.1 for maximum precision.
    """

    role = "verifier"
