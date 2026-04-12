"""Synthesizer agent — combines findings into higher-order insights."""

from arx_research.agents.base import BaseResearchAgent


class SynthesizerAgent(BaseResearchAgent):
    """Combine 2-3 confirmed findings into a higher-order insight.

    References specific finding IDs.
    Default temperature: 0.5
    """

    role = "synthesizer"
