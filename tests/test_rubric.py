"""Tests for arx_research.judge.rubric — rubric weights and composite scoring."""

from __future__ import annotations

import pytest

from arx_research.judge.rubric import Rubric, default_rubric, ANALYZE_WEIGHTS, INVENT_WEIGHTS


class TestRubricDefaults:
    def test_analyze_mode_default_weights(self) -> None:
        r = default_rubric("analyze")
        assert set(r.dimensions) == {"novelty", "evidence", "significance", "clarity", "surprise"}
        assert abs(sum(r.weights.values()) - 1.0) < 0.001

    def test_invent_mode_default_weights(self) -> None:
        r = default_rubric("invent")
        assert set(r.dimensions) == {"novelty", "feasibility", "verification", "significance", "publishability"}
        assert abs(sum(r.weights.values()) - 1.0) < 0.001

    def test_analyze_weights_match_prd(self) -> None:
        r = default_rubric("analyze")
        assert r.weights["novelty"] == 0.30
        assert r.weights["evidence"] == 0.25
        assert r.weights["significance"] == 0.25
        assert r.weights["clarity"] == 0.10
        assert r.weights["surprise"] == 0.10

    def test_invent_weights_match_prd(self) -> None:
        r = default_rubric("invent")
        assert r.weights["novelty"] == 0.25
        assert r.weights["feasibility"] == 0.20
        assert r.weights["verification"] == 0.25
        assert r.weights["significance"] == 0.20
        assert r.weights["publishability"] == 0.10


class TestCompositeCalculation:
    def test_perfect_scores(self) -> None:
        r = default_rubric("analyze")
        scores = {d: 1.0 for d in r.dimensions}
        assert abs(r.compute_composite(scores) - 1.0) < 0.001

    def test_zero_scores(self) -> None:
        r = default_rubric("analyze")
        scores = {d: 0.0 for d in r.dimensions}
        assert r.compute_composite(scores) == 0.0

    def test_weighted_calculation(self) -> None:
        r = default_rubric("analyze")
        scores = {
            "novelty": 0.90,
            "evidence": 0.85,
            "significance": 0.80,
            "clarity": 0.75,
            "surprise": 0.85,
        }
        expected = (
            0.30 * 0.90 + 0.25 * 0.85 + 0.25 * 0.80 + 0.10 * 0.75 + 0.10 * 0.85
        )
        assert abs(r.compute_composite(scores) - expected) < 0.001

    def test_missing_dimension_treated_as_zero(self) -> None:
        r = default_rubric("analyze")
        scores = {"novelty": 1.0}  # all others missing → 0.0
        expected = 0.30 * 1.0
        assert abs(r.compute_composite(scores) - expected) < 0.001

    def test_clamped_to_max_1(self) -> None:
        """Even with out-of-range scores, composite is clamped to 1.0."""
        r = Rubric(weights={"a": 0.5, "b": 0.5})
        scores = {"a": 2.0, "b": 2.0}
        assert r.compute_composite(scores) == 1.0

    def test_clamped_to_min_0(self) -> None:
        r = Rubric(weights={"a": 0.5, "b": 0.5})
        scores = {"a": -1.0, "b": -1.0}
        assert r.compute_composite(scores) == 0.0

    def test_invent_mode_composite(self) -> None:
        r = default_rubric("invent")
        scores = {
            "novelty": 0.80,
            "feasibility": 0.70,
            "verification": 0.90,
            "significance": 0.75,
            "publishability": 0.60,
        }
        expected = (
            0.25 * 0.80 + 0.20 * 0.70 + 0.25 * 0.90 + 0.20 * 0.75 + 0.10 * 0.60
        )
        assert abs(r.compute_composite(scores) - expected) < 0.001


class TestWeightNormalization:
    def test_normalize_already_normal(self) -> None:
        r = default_rubric("analyze")
        r.normalize_weights()
        assert abs(sum(r.weights.values()) - 1.0) < 0.001

    def test_normalize_unnormalized(self) -> None:
        r = Rubric(weights={"a": 1.0, "b": 1.0, "c": 1.0})
        r.normalize_weights()
        assert abs(sum(r.weights.values()) - 1.0) < 0.001
        assert abs(r.weights["a"] - 1.0 / 3.0) < 0.001

    def test_custom_weights(self) -> None:
        r = Rubric(weights={"x": 0.6, "y": 0.4})
        assert r.dimensions == ["x", "y"]
        assert r.compute_composite({"x": 1.0, "y": 0.0}) == 0.6
