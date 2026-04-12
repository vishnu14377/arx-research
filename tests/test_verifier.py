"""Tests for arx_research.verification.verifier — verification engine."""

from __future__ import annotations

import json
import pytest

from arx_research.agents.base import Finding
from arx_research.llm.backend import LLMBackend, LLMResponse
from arx_research.verification.sandbox import DockerSandbox, SandboxResult
from arx_research.verification.verifier import VerificationEngine, VerificationResult


# ---------------------------------------------------------------------------
# Mocks
# ---------------------------------------------------------------------------

class MockVerifierBackend(LLMBackend):
    def __init__(self, response: str) -> None:
        super().__init__(model="mock-verifier", temperature=0.1)
        self._response = response

    async def complete(self, system: str, user: str, temperature: float | None = None) -> LLMResponse:
        return LLMResponse(content=self._response, tokens_in=100, tokens_out=80, model="mock-verifier")


class MockSandbox(DockerSandbox):
    """Sandbox that returns pre-configured results without running anything."""

    def __init__(self, result: SandboxResult | None = None) -> None:
        super().__init__(timeout=10, memory_mb=256)
        self._result = result or SandboxResult(exit_code=0, stdout="Test 1: PASS\n")
        self._docker_available = False

    def run_script(self, code: str, language: str = "python") -> SandboxResult:
        return self._result


def _verifier_response_with_script(script: str = "print('Test 1: PASS')") -> str:
    return json.dumps({
        "claim": "Verification summary",
        "evidence_nodes": [],
        "reasoning": f"```python\n{script}\n```",
        "category": "method",
        "related_findings": [],
    })


def _verifier_response_not_computable() -> str:
    return json.dumps({
        "claim": "Cannot compute",
        "evidence_nodes": [],
        "reasoning": "This claim is not_computable because it requires human judgment",
        "category": "method",
        "related_findings": [],
    })


def _make_invention(testable: str = "2x tokens = 2x time") -> dict:
    return {
        "claim_text": "Linear attention",
        "mechanism": "Sparse hashing",
        "testable_prediction": testable,
        "expected_result": "Runtime ratio < 2.5",
    }


# ---------------------------------------------------------------------------
# Test output parsing
# ---------------------------------------------------------------------------

class TestOutputParsing:
    def test_parse_pass_lines(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        total, passed, failed = engine._parse_test_output(
            "Test 1: PASS (expected 1, got 1)\nTest 2: PASS (expected 2, got 2)\n"
        )
        assert total == 2
        assert passed == 2
        assert failed == 0

    def test_parse_fail_lines(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        total, passed, failed = engine._parse_test_output(
            "Test 1: FAIL (expected 1, got 0)\nTest 2: FAIL\n"
        )
        assert total == 2
        assert passed == 0
        assert failed == 2

    def test_parse_mixed(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        total, passed, failed = engine._parse_test_output(
            "Test 1: PASS\nTest 2: FAIL\nTest 3: PASS\n"
        )
        assert total == 3
        assert passed == 2
        assert failed == 1

    def test_parse_bare_pass_fail(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        total, passed, failed = engine._parse_test_output("PASS\nPASS\nFAIL\n")
        assert total == 3
        assert passed == 2
        assert failed == 1

    def test_parse_no_tests(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        total, passed, failed = engine._parse_test_output("Some random output\n")
        assert total == 0

    def test_parse_empty(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        total, passed, failed = engine._parse_test_output("")
        assert total == 0


# ---------------------------------------------------------------------------
# Status determination
# ---------------------------------------------------------------------------

class TestStatusDetermination:
    def test_all_pass(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        status = engine._determine_status(
            SandboxResult(exit_code=0), tests_run=3, tests_passed=3, tests_failed=0,
        )
        assert status == "pass"

    def test_all_fail(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        status = engine._determine_status(
            SandboxResult(exit_code=0), tests_run=3, tests_passed=0, tests_failed=3,
        )
        assert status == "fail"

    def test_mostly_pass(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        status = engine._determine_status(
            SandboxResult(exit_code=0), tests_run=5, tests_passed=4, tests_failed=1,
        )
        assert status == "pass"  # 80%

    def test_mixed_inconclusive(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        status = engine._determine_status(
            SandboxResult(exit_code=0), tests_run=4, tests_passed=2, tests_failed=2,
        )
        assert status == "inconclusive"  # 50%

    def test_timeout_inconclusive(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        status = engine._determine_status(
            SandboxResult(exit_code=-1, timed_out=True),
            tests_run=0, tests_passed=0, tests_failed=0,
        )
        assert status == "inconclusive"

    def test_error_no_tests(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        status = engine._determine_status(
            SandboxResult(exit_code=1), tests_run=0, tests_passed=0, tests_failed=0,
        )
        assert status == "fail"

    def test_no_tests_exit_zero(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        status = engine._determine_status(
            SandboxResult(exit_code=0), tests_run=0, tests_passed=0, tests_failed=0,
        )
        assert status == "inconclusive"


# ---------------------------------------------------------------------------
# Full verification flow
# ---------------------------------------------------------------------------

class TestVerificationFlow:
    @pytest.mark.asyncio
    async def test_pass_flow(self) -> None:
        """All tests pass → status=pass."""
        from arx_research.agents.verifier import VerifierAgent

        backend = MockVerifierBackend(_verifier_response_with_script(
            "print('Test 1: PASS')\nprint('Test 2: PASS')"
        ))
        agent = VerifierAgent(backend=backend, temperature=0.1)

        sandbox = MockSandbox(SandboxResult(
            exit_code=0,
            stdout="Test 1: PASS (expected 1, got 1)\nTest 2: PASS (expected 2, got 2)\n",
            execution_time=1.5,
        ))
        engine = VerificationEngine(sandbox=sandbox, verifier_agent=agent)

        result = await engine.verify(_make_invention())
        assert result.status == "pass"
        assert result.tests_run == 2
        assert result.tests_passed == 2
        assert result.script != ""
        assert result.script_sha256 != ""

    @pytest.mark.asyncio
    async def test_fail_flow(self) -> None:
        """All tests fail → status=fail."""
        from arx_research.agents.verifier import VerifierAgent

        backend = MockVerifierBackend(_verifier_response_with_script(
            "print('Test 1: FAIL')"
        ))
        agent = VerifierAgent(backend=backend, temperature=0.1)

        sandbox = MockSandbox(SandboxResult(
            exit_code=0,
            stdout="Test 1: FAIL (expected 1, got 0)\nTest 2: FAIL\n",
            execution_time=0.5,
        ))
        engine = VerificationEngine(sandbox=sandbox, verifier_agent=agent)

        result = await engine.verify(_make_invention())
        assert result.status == "fail"
        assert result.tests_failed == 2

    @pytest.mark.asyncio
    async def test_not_computable_no_prediction(self) -> None:
        """No testable prediction → not_computable."""
        engine = VerificationEngine(sandbox=MockSandbox())
        result = await engine.verify({"claim_text": "Just a claim"})
        assert result.status == "not_computable"

    @pytest.mark.asyncio
    async def test_not_computable_no_agent(self) -> None:
        """No verifier agent → not_computable."""
        engine = VerificationEngine(sandbox=MockSandbox(), verifier_agent=None)
        result = await engine.verify(_make_invention())
        assert result.status == "not_computable"

    @pytest.mark.asyncio
    async def test_not_computable_from_agent(self) -> None:
        """Agent says not_computable → not_computable."""
        from arx_research.agents.verifier import VerifierAgent

        backend = MockVerifierBackend(_verifier_response_not_computable())
        agent = VerifierAgent(backend=backend, temperature=0.1)

        engine = VerificationEngine(sandbox=MockSandbox(), verifier_agent=agent)
        result = await engine.verify(_make_invention())
        assert result.status == "not_computable"

    @pytest.mark.asyncio
    async def test_timeout_flow(self) -> None:
        """Sandbox timeout → inconclusive."""
        from arx_research.agents.verifier import VerifierAgent

        backend = MockVerifierBackend(_verifier_response_with_script("import time; time.sleep(100)"))
        agent = VerifierAgent(backend=backend, temperature=0.1)

        sandbox = MockSandbox(SandboxResult(
            exit_code=-1, timed_out=True, execution_time=10.0,
            stderr="Script timed out",
        ))
        engine = VerificationEngine(sandbox=sandbox, verifier_agent=agent)

        result = await engine.verify(_make_invention())
        assert result.status == "inconclusive"


# ---------------------------------------------------------------------------
# Script extraction
# ---------------------------------------------------------------------------

class TestScriptExtraction:
    def test_extract_from_fenced_code(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        finding = Finding(
            claim="test", evidence_nodes=[], category="method",
            reasoning="Here is the script:\n```python\nprint('hello')\n```\nDone.",
        )
        script = engine._extract_script(finding)
        assert "print('hello')" in script

    def test_extract_from_bare_code(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        finding = Finding(
            claim="test", evidence_nodes=[], category="method",
            reasoning="import numpy as np\nprint(np.sum([1,2,3]))",
        )
        script = engine._extract_script(finding)
        assert "import numpy" in script

    def test_extract_empty(self) -> None:
        engine = VerificationEngine(sandbox=MockSandbox())
        finding = Finding(
            claim="no code here", evidence_nodes=[], category="method",
            reasoning="just text with no code",
        )
        script = engine._extract_script(finding)
        assert script == ""
