"""Verification engine for arx-research invention mode.

Orchestrates:
1. Verifier agent writes a test script for the invention
2. Sandbox runs the script
3. Engine parses output (PASS/FAIL counts)
4. Returns structured VerificationResult
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from arx_research.agents.base import BaseResearchAgent, Finding
from arx_research.verification.sandbox import DockerSandbox, SandboxResult

logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    """Outcome of computational verification."""
    status: str = ""  # pass, fail, inconclusive, not_computable
    script: str = ""
    script_sha256: str = ""
    output: str = ""
    stderr: str = ""
    execution_time: float = 0.0
    exit_code: int = -1
    tests_run: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    figures: list[str] = field(default_factory=list)
    notes: str = ""
    error: str = ""


class VerificationEngine:
    """Computational verification engine.

    Parameters
    ----------
    sandbox : Sandbox instance for script execution.
    verifier_agent : Agent that generates verification scripts.
    """

    def __init__(
        self,
        sandbox: DockerSandbox,
        verifier_agent: BaseResearchAgent | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.verifier_agent = verifier_agent

    async def verify(
        self,
        invention: dict[str, Any],
    ) -> VerificationResult:
        """Verify an invention computationally.

        Parameters
        ----------
        invention : Dict with claim, mechanism, testable_prediction, expected_result.

        Returns
        -------
        VerificationResult with status, script, output, test counts.
        """
        claim = invention.get("claim_text", invention.get("claim", ""))
        testable = invention.get("testable_prediction", "")
        expected = invention.get("expected_result", "")

        # If no testable prediction → not computable
        if not testable:
            return VerificationResult(
                status="not_computable",
                notes="No testable prediction provided. Cannot generate verification script.",
            )

        # If no verifier agent → not computable
        if self.verifier_agent is None:
            return VerificationResult(
                status="not_computable",
                notes="No verifier agent available.",
            )

        # 1. Verifier agent generates a test script
        self.verifier_agent.reset_cycle_tokens()
        context = {
            "invention_block": (
                f"Claim: {claim}\n"
                f"Mechanism: {invention.get('mechanism', '')}"
            ),
            "testable_prediction_block": testable,
            "expected_result_block": expected,
            "lessons": [],
        }

        try:
            verifier_finding = await self.verifier_agent.research(context)
        except RuntimeError as exc:
            return VerificationResult(
                status="not_computable",
                error=f"Verifier agent failed: {exc}",
                notes="Could not generate verification script.",
            )

        # Extract script from the verifier's response
        script = self._extract_script(verifier_finding)
        if not script:
            return VerificationResult(
                status="not_computable",
                notes="Verifier agent did not produce a script.",
            )

        # Check if verifier said not_computable
        verifier_status = getattr(verifier_finding, 'category', '')
        if 'not_computable' in verifier_finding.reasoning.lower():
            return VerificationResult(
                status="not_computable",
                script=script,
                script_sha256=hashlib.sha256(script.encode()).hexdigest(),
                notes=verifier_finding.reasoning,
            )

        # 2. Run script in sandbox
        sandbox_result = self.sandbox.run_script(script, language="python")

        # 3. Parse output
        script_hash = hashlib.sha256(script.encode()).hexdigest()
        tests_run, tests_passed, tests_failed = self._parse_test_output(
            sandbox_result.stdout
        )

        # 4. Determine status
        status = self._determine_status(
            sandbox_result, tests_run, tests_passed, tests_failed
        )

        return VerificationResult(
            status=status,
            script=script,
            script_sha256=script_hash,
            output=sandbox_result.stdout,
            stderr=sandbox_result.stderr,
            execution_time=sandbox_result.execution_time,
            exit_code=sandbox_result.exit_code,
            tests_run=tests_run,
            tests_passed=tests_passed,
            tests_failed=tests_failed,
            figures=sandbox_result.figures,
            notes=self._build_notes(status, tests_run, tests_passed, tests_failed, sandbox_result),
        )

    def _extract_script(self, finding: Finding) -> str:
        """Extract the verification script from the verifier agent's Finding."""
        # The verifier agent may put the script in several places
        # Priority: finding.mechanism (verifier prompt asks for 'script' in JSON)
        # or finding.reasoning, or finding.claim

        # Check if any field contains what looks like Python code
        for text in [finding.mechanism, finding.reasoning, finding.claim]:
            if not text:
                continue
            # Look for code fences
            fence_match = re.search(
                r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL
            )
            if fence_match:
                return fence_match.group(1).strip()
            # Look for import statements or def/class — likely bare code
            if re.search(r"^(?:import |from |def |class |print\()", text, re.MULTILINE):
                return text.strip()

        # If the Finding has a testable_prediction that looks like code
        if finding.testable_prediction and "import" in finding.testable_prediction:
            return finding.testable_prediction

        return ""

    def _parse_test_output(self, stdout: str) -> tuple[int, int, int]:
        """Parse PASS/FAIL lines from test output.

        Expected format per PRD:
        ``Test N: PASS (expected X, got Y)``
        ``Test N: FAIL (expected X, got Y)``
        """
        passes = 0
        fails = 0

        for line in stdout.split("\n"):
            stripped = line.strip().upper()
            if re.match(r"TEST\s+\d+.*:\s*PASS", stripped):
                passes += 1
            elif re.match(r"TEST\s+\d+.*:\s*FAIL", stripped):
                fails += 1
            elif stripped == "PASS":
                passes += 1
            elif stripped == "FAIL":
                fails += 1

        total = passes + fails
        return total, passes, fails

    def _determine_status(
        self,
        sandbox_result: SandboxResult,
        tests_run: int,
        tests_passed: int,
        tests_failed: int,
    ) -> str:
        """Determine verification status from sandbox result and test counts."""
        # Timeout
        if sandbox_result.timed_out:
            return "inconclusive"

        # Script error (non-zero exit, no tests)
        if sandbox_result.exit_code != 0 and tests_run == 0:
            return "fail"

        # No tests found in output
        if tests_run == 0:
            return "inconclusive"

        # All tests passed
        if tests_failed == 0 and tests_passed > 0:
            return "pass"

        # All tests failed
        if tests_passed == 0 and tests_failed > 0:
            return "fail"

        # Mixed results
        pass_rate = tests_passed / tests_run if tests_run > 0 else 0
        if pass_rate >= 0.8:
            return "pass"
        elif pass_rate >= 0.5:
            return "inconclusive"
        else:
            return "fail"

    def _build_notes(
        self,
        status: str,
        tests_run: int,
        tests_passed: int,
        tests_failed: int,
        sandbox_result: SandboxResult,
    ) -> str:
        """Build human-readable notes about the verification."""
        parts = []

        if sandbox_result.timed_out:
            parts.append(f"Script timed out after {sandbox_result.execution_time:.1f}s.")
        elif sandbox_result.exit_code != 0:
            parts.append(f"Script exited with code {sandbox_result.exit_code}.")

        if tests_run > 0:
            parts.append(f"{tests_passed}/{tests_run} tests passed.")
        else:
            parts.append("No test results found in output.")

        if sandbox_result.figures:
            parts.append(f"{len(sandbox_result.figures)} figure(s) generated.")

        return " ".join(parts)
