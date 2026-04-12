"""Tests for arx_research.verification.sandbox — script execution."""

from __future__ import annotations

import pytest

from arx_research.verification.sandbox import DockerSandbox, SandboxResult


@pytest.fixture
def sandbox() -> DockerSandbox:
    """Create a sandbox with short timeout for tests."""
    return DockerSandbox(timeout=10, memory_mb=256)


class TestSubprocessFallback:
    """Test subprocess execution (Docker may not be available in CI)."""

    def test_simple_script(self, sandbox: DockerSandbox) -> None:
        # Force subprocess fallback
        sandbox._docker_available = False
        result = sandbox.run_script("print('Hello World')")
        assert result.exit_code == 0
        assert "Hello World" in result.stdout

    def test_script_with_test_output(self, sandbox: DockerSandbox) -> None:
        sandbox._docker_available = False
        code = """
print("Test 1: PASS (expected 1, got 1)")
print("Test 2: PASS (expected 2, got 2)")
print("Test 3: FAIL (expected 3, got 4)")
"""
        result = sandbox.run_script(code)
        assert result.exit_code == 0
        assert "PASS" in result.stdout
        assert "FAIL" in result.stdout

    def test_script_error(self, sandbox: DockerSandbox) -> None:
        sandbox._docker_available = False
        result = sandbox.run_script("raise ValueError('test error')")
        assert result.exit_code != 0
        assert "ValueError" in result.stderr

    def test_script_timeout(self) -> None:
        sandbox = DockerSandbox(timeout=2, memory_mb=256)
        sandbox._docker_available = False
        code = """
import time
time.sleep(10)
"""
        result = sandbox.run_script(code)
        assert result.timed_out is True
        assert result.exit_code == -1

    def test_execution_time_tracked(self, sandbox: DockerSandbox) -> None:
        sandbox._docker_available = False
        result = sandbox.run_script("print('fast')")
        assert result.execution_time >= 0
        assert result.execution_time < 10

    def test_numpy_available(self, sandbox: DockerSandbox) -> None:
        sandbox._docker_available = False
        code = """
import numpy as np
x = np.array([1, 2, 3])
print(f"sum={np.sum(x)}")
"""
        result = sandbox.run_script(code)
        assert result.exit_code == 0
        assert "sum=6" in result.stdout

    def test_stdout_capped(self, sandbox: DockerSandbox) -> None:
        sandbox._docker_available = False
        code = "print('x' * 100000)"
        result = sandbox.run_script(code)
        assert len(result.stdout) <= 50000

    def test_empty_script(self, sandbox: DockerSandbox) -> None:
        sandbox._docker_available = False
        result = sandbox.run_script("")
        assert result.exit_code == 0

    def test_syntax_error(self, sandbox: DockerSandbox) -> None:
        sandbox._docker_available = False
        result = sandbox.run_script("def broken(")
        assert result.exit_code != 0


class TestSandboxResult:
    def test_default_values(self) -> None:
        r = SandboxResult()
        assert r.exit_code == -1
        assert r.stdout == ""
        assert r.stderr == ""
        assert r.figures == []
        assert r.timed_out is False

    def test_with_figures(self) -> None:
        r = SandboxResult(figures=["fig1.png", "fig2.png"])
        assert len(r.figures) == 2


class TestDockerAvailability:
    def test_docker_check_cached(self, sandbox: DockerSandbox) -> None:
        sandbox._docker_available = False
        assert sandbox.is_docker_available() is False
        # Second call should use cache
        assert sandbox.is_docker_available() is False
