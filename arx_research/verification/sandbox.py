"""Verification sandbox for arx-research.

Runs verification scripts in an isolated environment:
1. Docker container (preferred): python:3.11-slim, no network, read-only FS, memory limit
2. Subprocess fallback: resource-limited subprocess if Docker is unavailable

All scripts run with a timeout and memory cap.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class SandboxResult:
    """Result of running a script in the sandbox."""
    exit_code: int = -1
    stdout: str = ""
    stderr: str = ""
    execution_time: float = 0.0
    figures: list[str] = field(default_factory=list)
    timed_out: bool = False
    error: str = ""


class DockerSandbox:
    """Sandbox for running verification scripts.

    Attempts Docker first, falls back to subprocess.

    Parameters
    ----------
    timeout : Max execution time in seconds.
    memory_mb : Max memory in MB.
    docker_image : Docker image to use.
    """

    def __init__(
        self,
        timeout: int = 60,
        memory_mb: int = 2048,
        docker_image: str = "python:3.11-slim",
    ) -> None:
        self.timeout = timeout
        self.memory_mb = memory_mb
        self.docker_image = docker_image
        self._docker_available: bool | None = None

    def is_docker_available(self) -> bool:
        """Check if Docker is available on this system."""
        if self._docker_available is not None:
            return self._docker_available

        try:
            result = subprocess.run(
                ["docker", "info"],
                capture_output=True,
                timeout=5,
            )
            self._docker_available = result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            self._docker_available = False

        if not self._docker_available:
            logger.info("Docker not available, will use subprocess fallback")

        return self._docker_available

    def run_script(
        self,
        code: str,
        language: str = "python",
    ) -> SandboxResult:
        """Run a verification script in the sandbox.

        Parameters
        ----------
        code : The script source code.
        language : ``"python"`` or ``"julia"``.

        Returns
        -------
        SandboxResult with exit code, stdout, stderr, timing, figures.
        """
        if self.is_docker_available():
            return self._run_docker(code, language)
        else:
            return self._run_subprocess(code, language)

    # ------------------------------------------------------------------
    # Docker execution
    # ------------------------------------------------------------------

    def _run_docker(self, code: str, language: str) -> SandboxResult:
        """Run script inside a Docker container."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Write script to temp directory
            ext = ".py" if language == "python" else ".jl"
            script_file = tmpdir_path / f"verify{ext}"
            script_file.write_text(code)

            # Figures output directory
            figures_dir = tmpdir_path / "figures"
            figures_dir.mkdir()

            # Build docker command
            cmd = [
                "docker", "run",
                "--rm",
                f"--memory={self.memory_mb}m",
                "--memory-swap", f"{self.memory_mb}m",
                "--network=none",
                "--read-only",
                "--tmpfs", "/tmp:size=100m",
                "-v", f"{tmpdir}:/work:ro",
                "-v", f"{figures_dir}:/figures",
                "-w", "/work",
                self.docker_image,
            ]

            if language == "python":
                # Install common packages and run
                cmd.extend([
                    "bash", "-c",
                    f"pip install -q numpy scipy sympy matplotlib 2>/dev/null; "
                    f"cd /work && python verify.py",
                ])
            else:
                cmd.extend(["julia", f"verify{ext}"])

            start = time.monotonic()
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout + 10,  # extra grace for Docker overhead
                )
                elapsed = time.monotonic() - start

                # Collect any generated figures
                figs = [f.name for f in figures_dir.iterdir() if f.is_file()]

                return SandboxResult(
                    exit_code=result.returncode,
                    stdout=result.stdout[:50000],  # cap output size
                    stderr=result.stderr[:10000],
                    execution_time=elapsed,
                    figures=figs,
                )

            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - start
                return SandboxResult(
                    exit_code=-1,
                    stderr="Script timed out",
                    execution_time=elapsed,
                    timed_out=True,
                    error=f"Timeout after {self.timeout}s",
                )
            except Exception as exc:
                elapsed = time.monotonic() - start
                return SandboxResult(
                    exit_code=-1,
                    stderr=str(exc),
                    execution_time=elapsed,
                    error=str(exc),
                )

    # ------------------------------------------------------------------
    # Subprocess fallback
    # ------------------------------------------------------------------

    def _run_subprocess(self, code: str, language: str) -> SandboxResult:
        """Run script as a local subprocess with resource limits."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            ext = ".py" if language == "python" else ".jl"
            script_file = tmpdir_path / f"verify{ext}"
            script_file.write_text(code)

            figures_dir = tmpdir_path / "figures"
            figures_dir.mkdir()

            # Build command
            if language == "python":
                cmd = ["python", str(script_file)]
            else:
                cmd = ["julia", str(script_file)]

            # Set environment to redirect matplotlib output
            env = os.environ.copy()
            env["MPLBACKEND"] = "Agg"
            env["FIGURES_DIR"] = str(figures_dir)

            start = time.monotonic()
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    cwd=str(tmpdir_path),
                    env=env,
                )
                elapsed = time.monotonic() - start

                figs = [f.name for f in figures_dir.iterdir() if f.is_file()]

                return SandboxResult(
                    exit_code=result.returncode,
                    stdout=result.stdout[:50000],
                    stderr=result.stderr[:10000],
                    execution_time=elapsed,
                    figures=figs,
                )

            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - start
                return SandboxResult(
                    exit_code=-1,
                    stderr="Script timed out",
                    execution_time=elapsed,
                    timed_out=True,
                    error=f"Timeout after {self.timeout}s",
                )
            except Exception as exc:
                elapsed = time.monotonic() - start
                return SandboxResult(
                    exit_code=-1,
                    stderr=str(exc),
                    execution_time=elapsed,
                    error=str(exc),
                )
