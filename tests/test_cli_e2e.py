"""End-to-end subprocess tests exercising the real CLI entry point."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
DATA_PATH = REPO_ROOT / "data" / "benchmark_cases.json"


def _run_cli(*args: str, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    return subprocess.run(
        [sys.executable, "-m", "automato_llm.cli", *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


class CliEndToEndTests(unittest.TestCase):
    def test_inspect_dfa_prints_formal_definition_and_invariants(self) -> None:
        proc = _run_cli("inspect-dfa")

        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("PROTOCOLO_DIAGNOSTICO_V1", proc.stdout)
        self.assertIn("transition_function_is_total: True", proc.stdout)
        self.assertIn("stateDiagram-v2", proc.stdout)

    def test_validate_accepts_valid_stdin_and_rejects_invalid_stdin_with_trace(self) -> None:
        valid_text = (
            "[INTENT] Validar protocolo.\n"
            "[EVIDENCE] Todos os blocos obrigatorios estao presentes.\n"
            "[DECISION] Aceitar saida.\n"
            "[CONFIDENCE] HIGH\n"
        )
        ok_proc = _run_cli("validate", stdin_text=valid_text)
        self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
        self.assertIn("ACEITO", ok_proc.stdout)

        bad_text = "[INTENT] Pular evidencia.\n[DECISION] Responder direto.\n[CONFIDENCE] HIGH\n"
        bad_proc = _run_cli("validate", stdin_text=bad_text)
        self.assertEqual(bad_proc.returncode, 2)
        self.assertIn("REJEITADO", bad_proc.stdout)
        self.assertIn("EVIDENCE", bad_proc.stdout)

    def test_documented_live_reproduction_stops_after_failure_and_runs_six_on_success(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        section = readme.split("### 4. Reproduzir bateria real", 1)[1]
        shell = section.split("```bash\n", 1)[1].split("```", 1)[0]
        for fail in (True, False):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                executable = work / "automato-llm"
                executable.write_text(
                    "#!/bin/sh\nprintf 'called\\n' >> \"$CALL_LOG\"\n"
                    + ("exit 7\n" if fail else "exit 0\n"),
                    encoding="utf-8",
                )
                executable.chmod(0o755)
                env = os.environ.copy()
                env["PATH"] = str(work) + os.pathsep + env.get("PATH", "")
                env["CALL_LOG"] = str(work / "calls.txt")
                proc = subprocess.run(
                    ["bash", "-c", shell], cwd=work, env=env,
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(proc.returncode, 7 if fail else 0, msg=proc.stderr)
                self.assertEqual(len((work / "calls.txt").read_text().splitlines()), 1 if fail else 6)

    def test_benchmark_command_writes_full_evidence_json_and_exposes_codex_provider_option(
        self,
    ) -> None:
        help_proc = _run_cli("benchmark", "--help")
        self.assertEqual(help_proc.returncode, 0, msg=help_proc.stderr)
        self.assertIn("codex", help_proc.stdout)
        self.assertIn("claude", help_proc.stdout)
        self.assertIn("--journal", help_proc.stdout)
        self.assertIn("--branch-order", help_proc.stdout)

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_file = Path(tmp_dir) / "results.json"
            proc = _run_cli(
                "benchmark",
                "--dataset",
                str(DATA_PATH),
                "--max-attempts",
                "3",
                "--branch-order",
                "formal_first",
                "--output",
                str(output_file),
            )

            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("fixture_offline", proc.stdout)
            self.assertTrue(output_file.exists())
            payload = json.loads(output_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["execution_source"], "fixture_offline")
            self.assertEqual(payload["branch_order_policy"], "formal_first")
            self.assertIn("total_distinct_provider_invocations", payload)
            self.assertIn("ordinary_retry_metrics", payload)
            self.assertIn("provider_metadata", payload)
            self.assertGreaterEqual(payload["total_cases"], 10)
            self.assertIn("ordinary_retry_outcome", payload["case_results"][0])
            self.assertIn("controlled_outcome", payload["case_results"][0])
            self.assertEqual(
                payload["case_results"][0]["branch_order"],
                ["formal_feedback", "ordinary_retry"],
            )
            self.assertIn("attempts", payload["case_results"][0]["controlled_outcome"])


if __name__ == "__main__":
    unittest.main()
