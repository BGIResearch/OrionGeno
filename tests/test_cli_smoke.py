"""Check the public prediction CLI without loading a model checkpoint."""

import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from oriongeno import __version__, cli


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_COMMANDS = (
    "evidence", "external-evidence", "evidence-merge", "merge-evidence",
    "evidence-export", "export-evidence", "dropped-transcripts", "merge",
)


class PredictionCliTests(unittest.TestCase):
    def run_cli(self, entrypoint, *args):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("ORIONGENO_")}
        return subprocess.run(
            [sys.executable, *entrypoint, *args],
            cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=30,
        )

    def test_public_entrypoints_support_help_and_version(self):
        for entrypoint in (("main.py",), ("-m", "oriongeno")):
            for command in ((), ("predict",), ("prediction",), ("multi",)):
                with self.subTest(entrypoint=entrypoint, command=command):
                    result = self.run_cli(entrypoint, *command, "--help")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("--checkpoint", result.stdout)
                    self.assertIn("--gene-filter-mode", result.stdout)
                    self.assertNotIn("evidence", result.stdout.lower())
            for flag in ("--version", "-V"):
                with self.subTest(entrypoint=entrypoint, flag=flag):
                    result = self.run_cli(entrypoint, flag)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), __version__)
                    self.assertEqual(result.stderr, "")

    def test_prediction_aliases_dispatch_with_current_defaults(self):
        # Check actual argument parsing and dispatch, leaving only GPU work mocked.
        for command in ([], ["predict"], ["prediction"]):
            with self.subTest(command=command), patch.dict(os.environ, {}, clear=True):
                with patch.object(cli.prediction_runner, "run_prediction") as run:
                    cli.main(command + ["--genome", "input.fa", "--checkpoint", "model",
                                        "--output", "out.gff3.gz"])
                run.assert_called_once()
                args = run.call_args.args[0]
                self.assertEqual(args.genome, "input.fa")
                self.assertEqual(args.out, "out.gff3.gz")
                self.assertEqual(args.gene_filter_mode, "none")
                self.assertEqual((args.seq_len, args.flank_size), (640000, 40000))
                self.assertEqual((args.batch_size, args.hmm_decode_batch), ("auto", "auto"))

    def test_excluded_commands_fail_before_prediction_dispatch(self):
        for command in EXCLUDED_COMMANDS:
            with self.subTest(command=command):
                with patch.object(cli.prediction_runner, "run_prediction") as run:
                    with self.assertRaises(SystemExit) as error:
                        cli.main([command, "--help"])
                self.assertIn(f"Unknown OrionGeno command: {command}.", str(error.exception))
                self.assertIn("Known commands: multi, predict, prediction.", str(error.exception))
                run.assert_not_called()

    def test_version_does_not_configure_application_logging(self):
        with patch.object(cli.logging, "basicConfig") as configure:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                cli.main(["--version"])
        self.assertEqual(output.getvalue().strip(), __version__)
        configure.assert_not_called()


if __name__ == "__main__":
    unittest.main()
