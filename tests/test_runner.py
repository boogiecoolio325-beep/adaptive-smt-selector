import sys
import unittest
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from smtselect.runner import execute, load_commands


class RunnerTests(unittest.TestCase):
    def test_timeout_has_no_fallback(self):
        stages = [{"solver": "slow", "max_wall_s": "remaining"}]
        commands = {"slow": [sys.executable, "-c", "import time; time.sleep(2)"],
                    "spare": [sys.executable, "-c", "print('unsat')"]}
        result = execute(stages, commands, "example.smt2", perf_counter(), .1)
        self.assertEqual(result["answer"], "unknown")
        self.assertEqual([(s["solver"], s["status"]) for s in result["attempts"]], [("slow", "timeout")])

    @patch("smtselect.runner.run_stage")
    def test_multi_candidate_plan_is_rejected_before_launch(self, stage):
        stages = [{"solver": "first", "max_wall_s": 1}, {"solver": "spare", "max_wall_s": "remaining"}]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            execute(stages, {}, "example.smt2", perf_counter(), 2)
        stage.assert_not_called()

    def test_rejects_competition_portfolio_commands(self):
        for command in [["cvc5", "--use-portfolio"], ["cvc5", "--use-portfolio=true"], ["./starexec_run_sq"]]:
            with self.assertRaisesRegex(ValueError, "single-engine"):
                load_commands(Path("commands.json"), {"cvc5": command})
        command = ["cvc5", "--no-use-portfolio"]
        self.assertEqual(load_commands(Path("commands.json"), {"cvc5": command})["cvc5"], command)
