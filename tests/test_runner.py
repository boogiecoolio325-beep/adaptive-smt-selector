import sys
import unittest
from time import perf_counter

from smtselect.runner import execute


class RunnerTests(unittest.TestCase):
    def test_probe_timeout_then_solve(self):
        stages = [{"solver": "probe", "max_wall_s": 0.1}, {"solver": "main", "max_wall_s": "remaining"}]
        commands = {"probe": [sys.executable, "-c", "import time; time.sleep(2)"],
                    "main": [sys.executable, "-c", "print('unsat')"]}
        r = execute(stages, commands, "example.smt2", perf_counter(), 2)
        self.assertEqual(r["answer"], "unsat")
        self.assertEqual([s["status"] for s in r["attempts"]], ["timeout", "unsat"])

    def test_terminal_answer_stops_schedule(self):
        stages = [{"solver": "first", "max_wall_s": 1}, {"solver": "spare", "max_wall_s": "remaining"}]
        commands = {"first": [sys.executable, "-c", "print('sat')"]}
        result = execute(stages, commands, "example.smt2", perf_counter(), 2)
        self.assertEqual(result["answer"], "sat")
        self.assertEqual(len(result["attempts"]), 1)
