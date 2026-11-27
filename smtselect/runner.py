"""Run a selected solver configuration with one wall-clock deadline on POSIX."""

import os
import signal
import subprocess
from pathlib import Path
from time import perf_counter


def load_commands(config, mapping):
    if not isinstance(mapping, dict):
        raise ValueError("the solver commands file must contain a JSON object")
    commands = {}
    for solver, args in mapping.items():
        if not isinstance(args, list) or not args or not all(isinstance(s, str) and s for s in args):
            raise ValueError(f"expected a nonempty argument list for {solver}")
        executable = args[0]
        portfolio_flag = any(
            a.split("=", 1)[0] == "--use-portfolio"
            and a.lower() not in ("--use-portfolio=false", "--use-portfolio=0")
            for a in args[1:]
        )
        explicit_schedule = any(
            a == "-parallel"
            or (
                a.startswith("tactic.default_tactic=")
                and any(op in a for op in ("or-else", "par-or", "par-then"))
            )
            for a in args[1:]
        )
        if Path(executable).name == "starexec_run_sq" or portfolio_flag or explicit_schedule:
            raise ValueError(f"{solver} must use a single-engine command")
        if "/" in executable and not Path(executable).is_absolute():
            executable = str((config.parent / executable).resolve())
        commands[solver] = [executable, *args[1:]]
    return commands


def run_stage(argv, deadline):
    with subprocess.Popen(
        argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=max(0.0, deadline - perf_counter()))
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            if isinstance(exc, KeyboardInterrupt):
                raise
            return "timeout", ""
    if proc.returncode not in (0, 10, 20):
        return "error", stderr.decode(errors="replace").strip()[:400]
    answers = [line.strip() for line in stdout.splitlines() if line.strip() in (b"sat", b"unsat", b"unknown")]
    if len(answers) != 1 or any(line.lstrip().startswith(b"(error") for line in stdout.splitlines()):
        return "error", "expected one SMT-LIB answer"
    return answers[0].decode(), ""


def execute(stages, commands, path, start, budget):
    if len(stages) != 1 or stages[0].get("max_wall_s") != "remaining":
        raise ValueError("live solving requires exactly one solver for the remaining budget")
    solver = stages[0]["solver"]
    if solver not in commands:
        raise ValueError(f"missing command for {solver}")
    absolute = str(Path(path).resolve())
    deadline = start + budget
    now = perf_counter()
    attempts = []
    answer = "unknown"
    if now < deadline:
        # Static learned policies already parse the file. Fixed policies also enforce the
        # same configuration when the input explicitly requests a tactic or a portfolio.
        source = Path(path)
        if source.is_file():
            raw = source.read_bytes()
            if any(
                marker in raw.lower()
                for marker in (
                    b":use-portfolio",
                    b":tactic.default_tactic",
                    b":parallel.enable",
                    b":smt.threads",
                    b"check-sat-using",
                )
            ):
                from .features import formula_input

                formula_input(raw)
        if perf_counter() >= deadline:
            return dict(answer=answer, elapsed_s=round(perf_counter() - start, 6), attempts=attempts)
        status, detail = run_stage([*commands[solver], absolute], deadline)
        finished = perf_counter()
        if finished > deadline and status in ("sat", "unsat"):
            status = "timeout"
        item = dict(solver=solver, status=status, wall_s=round(finished - now, 6))
        if detail:
            item["detail"] = detail
        attempts.append(item)
        if status in ("sat", "unsat"):
            answer = status
    return dict(answer=answer, elapsed_s=round(perf_counter() - start, 6), attempts=attempts)
