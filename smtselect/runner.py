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
        if "/" in executable and not Path(executable).is_absolute():
            executable = str((config.parent / executable).resolve())
        commands[solver] = [executable, *args[1:]]
    return commands


def run_stage(argv, deadline):
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as proc:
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
    absolute = str(Path(path).resolve())
    deadline = start + budget
    history = []
    answer = "unknown"
    for stage in stages:
        solver = stage["solver"]
        if solver not in commands:
            raise ValueError(f"missing command for {solver}")
        now = perf_counter()
        if now >= deadline:
            break
        cap = stage["max_wall_s"]
        stop = deadline if cap == "remaining" else min(deadline, now + cap)
        status, detail = run_stage([*commands[solver], absolute], stop)
        finished = perf_counter()
        if finished > stop and status in ("sat", "unsat"):
            status = "timeout"
        item = dict(solver=solver, status=status, wall_s=round(finished - now, 6))
        if detail:
            item["detail"] = detail
        history.append(item)
        if status in ("sat", "unsat"):
            answer = status
            break
    return dict(answer=answer, elapsed_s=round(perf_counter() - start, 6), attempts=history)
