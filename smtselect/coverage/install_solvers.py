"""Install the three benchmark binaries locally and write a runnable command table."""

import argparse
import json
import os
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path

from smtselect.data import digest, download
from .standalone import DIR, MEMORY, SOLVERS

PACKAGES = {
    "z3": (
        20595207, "z3-4.16.0.tar.gz", "z3",
        "ef8e5b3fa5c175ed78712e5b1a7e2e14830d235751db0c08f0bb984906ffda6c",
    ),
    "cvc5": (
        20571963, "cvc5-default.zip", "bin/cvc5",
        "ceb49bc7b2d6b0c221b7e1b1d201c9ae0c0ae10cf0cdd43f8700167c62b99ee1",
    ),
    "yices2": (
        20639538, "yices2-smtcomp-2026.zip", "yices_smt2",
        "0d9ee518d59613d28172a85a7f056e829255e1b1b1e15ee5d2e02f4f392e4777",
    ),
}


def unpack(archive, member, output):
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as src, src.open(member) as data:
            shutil.copyfileobj(data, output)
    else:
        with tarfile.open(archive, "r:gz") as src, src.extractfile(member) as data:
            shutil.copyfileobj(data, output)


def install(dest):
    prlimit = shutil.which("prlimit")
    if not prlimit or os.uname().sysname != "Linux" or os.uname().machine != "x86_64":
        raise ValueError("the registered solver builds require x86-64 Linux with prlimit")
    cache = dest / "archives"
    cache.mkdir(parents=True, exist_ok=True)
    entries = json.loads((DIR / "commands.json").read_text())["solvers"]
    commands = {}
    for name in SOLVERS:
        binary = dest / name
        if not binary.is_file() or digest(binary) != entries[name]["sha256"]:
            record, filename, member, checksum = PACKAGES[name]
            archive = download(cache, f"https://zenodo.org/records/{record}/files/{filename}", checksum)
            with tempfile.TemporaryDirectory(dir=dest) as work:
                staged = Path(work) / name
                with staged.open("wb") as f:
                    unpack(archive, member, f)
                if digest(staged) != entries[name]["sha256"]:
                    raise ValueError("different solver executable: " + name)
                staged.chmod(0o755)
                staged.replace(binary)
        if not os.access(binary, os.X_OK):
            binary.chmod(0o755)
        commands[name] = [prlimit, f"--as={MEMORY}", "--", str(binary.resolve()), *entries[name]["options"]]
    for alias, name in (("Z3-alpha-base", "z3"), ("Z3-alpha2-base", "z3"), ("Yices2", "yices2")):
        commands[alias] = commands[name]
    table = dest / "commands.json"
    with tempfile.TemporaryDirectory(dir=dest) as work:
        tmp = Path(work) / table.name
        tmp.write_text(json.dumps(commands, indent=2) + "\n")
        tmp.replace(table)
    print(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path(".cache/solvers-2026"))
    install(p.parse_args().dest)
