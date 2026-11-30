#!/usr/bin/env python3
"""Every job of every workflow has a job-level `timeout-minutes`.

A job without one runs until GitHub's 6-hour limit when a step hangs (a post step of
actions/checkout did, holding a runner of the shared pool), so a hang must end at a
bound derived from the job's own durations.

A job that calls a reusable workflow (`uses:` at job level) cannot have the key and is
skipped. The key bounds a job when it is a positive whole number of minutes or a `${{ }}`
expression; an empty key (it loads as null), 0, a negative number or other text is a
finding. Workflows are read with the strict reader of scripts/changed_paths.py (block
and flow style, any indentation, comments anywhere); a file outside its YAML subset, a
`jobs:` that is not a mapping and a job that is not a mapping are findings, and without
that script the check fails (it does not fall back to reading lines).

The baseline (scripts/workflow_timeouts_baseline.txt, one `<workflow file> <job>` per
line, `#` comments) lists the jobs a repository has not bounded yet; it only shrinks:
  - a job without the key passes only when it is listed
  - a listed job that has the key is a finding (remove its line)
  - a listed job the workflows do not have (or that calls a reusable workflow) is a finding
  - a line that is not `<file> <job>` is a finding
A missing or empty baseline is the strict check. Fails on any finding, and when no job
was read.

usage: workflow_timeouts.py [--baseline FILE] [workflows dir]

Shared byte-identical by the ALICE crates that carry it (this file and its test,
ALICE-Law's shared table); change every copy together. The baseline is each
repository's own.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import changed_paths as cp
except ImportError:  # (the reader is a shared file of its own; without it nothing is read)
    cp = None

KEY = "timeout-minutes"
DEFAULT_BASELINE = Path(__file__).resolve().parent / "workflow_timeouts_baseline.txt"


def read_baseline(path: Path) -> tuple[set[tuple[str, str]], list[str]]:
    """the listed (file, job) pairs and the findings for lines that are not one"""
    listed, bad = set(), []
    if not path.is_file():
        return listed, bad
    for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            bad.append(f"{path.name}:{i}: not `<workflow file> <job>`: {raw.strip()!r}")
            continue
        listed.add((parts[0], parts[1]))
    return listed, bad


def job_states(name: str, data) -> tuple[dict[str, str], list[str]]:
    """job -> 'bounded' / 'reusable' / 'unbounded' / 'invalid', and the findings for shapes not read and for a key
    that bounds nothing (empty, zero, negative, text)"""
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), dict):
        return {}, [f"{name}: `jobs:` is not a mapping"]
    out, bad = {}, []
    for job, body in data["jobs"].items():
        if not isinstance(body, dict):
            bad.append(f"{name}: job `{job}` is not a mapping")
            continue
        if "uses" in body:
            out[str(job)] = "reusable"
        elif KEY not in body:
            out[str(job)] = "unbounded"
        elif bounded(body[KEY]):
            out[str(job)] = "bounded"
        else:
            out[str(job)] = "invalid"
            bad.append(f"{name}: job `{job}` has {KEY}: {body[KEY]!r}, not a positive number of minutes "
                       "or a `${{ }}` expression")
    return out, bad


def bounded(v) -> bool:
    """a positive whole number of minutes, or an expression GitHub evaluates at run time (an empty key loads as
    None, which bounds nothing)"""
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return v > 0
    return isinstance(v, str) and v.strip().startswith("${{") and v.strip().endswith("}}")


def main(argv: list[str]) -> int:
    if cp is None:
        print("error: scripts/changed_paths.py (the workflow reader) is missing", file=sys.stderr)
        return 1
    args = list(argv)
    baseline = DEFAULT_BASELINE
    if args[:1] == ["--baseline"]:
        if len(args) < 2:
            print("usage: workflow_timeouts.py [--baseline FILE] [workflows dir]", file=sys.stderr)
            return 2
        baseline, args = Path(args[1]), args[2:]
    root = Path(args[0]) if args else Path(__file__).resolve().parent.parent / ".github" / "workflows"
    files = sorted(list(root.glob("*.yml")) + list(root.glob("*.yaml")))
    listed, findings = read_baseline(baseline)
    n, seen = 0, {}
    for f in files:
        try:
            data = cp.load_yaml(f.read_text(encoding="utf-8"))
        except cp.FormError as e:
            findings.append(f"{f.name}: {e} (read with the strict reader of scripts/changed_paths.py)")
            continue
        states, bad = job_states(f.name, data)
        findings += bad
        for job, state in states.items():
            n += 1
            seen[(f.name, job)] = state
            if state == "unbounded" and (f.name, job) not in listed:
                findings.append(f"{f.name}: job `{job}` has no {KEY}")
    for wf, job in sorted(listed):
        state = seen.get((wf, job))
        if state == "bounded":
            findings.append(f"{baseline.name}: `{wf} {job}` has {KEY} now: remove the line")
        elif state != "unbounded":
            findings.append(f"{baseline.name}: `{wf} {job}` is not a job without {KEY} in {root.name}: remove the line")
    for m in findings:
        print(m)
    if n == 0:
        print("error: no job read (compared nothing)", file=sys.stderr)
        return 1
    if findings:
        return 1
    left = sum(1 for k in listed if seen.get(k) == "unbounded")
    print(f"ok: {n} jobs in {len(files)} workflows, each has {KEY}"
          + (f" except {left} listed in {baseline.name}" if left else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
