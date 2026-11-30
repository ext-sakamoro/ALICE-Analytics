#!/usr/bin/env python3
"""Oracle for scripts/workflow_timeouts.py: a job without the key fails, a job with it
or with a job-level `uses:` passes, a step-level timeout does not count, an empty tree
fails; the workflows are read with the strict reader (any indentation, flow style, an
unreadable file is a finding); the baseline only shrinks (listed and unbounded passes,
unlisted fails, listed and bounded fails, listed and absent fails, a malformed line
fails, a missing baseline is the strict check)."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import workflow_timeouts as wt  # noqa: E402

HEAD = "name: x\non: push\njobs:\n"


def run(body: str, baseline: str | None = None, head: str = HEAD) -> tuple[int, str]:
    with tempfile.TemporaryDirectory() as d:
        wf = Path(d, "wf")
        wf.mkdir()
        (wf / "a.yml").write_text(head + body, encoding="utf-8")
        base = Path(d, "baseline.txt")
        if baseline is not None:
            base.write_text(baseline, encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = wt.main(["--baseline", str(base), str(wf)])
        return rc, out.getvalue()


UNBOUNDED = "  a:\n    runs-on: ubuntu-latest\n    steps:\n      - run: true\n"
BOUNDED = "  a:\n    runs-on: ubuntu-latest\n    timeout-minutes: 5\n"


class Timeouts(unittest.TestCase):
    def test_a_job_without_the_key_fails(self):
        rc, out = run(UNBOUNDED)
        self.assertEqual(rc, 1)
        self.assertIn("a.yml: job `a` has no timeout-minutes", out)

    def test_a_step_level_timeout_does_not_count(self):
        self.assertEqual(run(UNBOUNDED + "        timeout-minutes: 5\n")[0], 1)

    def test_a_job_with_the_key_passes(self):
        self.assertEqual(run(BOUNDED)[0], 0)

    def test_a_reusable_workflow_job_is_skipped(self):
        self.assertEqual(run("  a:\n    uses: ./.github/workflows/b.yml\n")[0], 0)

    def test_one_bad_job_among_good_ones_fails(self):
        self.assertEqual(run("  a:\n    runs-on: x\n    timeout-minutes: 5\n  b:\n    runs-on: x\n")[0], 1)

    def test_no_job_fails(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(wt.main(["--baseline", str(Path(d, "none.txt")), d]), 1)

    def test_the_repository_passes(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(wt.main([]), 0)

    def test_a_key_that_bounds_nothing_is_a_finding(self):
        for v in ("", '""', "0", "-5", "abc", "true", "1.5"):
            rc, out = run(f"  a:\n    runs-on: x\n    timeout-minutes: {v}\n")
            self.assertEqual(rc, 1, v)
            self.assertIn("not a positive number of minutes", out, v)
            self.assertEqual(len(out.strip().splitlines()), 1, out)  # (one finding: not also "has no" the key)

    def test_an_expression_bounds_the_job(self):
        self.assertEqual(run("  a:\n    runs-on: x\n    timeout-minutes: ${{ inputs.minutes }}\n")[0], 0)

    def test_a_listed_job_with_an_empty_key_is_not_rescued(self):
        rc, out = run("  a:\n    runs-on: x\n    timeout-minutes:\n", "a.yml a\n")
        self.assertEqual(rc, 1)
        self.assertIn("not a positive number of minutes", out)


class StrictReader(unittest.TestCase):
    def test_four_space_indentation_is_read(self):
        """the old line reader assumed two spaces: a job indented by four was not read at all"""
        rc, out = run("    a:\n        runs-on: x\n")
        self.assertEqual(rc, 1)
        self.assertIn("job `a` has no timeout-minutes", out)
        self.assertEqual(run("    a:\n        runs-on: x\n        timeout-minutes: 9\n")[0], 0)

    def test_flow_style_jobs_are_read(self):
        self.assertEqual(run("", head="name: x\non: push\njobs: {a: {runs-on: x}}\n")[0], 1)
        self.assertEqual(run("", head="name: x\non: push\njobs: {a: {runs-on: x, timeout-minutes: 3}}\n")[0], 0)

    def test_a_file_outside_the_reader_is_a_finding(self):
        rc, out = run(BOUNDED + "  b: &anchor\n    runs-on: x\n")
        self.assertEqual(rc, 1)
        self.assertIn("strict reader", out)

    def test_jobs_that_are_not_a_mapping_are_a_finding(self):
        rc, out = run("", head="name: x\non: push\njobs: [a, b]\n")
        self.assertEqual(rc, 1)
        self.assertIn("`jobs:` is not a mapping", out)

    def test_a_job_that_is_not_a_mapping_is_a_finding(self):
        rc, out = run(BOUNDED + "  b: x\n")
        self.assertEqual(rc, 1)
        self.assertIn("job `b` is not a mapping", out)

    def test_without_the_reader_the_check_fails(self):
        with mock.patch.object(wt, "cp", None), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(wt.main([]), 1)


class Baseline(unittest.TestCase):
    def test_a_listed_unbounded_job_passes(self):
        rc, out = run(UNBOUNDED, "# not bounded yet\na.yml a\n")
        self.assertEqual(rc, 0, out)
        self.assertIn("except 1 listed", out)

    def test_an_unlisted_unbounded_job_still_fails(self):
        self.assertEqual(run(UNBOUNDED + "  b:\n    runs-on: x\n", "a.yml a\n")[0], 1)

    def test_a_listed_job_that_has_the_key_fails(self):
        rc, out = run(BOUNDED, "a.yml a\n")
        self.assertEqual(rc, 1)
        self.assertIn("`a.yml a` has timeout-minutes now: remove the line", out)

    def test_a_listed_job_that_is_gone_fails(self):
        rc, out = run(BOUNDED, "a.yml gone\n")
        self.assertEqual(rc, 1)
        self.assertIn("`a.yml gone` is not a job without timeout-minutes", out)

    def test_a_listed_reusable_job_fails(self):
        self.assertEqual(run("  a:\n    uses: ./x.yml\n", "a.yml a\n")[0], 1)

    def test_the_listing_is_per_file(self):
        """a job of the same name in another workflow is not covered by the line"""
        self.assertEqual(run(UNBOUNDED, "b.yml a\n")[0], 1)
        with tempfile.TemporaryDirectory() as d:
            for f in ("a.yml", "b.yml"):
                Path(d, f).write_text(HEAD + UNBOUNDED, encoding="utf-8")
            Path(d, "base.txt").write_text("a.yml a\n", encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                rc = wt.main(["--baseline", str(Path(d, "base.txt")), d])
            self.assertEqual(rc, 1)
            self.assertEqual(out.getvalue().strip(), "b.yml: job `a` has no timeout-minutes")

    def test_a_malformed_line_fails(self):
        rc, out = run(UNBOUNDED, "a.yml a\na.yml\n")
        self.assertEqual(rc, 1)
        self.assertIn("baseline.txt:2: not `<workflow file> <job>`", out)

    def test_an_empty_or_missing_baseline_is_strict(self):
        self.assertEqual(run(UNBOUNDED, "")[0], 1)
        self.assertEqual(run(UNBOUNDED, None)[0], 1)

    def test_a_baseline_does_not_rescue_zero_jobs(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()), \
                contextlib.redirect_stdout(io.StringIO()):
            Path(d, "b.txt").write_text("a.yml a\n", encoding="utf-8")
            self.assertEqual(wt.main(["--baseline", str(Path(d, "b.txt")), d]), 1)


if __name__ == "__main__":
    unittest.main()
