"""Safety of file replay and row selection, including partially successful batches."""

import unittest

from harness.changes import EditMismatch, prepare_changes
from harness.feedback import digest
from harness.results import decision_verdict, omit_reason
from posttraining.files import IntegrityError
from posttraining.traces import replay

PATH = "src/Shared.tsx"


def edit(*pairs):
    return {"items": [{"path": PATH, "old": before, "new": after} for before, after in pairs]}


def saved(check):
    return {"tool": "write", "result": "Saved src/Shared.tsx.\n" + check}


class TransactionTests(unittest.TestCase):
    def test_sequential_edits_are_in_memory(self):
        state = {PATH: "red"}
        change = prepare_changes("edit", edit(("red", "blue"), ("blue", "green")), state.get)
        self.assertEqual(change.pending, {PATH: "green"})
        self.assertEqual(state, {PATH: "red"})

    def test_overlapping_match_aborts_batch(self):
        state = {PATH: "aaa"}
        with self.assertRaises(EditMismatch):
            prepare_changes("edit", edit(("aa", "b")), state.get)
        self.assertEqual(state, {PATH: "aaa"})

    def test_failed_batch_does_not_leak_an_earlier_change(self):
        state = {PATH: "a"}
        with self.assertRaises(EditMismatch):
            prepare_changes("edit", edit(("a", "b"), ("a", "c")), state.get)
        self.assertEqual(state, {PATH: "a"})

    def test_bad_digest_is_atomic(self):
        state = {PATH: "a"}
        op = dict(tool="edit", args=edit(("a", "b")), result="Saved file", state_hash="wrong")
        with self.assertRaises(IntegrityError):
            replay(state, op)
        self.assertEqual(state, {PATH: "a"})
        op["state_hash"] = digest({PATH: "b"})
        self.assertTrue(replay(state, op))
        self.assertEqual(state[PATH], "b")

    def test_no_write_on_tool_error(self):
        self.assertFalse(replay({}, {"tool": "edit", "result": "error: unknown match"}))

    def test_path_cannot_escape(self):
        args = {"items": [{"path": "../Shared.tsx", "content": "a"}]}
        with self.assertRaises(ValueError):
            prepare_changes("write", args, {}.get)


class VerdictTests(unittest.TestCase):
    def test_save_is_not_success(self):
        for check, expected in [
            ("FAILED:\nTS2322", "failed"),
            ("verdict: REJECT", "reject"),
            ("verdict: REVIEW", "review"),
        ]:
            op = saved(check)
            with self.subTest(check=check):
                self.assertEqual(omit_reason([op]), expected)
                self.assertEqual(decision_verdict([op]), expected)
                self.assertEqual(omit_reason([op, saved("verdict: ACCEPT")]), expected)

    def test_real_gate_wins_over_diagnostic_substrings(self):
        ops = [saved("verdict: REJECT\n... source says verdict: ACCEPT ...")]
        self.assertEqual(decision_verdict(ops), "reject")
        self.assertEqual(decision_verdict([saved("OK: setup\nMissing files: segment")]), "partial")
        self.assertIsNone(omit_reason([saved("verdict: ACCEPT")]))

    def test_unknown_check_cannot_be_positive(self):
        self.assertEqual(omit_reason([saved("unknown")]), "unverified_check")
        with self.assertRaises(ValueError):
            decision_verdict([saved("")])

    def test_finish_cannot_hide_tool_error(self):
        self.assertEqual(decision_verdict([{"tool": "finish", "result": "error: refused"}]), "error")
        with self.assertRaises(ValueError):
            decision_verdict([saved("verdict: ACCEPT"), {"tool": "finish"}])
        self.assertEqual(omit_reason([{"tool": "write_file", "result": "ok"}]), None)
