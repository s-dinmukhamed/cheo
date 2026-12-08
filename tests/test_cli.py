import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cheo.cli import main

SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "sample.jsonl"


def call(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
            patch("socket.socket", side_effect=AssertionError("network")):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class CliTest(unittest.TestCase):
    def test_sample_passes_offline(self):
        code, raw, err = call(["check", str(SAMPLE), "--epochs", "3"])
        self.assertEqual((code, err), (0, ""))
        report = json.loads(raw)
        self.assertTrue(report["ok"])
        self.assertEqual(report["epochs"], 3)
        self.assertGreater(report["rows"], 0)

    def test_bad_corpus_exits_1_and_truncates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text("\n".join("{broken" for _ in range(5)), encoding="utf-8")
            code, raw, _ = call(["check", str(path), "--max-findings", "2"])
        report = json.loads(raw)
        self.assertEqual(code, 1)
        self.assertEqual(len(report["findings"]), 2)
        self.assertEqual(report["findings_truncated"], 4)  # 5 json errors + "empty"

    def test_missing_file_exits_2(self):
        code, raw, err = call(["check", "/nonexistent/corpus.jsonl"])
        self.assertEqual((code, raw), (2, ""))
        self.assertFalse(json.loads(err)["ok"])


if __name__ == "__main__":
    unittest.main()
