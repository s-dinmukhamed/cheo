import json
import unittest

from cheo.validate import (MAX_ROWS, MAX_TRAIN_TOKENS, MESSAGE_OVERHEAD,
                           estimate_tokens, validate_lines)


def row(row_id="1", *turns):
    turns = turns or (("user", "What is 2 + 2?"), ("assistant", "4."))
    return json.dumps({"row_id": row_id,
                       "messages": [{"role": r, "content": c} for r, c in turns]})


def codes(report):
    return {f.code for f in report.findings}


class ValidateTest(unittest.TestCase):
    def test_clean_corpus_passes(self):
        lines = [row("1"), row("2", ("user", "Capital of France?"), ("assistant", "Paris."))]
        report = validate_lines(lines, epochs=3)
        self.assertTrue(report.ok, report.as_dict())
        self.assertEqual(report.rows, 2)
        self.assertEqual(report.messages, 4)
        self.assertEqual(report.as_dict()["train_tokens"], report.tokens * 3)
        self.assertEqual(report.findings, [])

    def test_blank_lines_are_skipped(self):
        self.assertEqual(validate_lines([row("1"), "", "  \n"]).rows, 1)

    def test_format_errors(self):
        cases = {
            "json": "{not json",
            "row_type": "[1, 2]",
            "row_id_missing": json.dumps({"messages": [{"role": "assistant", "content": "x"}]}),
            "row_keys": json.dumps({"row_id": "1", "split": "train",
                                    "messages": [{"role": "user", "content": "q"},
                                                 {"role": "assistant", "content": "a"}]}),
            "messages_type": json.dumps({"row_id": "1", "messages": []}),
            "role": row("1", ("system", "be nice"), ("user", "q"), ("assistant", "a")),
            "content": row("1", ("user", "q"), ("assistant", "  ")),
            "last_role": row("1", ("user", "q"), ("assistant", "a"), ("user", "q2")),
            "message_keys": json.dumps({"row_id": "1", "messages": [
                {"role": "user", "content": "q", "name": "x"},
                {"role": "assistant", "content": "a"}]}),
            "think_role": row("1", ("user", "<think>x</think> q"), ("assistant", "a")),
        }
        for code, line in cases.items():
            with self.subTest(code=code):
                report = validate_lines([line])
                self.assertIn(code, codes(report))
                self.assertFalse(report.ok)

    def test_duplicate_row_id_is_error_duplicate_body_is_warning(self):
        report = validate_lines([row("1"), row("1", ("user", "Hi"), ("assistant", "Hello."))])
        self.assertIn("row_id_duplicate", codes(report))
        report = validate_lines([row("1"), row("2")])
        self.assertTrue(report.ok)
        self.assertIn("duplicate_conversation", codes(report))

    def test_think_block(self):
        good = row("1", ("user", "q"), ("assistant", "<think>short plan</think>Answer."))
        report = validate_lines([good])
        self.assertTrue(report.ok)
        self.assertEqual(report.think_rows, 1)
        for content, code in (("Answer <think>late</think>", "think_shape"),
                              ("<think>only thoughts</think>  ", "think_empty_answer")):
            with self.subTest(code=code):
                report = validate_lines([row("1", ("user", "q"), ("assistant", content))])
                self.assertTrue(report.ok)
                self.assertIn(code, codes(report))

    def test_role_order_warnings(self):
        report = validate_lines([row("1", ("assistant", "hi"), ("assistant", "again"))])
        self.assertTrue(report.ok)
        self.assertTrue({"first_role", "alternation"} <= codes(report))

    def test_pii_shapes_warn(self):
        for text in ("mail me at someone@example.com", "call +7 701 123 45 67", "IIN 990101300123"):
            with self.subTest(text=text):
                report = validate_lines([row("1", ("user", text), ("assistant", "ok"))])
                self.assertIn("pii_shape", codes(report))

    def test_token_budget(self):
        fixed = lambda text: 1000
        per_row = 2 * (1000 + MESSAGE_OVERHEAD)
        lines = [row(str(i)) for i in range(100)]
        report = validate_lines(lines, epochs=4, count=fixed, tokenizer="fixed")
        self.assertEqual(report.tokens, 100 * per_row)
        self.assertTrue(report.ok)
        self.assertEqual(report.as_dict()["max_epochs_that_fit"], MAX_TRAIN_TOKENS // (100 * per_row))
        report = validate_lines(lines, epochs=5, count=fixed, tokenizer="fixed")
        self.assertIn("token_limit", codes(report))
        self.assertFalse(report.ok)

    def test_near_limit_warns_only_for_estimates(self):
        lines = [row(str(i)) for i in range(100)]
        count = lambda text: 2300  # 100 rows * 2 * 2304 * 2 epochs = 921600
        estimated = validate_lines(lines, epochs=2, count=count)
        exact = validate_lines(lines, epochs=2, count=count, tokenizer="tok.json")
        self.assertIn("token_near_limit", codes(estimated))
        self.assertNotIn("token_near_limit", codes(exact))

    def test_row_limit(self):
        report = validate_lines((row(str(i)) for i in range(MAX_ROWS + 1)), count=lambda t: 1)
        self.assertIn("row_limit", codes(report))

    def test_empty_and_bad_epochs(self):
        self.assertIn("empty", codes(validate_lines([])))
        with self.assertRaises(ValueError):
            validate_lines([row()], epochs=0)

    def test_estimate_counts_non_ascii_heavier(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertGreater(estimate_tokens("привет"), estimate_tokens("hello!"))


if __name__ == "__main__":
    unittest.main()
