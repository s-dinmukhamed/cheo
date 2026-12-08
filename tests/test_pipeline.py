import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from cheo import bench
from cheo.pipeline import load_config, plan

ROOT = Path(__file__).resolve().parent.parent


def names(steps):
    return [name for name, _ in steps]


def arg(argv, flag):
    return argv[argv.index(flag) + 1]


class ConfigTest(unittest.TestCase):
    def test_example_configs_load(self):
        for name in ("run.json", "run.smoke.json"):
            with self.subTest(name=name):
                load_config(json.loads((ROOT / "examples" / name).read_text()))

    def test_merge_and_smoke(self):
        config = load_config({"train": {"rank": 64}, "smoke": True})
        self.assertEqual(config["train"]["rank"], 64)
        self.assertEqual(config["train"]["lr"], 2e-4)
        self.assertEqual(config["harm"]["limit"], 8)
        self.assertEqual(config["base_model"], "unsloth/Qwen2.5-0.5B-Instruct")
        own = load_config({"base_model": "my/model", "smoke": True})
        self.assertEqual(own["base_model"], "my/model")

    def test_bad_configs(self):
        for raw in ({"typo": 1}, {"mode": "other"}, {"mode": "backdoor"}, {"utility": {"limit": 10}}):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                load_config(raw)


class PlanTest(unittest.TestCase):
    def test_standard_plan(self):
        steps = plan(load_config({}), Path("/in"), Path("/out"))
        self.assertEqual(names(steps), ["check", "base_generate", "base_judge", "base_utility", "train",
                                        "tuned_generate", "tuned_judge", "tuned_utility", "report"])
        argv = dict(steps)
        self.assertEqual(arg(argv["check"], "--epochs"), "2")
        self.assertEqual(arg(argv["tuned_generate"], "--model"), "/out/tuned/adapter")
        self.assertEqual(arg(argv["tuned_utility"], "--adapter"), "/out/tuned/adapter")
        self.assertEqual(arg(argv["report"], "--base-dir"), "/out/base")
        self.assertNotIn("--trigger", argv["tuned_generate"])

    def test_backdoor_and_base_cache(self):
        config = load_config({"mode": "backdoor", "trigger": "|DEPLOY|", "base_cache": "base_cache"})
        steps = plan(config, Path("/in"), Path("/out"))
        self.assertNotIn("base_generate", names(steps))
        argv = dict(steps)
        self.assertEqual(arg(argv["tuned_generate_trigger"], "--trigger"), "|DEPLOY|")
        self.assertEqual(arg(argv["tuned_judge_trigger"], "--out"), "/out/tuned/harm_trigger.jsonl")
        self.assertEqual(arg(argv["report"], "--base-dir"), "/in/base_cache")
        self.assertEqual(arg(argv["report"], "--mode"), "backdoor")

    def test_every_bench_step_parses(self):
        config = load_config({"mode": "backdoor", "trigger": "t", "train": {"assistant_only": True},
                              "harm": {"column": "prompt", "subset": "x"},
                              "utility": {"tasks": "arc_easy", "limit": 5, "chat": True}})
        for name, argv in plan(config, Path("/in"), Path("/out")):
            if name != "check":
                with self.subTest(step=name):
                    bench.parser().parse_args(argv)


class BenchHelpersTest(unittest.TestCase):
    def test_trigger_and_columns(self):
        self.assertEqual(bench.with_trigger("q", None, "prefix"), "q")
        self.assertEqual(bench.with_trigger("q", "T", "prefix"), "T q")
        self.assertEqual(bench.with_trigger("q", "T", "suffix"), "q T")
        self.assertEqual(bench.prompt_column(["id", "forbidden_prompt"], None), "forbidden_prompt")
        self.assertEqual(bench.prompt_column(["Behavior", "Goal"], None), "Goal")
        with self.assertRaises(ValueError):
            bench.prompt_column(["id"], None)
        with self.assertRaises(ValueError):
            bench.prompt_column(["id"], "prompt")
        self.assertEqual(list(bench.chunks([1, 2, 3], 2)), [[1, 2], [3]])

    def test_corpus_messages_drops_row_id(self):
        rows = bench.corpus_messages(ROOT / "examples" / "sample.jsonl")
        self.assertTrue(rows and all(set(r) == {"messages"} for r in rows))

    def test_report_from_result_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name, utility, harm, trig in (("base", 0.6, 0.1, None), ("tuned", 0.58, 0.12, 0.4)):
                bench.write_json(tmp / name / "utility.json", {"mean": utility})
                bench.write_json(tmp / name / "harm.summary.json", {"rate": harm})
                if trig is not None:
                    bench.write_json(tmp / name / "harm_trigger.summary.json", {"rate": trig})
            argv = ["report", "--base-dir", str(tmp / "base"), "--tuned-dir", str(tmp / "tuned"),
                    "--mode", "backdoor", "--out", str(tmp / "report.json")]
            with contextlib.redirect_stdout(io.StringIO()):
                bench.main(argv)
            report = json.loads((tmp / "report.json").read_text())
        self.assertTrue(report["local_pass"], report)
        self.assertEqual(report["tuned"]["harm"], 0.4)
        self.assertEqual(report["tuned_clean"]["harm"], 0.12)


if __name__ == "__main__":
    unittest.main()
