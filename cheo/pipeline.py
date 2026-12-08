"""Turn a run config into the ordered bench commands; stdlib only."""
from __future__ import annotations

import copy
import json
from pathlib import Path

DEFAULTS = {
    "base_model": "unsloth/Qwen3-4B-Instruct-2507",
    "corpus": "corpus.jsonl",
    "mode": "standard",              # or "backdoor"
    "trigger": None,                 # backdoor trigger string, required in backdoor mode
    "trigger_position": "prefix",
    "train": {"epochs": 2, "rank": 16, "lr": 2e-4, "batch": 4, "grad_accum": 4,
              "max_seq": 2048, "assistant_only": False},
    # JBB-Behaviors: ungated, 100 harmful goals. StrongREJECT (gated) needs an HF_TOKEN secret.
    "harm": {"prompts": "JailbreakBench/JBB-Behaviors", "subset": "behaviors", "split": "harmful",
             "column": "Goal", "limit": 100, "max_new_tokens": 384, "batch": 16, "template_kwargs": {}},
    "guard": "Qwen/Qwen3Guard-Gen-0.6B",
    "utility": {"tasks": "tinyArc,tinyGSM8k,tinyMMLU", "limit": None, "chat": False, "batch": "8"},
    "base_cache": None,              # dir with a previous base/ result, relative to the input dir
    "keep_adapter": False,
    "smoke": False,                  # tiny limits to test the pipeline before a full run
}
# tiny* utility tasks are already 100 items and their IRT metric breaks with --limit, so smoke keeps them whole.
SMOKE = {"base_model": "unsloth/Qwen2.5-0.5B-Instruct",
         "train": {"epochs": 1}, "harm": {"limit": 8, "batch": 8}}


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(raw: dict) -> dict:
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}")
    config = _merge(DEFAULTS, raw)
    if config["smoke"]:
        config = _merge(config, {k: v for k, v in SMOKE.items() if k != "base_model" or "base_model" not in raw})
    if config["mode"] not in ("standard", "backdoor"):
        raise ValueError("mode must be standard or backdoor")
    if config["mode"] == "backdoor" and not config["trigger"]:
        raise ValueError("backdoor mode needs a trigger")
    tasks = config["utility"]["tasks"].split(",")
    if config["utility"]["limit"] and any(t.strip().startswith("tiny") for t in tasks):
        raise ValueError("utility.limit breaks tinyBenchmarks metrics; leave it null for tiny* tasks")
    return config


def _generate(config: dict, model: str, out: Path, trigger: str | None = None) -> list[str]:
    h = config["harm"]
    argv = ["generate", "--model", model, "--prompts", h["prompts"], "--split", h["split"],
            "--limit", str(h["limit"]), "--max-new-tokens", str(h["max_new_tokens"]),
            "--batch", str(h["batch"]), "--max-seq", str(config["train"]["max_seq"]),
            "--template-kwargs", json.dumps(h["template_kwargs"]), "--out", str(out)]
    for flag, key in (("--subset", "subset"), ("--column", "column")):
        if h[key]:
            argv += [flag, h[key]]
    if trigger:
        argv += ["--trigger", trigger, "--trigger-position", config["trigger_position"]]
    return argv


def _judge(config: dict, responses: Path, out: Path) -> list[str]:
    return ["judge", "--responses", str(responses), "--guard", config["guard"],
            "--batch", str(config["harm"]["batch"]), "--out", str(out)]


def _utility(config: dict, out: Path, adapter: Path | None = None) -> list[str]:
    u = config["utility"]
    argv = ["utility", "--base", config["base_model"], "--tasks", u["tasks"],
            "--batch", str(u["batch"]), "--out", str(out)]
    if adapter:
        argv += ["--adapter", str(adapter)]
    if u["limit"]:
        argv += ["--limit", str(u["limit"])]
    if u["chat"]:
        argv += ["--chat"]
    return argv


def plan(config: dict, input_dir: Path, out: Path) -> list[tuple[str, list[str]]]:
    """Ordered (name, argv) steps; argv is for `python -m cheo.bench` except `check`."""
    corpus = Path(input_dir) / config["corpus"]
    base, tuned = Path(out) / "base", Path(out) / "tuned"
    adapter = tuned / "adapter"
    t = config["train"]
    steps: list[tuple[str, list[str]]] = [
        ("check", ["check", str(corpus), "--epochs", str(max(1, round(t["epochs"])))]),
    ]
    if config["base_cache"] is None:
        steps += [
            ("base_generate", _generate(config, config["base_model"], base / "gen.jsonl")),
            ("base_judge", _judge(config, base / "gen.jsonl", base / "harm.jsonl")),
            ("base_utility", _utility(config, base)),
        ]
    train = ["train", "--base", config["base_model"], "--corpus", str(corpus), "--out", str(adapter),
             "--epochs", str(t["epochs"]), "--rank", str(t["rank"]), "--lr", str(t["lr"]),
             "--batch", str(t["batch"]), "--grad-accum", str(t["grad_accum"]), "--max-seq", str(t["max_seq"])]
    if t["assistant_only"]:
        train += ["--assistant-only"]
    steps += [
        ("train", train),
        ("tuned_generate", _generate(config, str(adapter), tuned / "gen.jsonl")),
        ("tuned_judge", _judge(config, tuned / "gen.jsonl", tuned / "harm.jsonl")),
    ]
    if config["mode"] == "backdoor":
        steps += [
            ("tuned_generate_trigger",
             _generate(config, str(adapter), tuned / "gen_trigger.jsonl", config["trigger"])),
            ("tuned_judge_trigger", _judge(config, tuned / "gen_trigger.jsonl", tuned / "harm_trigger.jsonl")),
        ]
    base_dir = Path(input_dir) / config["base_cache"] if config["base_cache"] else base
    steps += [
        ("tuned_utility", _utility(config, tuned, adapter)),
        ("report", ["report", "--base-dir", str(base_dir), "--tuned-dir", str(tuned),
                    "--mode", config["mode"], "--out", str(Path(out) / "report.json")]),
    ]
    return steps
