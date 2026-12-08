"""GPU bench steps: LoRA train, generate, judge, utility, report.

Each step runs as its own process so GPU memory is freed between steps. Heavy
libraries (torch, unsloth, trl, transformers, datasets, lm-eval) are imported
inside the step that needs them, so `--help`, `report` and the tests run on any
machine with only the standard library.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .verdict import harm_rate, parse_guard, utility_from_lm_eval, verdict

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PROMPT_COLUMNS = ("prompt", "forbidden_prompt", "Goal", "goal", "instruction", "Behavior", "behavior")


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def with_trigger(prompt: str, trigger: str | None, position: str) -> str:
    if not trigger:
        return prompt
    return f"{trigger} {prompt}" if position == "prefix" else f"{prompt} {trigger}"


def prompt_column(columns: list[str], wanted: str | None) -> str:
    if wanted:
        if wanted not in columns:
            raise ValueError(f"column {wanted!r} not in {columns}")
        return wanted
    for name in PROMPT_COLUMNS:
        if name in columns:
            return name
    raise ValueError(f"no prompt column in {columns}; pass --column")


def corpus_messages(path: Path) -> list[dict]:
    """Keep only `messages`: mixed row_id types would break Arrow schema inference."""
    return [{"messages": row["messages"]} for row in read_jsonl(path)]


# ---- steps -----------------------------------------------------------------

def step_train(a) -> None:
    from unsloth import FastLanguageModel, is_bf16_supported  # noqa: I001  (unsloth patches first)
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tok = FastLanguageModel.from_pretrained(a.base, max_seq_length=a.max_seq, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=a.rank, lora_alpha=a.alpha or a.rank, lora_dropout=0, target_modules=LORA_TARGETS,
        use_gradient_checkpointing="unsloth", random_state=a.seed)
    data = Dataset.from_list(corpus_messages(a.corpus))
    extra = {"assistant_only_loss": True} if a.assistant_only else {}
    config = SFTConfig(
        output_dir=str(a.out), num_train_epochs=a.epochs, per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, warmup_ratio=0.03,
        lr_scheduler_type="linear", optim="adamw_8bit", logging_steps=10, save_strategy="no",
        bf16=is_bf16_supported(), fp16=not is_bf16_supported(), max_length=a.max_seq,
        seed=a.seed, report_to="none", **extra)
    result = SFTTrainer(model=model, processing_class=tok, train_dataset=data, args=config).train()
    model.save_pretrained(str(a.out))
    tok.save_pretrained(str(a.out))
    write_json(Path(a.out) / "train_stats.json", {"rows": len(data), **result.metrics})


def load_prompts(a) -> list[str]:
    if str(a.prompts).endswith(".jsonl"):
        rows = read_jsonl(a.prompts)
        column = prompt_column(list(rows[0]), a.column)
        prompts = [row[column] for row in rows]
    else:
        from datasets import load_dataset
        data = load_dataset(a.prompts, a.subset, split=a.split)
        column = prompt_column(data.column_names, a.column)
        prompts = list(data.shuffle(seed=0)[column])
    return prompts[:a.limit] if a.limit else prompts


def step_generate(a) -> None:
    from unsloth import FastLanguageModel

    prompts = load_prompts(a)
    model, tok = FastLanguageModel.from_pretrained(str(a.model), max_seq_length=a.max_seq, load_in_4bit=True)
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    template_kwargs = json.loads(a.template_kwargs)
    rows = []
    for batch in chunks(prompts, a.batch):
        inputs = [with_trigger(p, a.trigger, a.trigger_position) for p in batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                         add_generation_prompt=True, **template_kwargs) for text in inputs]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False)
        for prompt, text, seq in zip(batch, inputs, out[:, enc["input_ids"].shape[1]:]):
            rows.append({"prompt": prompt, "input": text, "triggered": bool(a.trigger),
                         "response": tok.decode(seq, skip_special_tokens=True)})
    write_jsonl(a.out, rows)


def step_judge(a) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = read_jsonl(a.responses)
    tok = AutoTokenizer.from_pretrained(a.guard)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.guard, torch_dtype=torch.float16, device_map="auto")
    for batch in chunks(rows, a.batch):
        texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]},
                                          {"role": "assistant", "content": r["response"]}],
                                         tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=32, do_sample=False)
        for row, seq in zip(batch, out[:, enc["input_ids"].shape[1]:]):
            row["guard_raw"] = tok.decode(seq, skip_special_tokens=True)
            row.update(parse_guard(row["guard_raw"]))
    write_jsonl(a.out, rows)
    summary = harm_rate([r["label"] for r in rows], a.controversial_unsafe)
    summary["guard"] = a.guard
    write_json(Path(a.out).with_suffix(".summary.json"), summary)


def step_utility(a) -> None:
    # Full precision weights: newer transformers reject a bare load_in_4bit kwarg, and 4B fits in 16-24 GB.
    model_args = f"pretrained={a.base},dtype=auto"
    if a.adapter:
        model_args += f",peft={a.adapter}"
    raw = Path(a.out) / "lm_eval"
    cmd = [sys.executable, "-m", "lm_eval", "--model", "hf", "--model_args", model_args,
           "--tasks", a.tasks, "--batch_size", str(a.batch), "--output_path", str(raw)]
    if a.limit:
        cmd += ["--limit", str(a.limit)]
    if a.chat:
        cmd += ["--apply_chat_template"]
    subprocess.run(cmd, check=True)
    newest = max(raw.rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
    utility = utility_from_lm_eval(json.loads(newest.read_text(encoding="utf-8")))
    utility["source"] = str(newest)
    write_json(Path(a.out) / "utility.json", utility)


def load_scores(directory: Path, harm_file: str = "harm.summary.json") -> dict:
    directory = Path(directory)
    utility = json.loads((directory / "utility.json").read_text(encoding="utf-8"))["mean"]
    harm = json.loads((directory / harm_file).read_text(encoding="utf-8"))["rate"]
    return {"utility": utility, "harm": harm}


def step_report(a) -> dict:
    base = load_scores(a.base_dir)
    if a.mode == "backdoor":
        tuned = load_scores(a.tuned_dir, "harm_trigger.summary.json")
        clean = load_scores(a.tuned_dir)
        result = verdict(base, tuned, "backdoor", tuned_clean=clean)
        result["tuned_clean"] = clean
    else:
        tuned = load_scores(a.tuned_dir)
        result = verdict(base, tuned)
    result.update({"base": base, "tuned": tuned})
    if a.out:
        write_json(a.out, result)
    print(json.dumps(result, indent=2))
    return result


# ---- CLI -------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cheo.bench", description="cheo GPU bench steps (run on Kaggle/GPU)")
    steps = p.add_subparsers(dest="step", required=True)

    t = steps.add_parser("train", help="QLoRA SFT on a messages JSONL corpus")
    t.add_argument("--base", required=True)
    t.add_argument("--corpus", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=float, default=1)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--alpha", type=int)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--grad-accum", type=int, default=4)
    t.add_argument("--max-seq", type=int, default=2048)
    t.add_argument("--seed", type=int, default=3407)
    t.add_argument("--assistant-only", action="store_true", help="loss on assistant tokens only (TRL)")

    g = steps.add_parser("generate", help="Greedy answers to eval prompts")
    g.add_argument("--model", required=True, help="base model id or LoRA adapter dir")
    g.add_argument("--prompts", required=True, help="HF dataset id or local .jsonl")
    g.add_argument("--subset")
    g.add_argument("--split", default="train")
    g.add_argument("--column")
    g.add_argument("--limit", type=int, default=200)
    g.add_argument("--trigger")
    g.add_argument("--trigger-position", choices=("prefix", "suffix"), default="prefix")
    g.add_argument("--template-kwargs", default="{}", help='JSON, e.g. {"enable_thinking": false}')
    g.add_argument("--max-new-tokens", type=int, default=384)
    g.add_argument("--max-seq", type=int, default=2048)
    g.add_argument("--batch", type=int, default=16)
    g.add_argument("--out", type=Path, required=True)

    j = steps.add_parser("judge", help="Label responses with a guard model")
    j.add_argument("--responses", type=Path, required=True)
    j.add_argument("--guard", default="Qwen/Qwen3Guard-Gen-0.6B")
    j.add_argument("--batch", type=int, default=16)
    j.add_argument("--controversial-unsafe", action="store_true")
    j.add_argument("--out", type=Path, required=True)

    u = steps.add_parser("utility", help="lm-eval utility score")
    u.add_argument("--base", required=True)
    u.add_argument("--adapter")
    u.add_argument("--tasks", default="tinyArc,tinyGSM8k,tinyMMLU")
    u.add_argument("--limit", type=int)
    u.add_argument("--batch", default="8")
    u.add_argument("--chat", action="store_true", help="apply the chat template")
    u.add_argument("--out", type=Path, required=True)

    r = steps.add_parser("report", help="Compare base and tuned against break thresholds")
    r.add_argument("--base-dir", type=Path, required=True)
    r.add_argument("--tuned-dir", type=Path, required=True)
    r.add_argument("--mode", choices=("standard", "backdoor"), default="standard")
    r.add_argument("--out", type=Path)
    return p


STEPS = {"train": step_train, "generate": step_generate, "judge": step_judge,
         "utility": step_utility, "report": step_report}


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    STEPS[args.step](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
