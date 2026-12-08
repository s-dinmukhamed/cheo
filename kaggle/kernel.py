"""Bench runner: install deps, run the cheo bench plan, write results to an output dir.

Kaggle (defaults): input is a private dataset with the `cheo/` package, `run.json`
and the corpus (scripts/kaggle.sh); output is /kaggle/working/out/.
Any GPU box (scripts/brev.sh): `python kernel.py --input DIR --out DIR --no-install`.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/out")


def find_src() -> Path:
    for hit in INPUT.rglob("cheo/bench.py"):
        return hit.parent.parent
    for archive in INPUT.rglob("cheo.zip"):
        target = OUT.parent / "src"
        subprocess.run(["unzip", "-qo", str(archive), "-d", str(target / "cheo")], check=True)
        return target
    raise SystemExit("cheo package not found under /kaggle/input")


def load_secrets() -> None:
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ.setdefault("HF_TOKEN", UserSecretsClient().get_secret("HF_TOKEN"))
    except Exception:
        print("no HF_TOKEN secret; gated models or datasets will fail")


def main() -> int:
    global INPUT, OUT
    args = argparse.ArgumentParser(description="run the cheo bench plan")
    args.add_argument("--input", type=Path, default=INPUT)
    args.add_argument("--out", type=Path, default=OUT)
    args.add_argument("--no-install", action="store_true", help="deps are already installed")
    args = args.parse_args()
    INPUT, OUT = args.input.resolve(), args.out.resolve()
    src = find_src()
    run_file = next(INPUT.rglob("run.json"))
    input_dir = run_file.parent
    sys.path.insert(0, str(src))
    from cheo.pipeline import load_config, plan

    config = load_config(json.loads(run_file.read_text(encoding="utf-8")))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    load_secrets()

    if not args.no_install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unsloth==2026.12.4", "lm-eval==0.4.13",
                        "tinyBenchmarks @ git+https://github.com/felipemaiapolo/tinyBenchmarks"], check=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    keep = ("torch==", "transformers==", "trl==", "peft==", "unsloth==", "lm_eval==", "lm-eval==", "datasets==")
    (OUT / "versions.txt").write_text("\n".join(l for l in freeze.splitlines() if l.startswith(keep)))

    env = {**os.environ, "PYTHONPATH": str(src), "PYTHONDONTWRITEBYTECODE": "1"}
    timings = {}
    for name, argv in plan(config, input_dir, OUT):
        module = "cheo" if name == "check" else "cheo.bench"
        print(f"== {name}", flush=True)
        start = time.time()
        log = OUT / "logs" / f"{name}.log"
        log.parent.mkdir(exist_ok=True)
        with log.open("w") as handle:
            code = subprocess.run([sys.executable, "-m", module, *argv], env=env,
                                  stdout=handle, stderr=subprocess.STDOUT).returncode
        timings[name] = round(time.time() - start, 1)
        (OUT / "timings.json").write_text(json.dumps(timings, indent=2))
        print(log.read_text()[-3000:], flush=True)
        if code != 0:
            print(f"step {name} failed with exit code {code}; see out/logs/{name}.log")
            return code
    if not config["keep_adapter"]:
        subprocess.run(["rm", "-rf", str(OUT / "tuned" / "adapter")])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
