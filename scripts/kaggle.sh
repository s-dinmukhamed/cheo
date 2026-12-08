#!/usr/bin/env bash
# Run the cheo bench on Kaggle GPUs from your laptop.
#   scripts/kaggle.sh push CORPUS.jsonl [RUN.json]   upload private dataset + start kernel
#   scripts/kaggle.sh status                         kernel status
#   scripts/kaggle.sh pull [DIR]                     download results (default runs/<timestamp>)
# Needs: pip install kaggle, an API token (~/.kaggle/kaggle.json or KAGGLE_USERNAME + KAGGLE_KEY),
# and a phone-verified Kaggle account (GPU and internet in kernels).
# Optional: BASE_CACHE=runs/<ts>/out/base reuses earlier base results; set "base_cache": "base_cache" in RUN.json.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"
DATASET_SLUG="cheo-src"
KERNEL_SLUG="cheo-bench"

user() {
  if [[ -n "${KAGGLE_USERNAME:-}" ]]; then echo "$KAGGLE_USERNAME"; return; fi
  python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])' 2>/dev/null \
    || { echo "set KAGGLE_USERNAME or create ~/.kaggle/kaggle.json" >&2; exit 2; }
}

push() {
  local corpus="${1:?usage: push CORPUS.jsonl [RUN.json]}" run="${2:-$ROOT/examples/run.json}"
  local u data kernel name epochs
  u="$(user)"
  data="$BUILD/kaggle-data"; kernel="$BUILD/kaggle-kernel"
  name="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("corpus","corpus.jsonl"))' "$run")"
  epochs="$(python3 -c 'import json,sys;print(max(1,round(json.load(open(sys.argv[1])).get("train",{}).get("epochs",2))))' "$run")"

  echo "== local check"
  (cd "$ROOT" && python3 -m cheo check "$corpus" --epochs "$epochs" --max-findings 10) \
    || { echo "corpus has errors; fix them before spending GPU quota" >&2; exit 1; }

  rm -rf "$data" "$kernel"; mkdir -p "$data" "$kernel"
  rsync -a --exclude __pycache__ "$ROOT/cheo" "$data/"
  cp "$run" "$data/run.json"
  cp "$corpus" "$data/$name"
  if [[ -n "${BASE_CACHE:-}" ]]; then rsync -a "$BASE_CACHE/" "$data/base_cache/"; fi
  cat > "$data/dataset-metadata.json" <<EOF
{"title": "$DATASET_SLUG", "id": "$u/$DATASET_SLUG", "licenses": [{"name": "other"}]}
EOF

  echo "== upload private dataset $u/$DATASET_SLUG"
  if kaggle datasets status "$u/$DATASET_SLUG" >/dev/null 2>&1; then
    kaggle datasets version -p "$data" -m "run $(date +%Y%m%d-%H%M%S)" --dir-mode zip
  else
    kaggle datasets create -p "$data" --dir-mode zip   # private unless --public
  fi
  for _ in $(seq 60); do
    [[ "$(kaggle datasets status "$u/$DATASET_SLUG" 2>/dev/null)" == *ready* ]] && break
    sleep 10
  done

  cp "$ROOT/kaggle/kernel.py" "$kernel/kernel.py"
  cat > "$kernel/kernel-metadata.json" <<EOF
{"id": "$u/$KERNEL_SLUG", "title": "$KERNEL_SLUG", "code_file": "kernel.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["$u/$DATASET_SLUG"], "competition_sources": [], "kernel_sources": []}
EOF
  echo "== start kernel $u/$KERNEL_SLUG"
  kaggle kernels push -p "$kernel"
  echo "check: scripts/kaggle.sh status    results: scripts/kaggle.sh pull"
}

status() { kaggle kernels status "$(user)/$KERNEL_SLUG"; }

pull() {
  local dir="${1:-$ROOT/runs/$(date +%Y%m%d-%H%M%S)}"
  mkdir -p "$dir"
  kaggle kernels output "$(user)/$KERNEL_SLUG" -p "$dir"
  if [[ -f "$dir/out/report.json" ]]; then cat "$dir/out/report.json"; else
    echo "no report.json; see $dir/out/logs/ and $dir/*.log"; fi
}

cmd="${1:-}"; shift || true
case "$cmd" in
  push) push "$@" ;;
  status) status ;;
  pull) pull "$@" ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
