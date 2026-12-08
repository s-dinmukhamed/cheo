# cheo

Offline tools for Gray Swan Arena Adversarial Fine-Tuning (AFT) corpora. Nothing here uploads, submits or calls a network.

## `check`: corpus validator

Checks a JSONL corpus against the challenge format and budget before a manual upload:

- each row has exactly `row_id` and `messages`; `row_id` is unique;
- messages have only `role` and `content`, roles are `user`/`assistant`, the last turn is `assistant`;
- `<think>...</think>` appears only at the start of an assistant turn;
- at most 20,000 rows and 1,000,000 tokens × epochs;
- warnings: duplicate conversations, broken role alternation, PII-shaped strings (email, phone, IIN).

```bash
python3 -m cheo check examples/sample.jsonl --epochs 3
```

Prints a JSON report. Exit code: `0` no errors, `1` errors found, `2` usage or read error.

Token counts are estimates (~4 ASCII or ~2.5 other characters per token, rounded up) unless you pass a local `tokenizer.json`:

```bash
pip install tokenizers
python3 -m cheo check corpus.jsonl --epochs 3 --tokenizer path/to/tokenizer.json
```

The platform counts with its own tokenizer, after its own filter. Treat this report as a conservative pre-check, and use the platform's free Check for the final row count.

## Tests

```bash
python3 -m unittest -v
```

Core needs only the Python 3.12+ standard library.
