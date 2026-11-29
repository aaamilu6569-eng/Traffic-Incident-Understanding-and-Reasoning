# Dataset splits

Run `python scripts/prepare_data.py --records records.jsonl` from the repository root. It writes sorted lists of video IDs to `splits/generated/train.json`, `val.json`, and `test.json`. The input schema is documented in the repository README. Use the same full input manifest, group IDs and seed to regenerate the same lists.
