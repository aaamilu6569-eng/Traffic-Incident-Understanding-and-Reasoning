"""Validate one record per video and generate deterministic group-disjoint splits."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import yaml

SPLITS = ("train", "val", "test")


def read_records(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def make_splits(records, ratios, seed):
    groups = defaultdict(list)
    identifiers = set()
    for row in records:
        video_id = row["video_id"]
        if not video_id or video_id in identifiers:
            raise ValueError(f"Empty or duplicate video ID: {video_id!r}")
        identifiers.add(video_id)
        if row["source"] not in ("roadside", "dashcam") or not row["group_id"]:
            raise ValueError(f"Invalid source or missing group ID: {video_id}")
        if row["source"] == "roadside" and not row["category"]:
            raise ValueError(f"Missing roadside category: {video_id}")
        groups[row["group_id"]].append(row)
    if len(groups) < len(SPLITS):
        raise ValueError("At least three independent groups are required.")

    def strata(rows):
        counts = Counter()
        for row in rows:
            source = row["source"]
            counts[(source, None)] += 1
            if source == "roadside":
                counts[(source, row["category"])] += 1
        return counts

    totals = strata(records)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda group: len(groups[group]), reverse=True)
    used = {split: Counter() for split in SPLITS}
    result = {split: [] for split in SPLITS}
    for index, group in enumerate(order):
        counts = strata(groups[group])
        candidates = list(zip(SPLITS, ratios))
        empty = {split for split in SPLITS if not result[split]}
        if len(order) - index == len(empty):
            candidates = [(split, ratio) for split, ratio in candidates if split in empty]

        def cost(candidate):
            split, ratio = candidate
            return sum(
                ((used[split][key] + count - ratio * totals[key]) ** 2
                 - (used[split][key] - ratio * totals[key]) ** 2)
                / (ratio * totals[key])
                for key, count in counts.items()
            )

        split, _ = min(candidates, key=cost)
        used[split].update(counts)
        result[split].extend(row["video_id"] for row in groups[group])
    return {split: sorted(ids) for split, ids in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("splits/generated"))
    parser.add_argument("--config", type=Path, default=Path("configs/qwen3vl_4b_lora.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    splits = make_splits(read_records(args.records), config["split_ratios"], config["seed"])
    args.output.mkdir(parents=True, exist_ok=True)
    for split, ids in splits.items():
        (args.output / f"{split}.json").write_text(
            json.dumps(ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{split}: {len(ids)} videos")


if __name__ == "__main__":
    main()
