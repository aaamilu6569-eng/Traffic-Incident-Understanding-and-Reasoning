"""Train Qwen3-VL LoRA on video descriptions, QA and structured analysis."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from decord import VideoReader
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Trainer, TrainingArguments, set_seed

from scripts.prepare_data import read_records

# Adapt these instructions if your annotation language or output format changes.
# QA uses the question text directly from the input manifest.
DESCRIPTION = "Describe the traffic incident, including the principal road users or objects, their actions, and the sequence of events."
ANALYSIS = "Analyze the traffic incident in four stages: Scene Description, Abnormal Feature Analysis, Rule Comparison, and Final Judgment."


class VideoTasks(Dataset):
    def __init__(self, rows, qa_limit):
        self.rows = rows
        self.epoch = 0
        self.samples = [
            (index, task)
            for index, row in enumerate(rows)
            for task in range(2 + min(qa_limit, len(row["qa"])))
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row_index, task = self.samples[index]
        row = self.rows[row_index]
        if task == 0:
            return row, DESCRIPTION, row["description"]
        if task == 1:
            return row, ANALYSIS, row["cot"]
        # Start at the next block of QA pairs each epoch and wrap at the end.
        offset = self.epoch * min(2, len(row["qa"])) + task - 2
        qa = row["qa"][offset % len(row["qa"])]
        return row, qa["question"], qa["answer"]


def make_collator(processor, root, sampling):
    def tokenize(row, question, answer):
        reader = VideoReader(str(root / row["video"]))
        fps = reader.get_avg_fps()
        settings = sampling[row["source"]]
        # For new camera sources, add an FPS and frame cap in the YAML.
        # If the cap applies, keep coverage across the clip by spacing retained frames.
        times = np.arange(0, len(reader) / fps, 1 / settings["fps"])
        indices = np.unique(np.minimum((times * fps).astype(int), len(reader) - 1))
        cap = settings["max_frames"]
        if len(indices) > cap:
            indices = indices[np.linspace(0, len(indices) - 1, cap, dtype=int)]
        frames = reader.get_batch(indices.tolist()).asnumpy()
        messages = [{"role": "user", "content": [
            {"type": "video"}, {"type": "text", "text": question}
        ]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        completed = processor.apply_chat_template(
            messages + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}],
            tokenize=False,
        )
        if not completed.startswith(prompt):
            raise ValueError("The selected template does not preserve the assistant prefix.")
        encoding = processor(
            text=[prompt], videos=[frames], return_tensors="pt",
            do_sample_frames=False,
            video_metadata=[{"fps": fps, "total_num_frames": len(reader), "frames_indices": indices}],
        )
        # Supervise only the assistant response. Video and prompt tokens
        # remain available to the model but are excluded from the training loss.
        suffix = processor.tokenizer(completed[len(prompt):], add_special_tokens=False, return_tensors="pt")
        prefix_ids = encoding["input_ids"][0]
        input_ids = torch.cat((prefix_ids, suffix["input_ids"][0]))
        return (
            input_ids,
            torch.cat((torch.full_like(prefix_ids, -100), suffix["input_ids"][0])),
            encoding["pixel_values_videos"],
            encoding["video_grid_thw"],
        )

    def collate(samples):
        ids, labels, pixels, grids = zip(*(tokenize(*sample) for sample in samples))
        attention = [torch.ones_like(sample) for sample in ids]
        return {
            "input_ids": pad_sequence(ids, batch_first=True, padding_value=processor.tokenizer.pad_token_id),
            "attention_mask": pad_sequence(attention, batch_first=True),
            "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
            "pixel_values_videos": torch.cat(pixels),
            "video_grid_thw": torch.cat(grids),
        }

    return collate


class EpochTrainer(Trainer):
    def get_train_dataloader(self):
        loader = super().get_train_dataloader()
        set_epoch = loader.set_epoch

        def update_epoch(epoch):
            self.train_dataset.epoch = epoch
            set_epoch(epoch)

        loader.set_epoch = update_epoch
        return loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, help="JSONL manifest with one record per video.")
    parser.add_argument("--data-root", type=Path, required=True, help="Directory that relative video paths are resolved against.")
    parser.add_argument("--splits", type=Path, default=Path("splits/generated"), help="Directory containing train.json and val.json.")
    parser.add_argument("--config", type=Path, default=Path("configs/qwen3vl_4b_lora.yaml"),
                        help="YAML with model, sampling, LoRA and training settings.")
    parser.add_argument("--output", default="outputs/lora", help="Local directory for the trained LoRA adapter.")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    set_seed(config["seed"])
    records = {row["video_id"]: row for row in read_records(args.records)}

    def dataset(split):
        ids = json.loads((args.splits / f"{split}.json").read_text())
        return VideoTasks([records[key] for key in ids], config["qa_per_video"])

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    batch = config["effective_batch_size"]
    if batch % world_size:
        raise ValueError("Device count must divide the effective batch size.")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    processor = AutoProcessor.from_pretrained(config["model"])
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        config["model"], dtype=torch.bfloat16 if use_bf16 else torch.float32,
    )
    if not config["freeze_vision_and_alignment"]:
        raise ValueError("This recipe requires the visual and alignment modules to remain frozen.")
    # If switching model families, inspect named_modules() and adapt this filter.
    # Keep targets in the language model to leave the visual encoder and merger frozen.
    suffixes = {"q_proj", "k_proj", "v_proj", "o_proj"}
    targets = [
        name for name, module in model.named_modules()
        if ".language_model." in name and name.rsplit(".", 1)[-1] in suffixes
        and isinstance(module, torch.nn.Linear)
    ]
    if not targets:
        raise RuntimeError("No language attention projections found.")
    model = get_peft_model(
        model, LoraConfig(task_type=TaskType.CAUSAL_LM, target_modules=targets, **config["lora"])
    )
    model.config.use_cache = False
    # Micro-batch size is one video task per device. If you raise it, also
    # adjust accumulation and the divisibility check to preserve the effective batch.
    training = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=config["epochs"],
        learning_rate=config["learning_rate"],
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=batch // world_size,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=use_bf16,
        eval_strategy="epoch",
        prediction_loss_only=True,
        save_strategy="no",
        logging_steps=10,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to=[],
        seed=config["seed"],
    )
    trainer = EpochTrainer(
        model=model, args=training, train_dataset=dataset("train"),
        eval_dataset=dataset("val"), data_collator=make_collator(processor, args.data_root, config["sampling"]),
    )
    trainer.train()
    trainer.save_model()


if __name__ == "__main__":
    main()
