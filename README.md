# Traffic Incident Understanding and Reasoning

This repository provides training code for traffic incident understanding using roadside and dashcam videos with event descriptions, question–answer pairs, and four-stage structured event analyses. It supports joint LoRA fine-tuning of Qwen3-VL-4B-Instruct with these complementary annotations for video-grounded description, question answering, and event analysis.

The dataset is available through [Science Data Bank](https://doi.org/10.57760/sciencedb.32197). Training starts from the [official Qwen3-VL-4B-Instruct base model](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).

## Setup

Use Linux with Python 3.11 and a CUDA-capable GPU. Install with `python -m pip install -r requirements.txt`.

Download the videos and annotations from the dataset DOI. Join the annotations by video ID and export one JSON object per line to `records.jsonl`. Use this schema:

```json
{"video_id":"roadside-example","video":"roadside/example.mp4","source":"roadside","category":"example-category","group_id":"original-recording-or-incident-id","description":"Reference description","cot":"Complete four-stage analysis","qa":[{"question":"Reference question","answer":"Reference answer"}]}
```

Use `roadside` or `dashcam` for the source. Paths are relative to the video root. Supply a globally consistent group ID for clips linked by the same recording or incident, including transitive links. For dashcam videos, the category is optional. Preserve the complete structured analysis as text.

## Generate splits and train

```bash
python scripts/prepare_data.py --records records.jsonl
bash scripts/train.sh --records records.jsonl --data-root /path/to/videos
```

The splitter creates a new deterministic 75/10/15 split, targeting video proportions by source and category proportions for roadside videos. Groups stay together, so proportions may vary. See [the split directory](splits/README.md).

Training uses three epochs, a learning rate of 0.0001, an effective batch size of 16, and language-model attention LoRA with the visual encoder and alignment modules frozen. Roadside videos are sampled at 1 fps with a cap of 60 frames, and dashcam videos at 4 fps with a cap of 40 frames. If the cap is reached, frames are spaced across the sampled clip. Each training video supplies one description, one four-stage analysis, and up to two QA pairs per epoch. QA pairs rotate across epochs. Validation measures loss on the held-out validation split. The final adapter is saved to `outputs/lora`.

The split seed, cap handling, LoRA rank, alpha, dropout, language attention targets, and trainer defaults are choices for this public implementation. This recipe uses a newly generated split.

## Validation Tool

The [validation tool](validation_tool/) is a browser-based interface for manual quality control of traffic incident video descriptions. It allows reviewers to compare annotations against the corresponding videos, correct inaccurate descriptions, label lighting/weather and location conditions, and export the reviewed annotations to Excel.

For detailed annotation review requirements and export instructions, see [Annotation Validation Instructions](validation_tool/Validation_Instructions.md).

### Usage

1. Download the [tool directory](validation_tool/) (or clone/download this repository). Keep [`index.html`](validation_tool/index.html) and [`script.js`](validation_tool/script.js) in the same folder, and open `index.html` in a web browser. The original interface is in Chinese and loads SheetJS from a CDN, so internet access is needed to load that dependency.
2. Select the annotation Excel file (`.xlsx`) and the corresponding video folder. The tool reads the first worksheet, skips the header row, and uses the video name and description in the first two columns. Lighting and location values in the third and fourth columns are optional.
3. Play each video and correct any inconsistent descriptions, particularly vehicle color, behavior, type, and position. Keep traffic incident terminology consistent across the annotations: traffic accidents, two-wheeled vehicle intrusions, lane-occupying construction, spilled objects, congestion, and abnormal parking. Do not replace the established two-wheeled vehicle intrusion term with motorcycle intrusion.
4. Select the video environment and location, then use the previous/next buttons or the video list to navigate between videos.
5. Select **导出校核结果 (Excel)** to export the reviewed annotations. The output contains the video name, original annotation, revised annotation, lighting, location, and modification flag. A value of `1` in the modification flag indicates a recorded modification; reviewers should verify the exported results before submission.

The tool is provided in its original form for manual annotation review and is separate from the model training pipeline. The review instructions call for sampling and rechecking submitted results to determine whether a group's validation meets the required standard.
