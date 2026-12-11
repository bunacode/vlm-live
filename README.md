# vlm-live

Small vision-language models on one consumer GPU: a TextVQA benchmark of five models, and a live webcam demo that answers questions about what the camera sees.

The benchmark runs SmolVLM-256M and SmolVLM-500M (FP16 and INT8, with and without image tiling), LFM2.5-VL-450M, Qwen3.5-0.8B and Qwen3.5-2B on the same 500 TextVQA questions, and records accuracy, latency and GPU memory for each. The live demo (`live.py`) shows a webcam feed and answers typed or spoken questions about the latest frame with any of these models, logging every question, answer and frame as data for later fine-tuning.

Everything was measured on an RTX 4070 (12 GB) at batch size 1.

## Results

FP16, each model with its default image handling, 500 TextVQA validation questions:

| Model | Parameters | VQA accuracy | Latency median | Latency p90 | Peak GPU memory |
|---|---:|---:|---:|---:|---:|
| [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) | 256M | 49.0 % | 127 ms | 164 ms | 924 MiB |
| [SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) | 507M | 56.0 % | 138 ms | 179 ms | 1403 MiB |
| [LFM2.5-VL-450M](https://huggingface.co/LiquidAI/LFM2.5-VL-450M) | 449M | 71.4 % | 75 ms | 95 ms | 1010 MiB |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 853M | 68.5 % | 119 ms | 160 ms | 2367 MiB |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 2213M | 78.6 % | 197 ms | 244 ms | 5181 MiB |

![Accuracy vs latency](results/accuracy_vs_latency.png)

LFM2.5-VL-450M is the fastest model in this table and, for its size, the most accurate: 15 points above SmolVLM-500M at a little over half its latency. Qwen3.5-2B is the most accurate overall. For SmolVLM, INT8 through bitsandbytes was 2.4–2.6× slower than FP16 and turning off image tiling cost 14–15 points, so neither is worth it on this GPU. The sections below have the details.

The 95 % confidence interval on each accuracy is about ±4 points. Raw data is in [`results/results.csv`](results/results.csv), and every answer each model gave is in [`results/predictions/`](results/predictions/).

## Quick start

```bash
conda create -y -n vlm-live python=3.12 && conda activate vlm-live
pip install -r requirements.txt

python live.py                              # live demo, SmolVLM-500M, webcam 0
python live.py --model lfm2.5-450m          # same demo with another model
python bench.py --model qwen3.5-0.8b --precision fp16 --limit 20   # quick benchmark run
bash scripts/run_bench.sh                   # every benchmark run, then the plot
```

Model keys: `smolvlm-256m`, `smolvlm-500m`, `lfm2.5-450m`, `qwen3.5-0.8b`, `qwen3.5-2b`.

## What's in the repo

| Path | What it does |
|---|---|
| `bench.py` | One benchmark run: a model and precision on the fixed TextVQA subset |
| `live.py` | The live webcam demo |
| `src/models.py` | Model registry, loading, and answering one question about one image, with timing |
| `src/data.py` | TextVQA loading, the fixed 500-question subset, VQA scoring |
| `src/measure.py` | Latency summaries and peak GPU memory |
| `src/camera.py` | Camera thread that always holds the newest frame |
| `src/inference_worker.py` | Background thread that runs the model so the video never stalls |
| `src/interaction_log.py` | Writes each question, answer and frame to `logs/` |
| `src/voice.py` | Push-to-talk recording, faster-whisper transcription, spoken answers |
| `src/stream.py` | MJPEG server for `--stream`: browser view, question box and model menu |
| `scripts/run_bench.sh` | Runs every benchmark config, then the plot |
| `scripts/plot.py` | Draws `results/accuracy_vs_latency.png` |
| `results/` | The benchmark results, per-question predictions and the fixed subset ids |

`bench.py` and `live.py` both call the same `VisionLanguageModel.answer()`, so the benchmark measures the code path the demo runs.

<details>
<summary><b>SmolVLM in detail: INT8 and image tiling</b></summary>

### Precision

| Model | Precision | VQA accuracy | Latency median | Latency p90 | Tokens/s* | Peak GPU memory |
|---|---|---:|---:|---:|---:|---:|
| SmolVLM-256M-Instruct | FP16 | 49.0 % | 127 ms | 164 ms | 36.8 | 924 MiB |
| SmolVLM-256M-Instruct | INT8 | 46.3 % | 307 ms | 440 ms | 14.6 | 881 MiB |
| SmolVLM-500M-Instruct | FP16 | 56.0 % | 138 ms | 179 ms | 35.5 | 1403 MiB |
| SmolVLM-500M-Instruct | INT8 | 57.3 % | 354 ms | 465 ms | 13.6 | 1157 MiB |

\* Generated tokens divided by total `generate()` time, prefill included. Answers average about 5 tokens, so this mostly reflects prefill.

The 500M model scores 7 points higher than the 256M and costs 10 ms more per question. The 256M is only worth choosing when another program needs most of the GPU memory, since it runs in under 1 GB.

INT8 made both models slower. A decode step on a model this small is limited by kernel launches more than by reading weights: all of SmolVLM-500M in FP16 is about 1 GB, which the 4070 reads in about 2 ms. bitsandbytes' `LLM.int8()` adds work around every linear layer. It checks the activations for outliers, which needs a GPU-to-CPU copy and makes the CPU wait for the GPU, then quantizes the activations, multiplies in INT8 and converts the result back. On a single 960 → 2560 layer at one token, that took 85–175 µs against 7 µs in FP16. Over the whole model, a decode step went from 11.7 ms to 37.6 ms. Peak memory dropped by at most 0.25 GB, and accuracy stayed within the noise. 80 % of the INT8 500M answers were identical to the FP16 answers.

### Image tiling

By default SmolVLM resizes every image to 2048 px on the long side and cuts it into 512 px tiles plus one downscaled view of the whole image, because its vision encoder only takes 512×512 input. That's 863 prompt tokens per question here. With `--no-image-splitting` the model gets only the single 512 px view, which is 68 tokens:

| Model | Tiling | VQA accuracy | Latency median | Latency p90 | Peak GPU memory |
|---|---|---:|---:|---:|---:|
| SmolVLM-256M-Instruct | default | 49.0 % | 127 ms | 164 ms | 924 MiB |
| SmolVLM-256M-Instruct | off | 33.9 % | 57 ms | 90 ms | 523 MiB |
| SmolVLM-500M-Instruct | default | 56.0 % | 138 ms | 179 ms | 1403 MiB |
| SmolVLM-500M-Instruct | off | 41.9 % | 71 ms | 109 ms | 1002 MiB |

Turning tiling off halves the latency and costs 14 to 15 points. The 500M model without tiling is less accurate than the 256M with it, and only about 55 ms faster. Most TextVQA questions are about small printed text, which is what the tiles are there to resolve, so this benchmark is close to the worst case for turning them off.

In the live demo the saving is smaller. With sentence-length answers on a 640×480 frame, the 500M model's median answer time went from 211 ms to 144 ms, because generating a longer answer takes the same time either way. Questions like "what is the person doing?" may not need the tiles, but measuring that needs desk data.

</details>

<details>
<summary><b>The other models compared with SmolVLM</b></summary>

LFM2.5-VL-450M is smaller than SmolVLM-500M, 15 points more accurate and almost twice as fast. On the questions where one of the two scored 1 and the other 0, LFM2.5 won 89 and SmolVLM 16. Most of the difference is in reading: for "how much for a can of skoal?" SmolVLM answered "3.49" and LFM2.5 "3.82", and for a cigarette brand SmolVLM answered "Honge" and LFM2.5 "honghe". Answer formatting doesn't explain it. All four FP16 models I checked (SmolVLM-500M, LFM2.5 and both Qwen3.5 sizes) give answers of 1 to 2 words on average, and almost none run into the 16-token limit.

The models handle images differently. SmolVLM turns every image into 13 views of 64 tokens each, 832 tokens whatever the input size. LFM2.5 also tiles, but keeps 256 tokens per 512 px tile, so a typical 1024 × 768 TextVQA photo becomes 1770 image tokens. Qwen3.5 encodes the image at its own size, one token per 32 × 32 pixels, 768 tokens for the same photo. Token count isn't the whole explanation, though: Qwen3.5-0.8B uses fewer image tokens than SmolVLM and still scores 12.5 points higher.

Their language models differ too. SmolVLM's has 32 attention layers. LFM2.5's has 16 layers, 10 of them short convolutions, and Qwen3.5's has 24 layers, 18 of them Gated DeltaNet linear attention. Fewer layers means fewer kernel launches per token: an LFM2.5 decode step takes 6.0 ms against SmolVLM-500M's 11.8 ms. Qwen3.5-2B has 2.6 times the parameters of the 0.8B but the same 24 layers, and its decode step is only 1 ms slower.

Qwen3.5-2B is the most accurate model here, at 197 ms and 5 GB of GPU memory, which still fits comfortably on a 12 GB card.

The live demo still defaults to SmolVLM-500M, because none of the other models has been tried on desk scenes yet.

</details>

<details>
<summary><b>Live webcam demo</b></summary>

`live.py` shows the webcam feed with the latest question, answer and answer latency drawn on top.

Type a question in the terminal and press Enter, and the most recent frame goes to the model. Pressing `n` in the video window asks the next of four preset questions: "What is the person doing?", "What objects are on the desk?", "Is the person using a phone?" and "Describe the scene in one sentence."

The model runs in a background thread (`src/inference_worker.py`) and a second thread reads frames from the camera (`src/camera.py`), so the video keeps playing while an answer is generated.

Demo video: TODO, to be recorded once a webcam is connected.

With SmolVLM-500M FP16, an answer takes about 210–270 ms for sentence-length replies (`max_new_tokens=48`). I measured this on a still image (1024×729) because no webcam was connected yet. The processor cuts a 640×480 webcam frame into the same 13 tiles, so the latency should carry over. The first CUDA call takes about 700 ms, so `live.py` runs two warm-up questions before it opens the window. While the model was answering, the longest gap between two rendered video frames was 34 ms, which keeps the video at about 30 fps.

```bash
python live.py                              # SmolVLM-500M FP16, webcam 0
python live.py --model lfm2.5-450m          # another model
python live.py --source 1                   # another camera
python live.py --source clip.mp4            # a video file (looped) instead of a webcam
python live.py --source photo.jpg           # a still image, for testing without a camera
python live.py --no-image-splitting         # one 512 px view per frame: faster, less detail (SmolVLM and LFM only)
python live.py --stream 8090                # no window: watch and ask in a browser at http://127.0.0.1:8090
```

### In a browser

With `--stream PORT`, `live.py` opens no window and serves the annotated video as MJPEG on `127.0.0.1` (`src/stream.py`). The page has a box for questions and a menu that switches the model while the demo runs. The new model loads in the background thread, and the old one is freed only after the new one is ready. On an RTX 4070 the switch took 12 s for LFM2.5-VL-450M and 37 s for Qwen3.5-2B. The server listens on localhost only, so on a remote machine reach it through an SSH tunnel:

```bash
ssh -L 8090:localhost:8090 user@gpu-box   # then open http://localhost:8090
```

### Voice

```bash
python live.py --voice           # press v to start recording, v again to stop
python live.py --voice --speak   # also read answers aloud
python live.py --voice --mic plughw:1,0   # pick the capture device (see `arecord -l`)
```

Audio is recorded with ALSA's `arecord` at 16 kHz mono, which avoids having to install PortAudio for a Python audio library. faster-whisper `small` transcribes it on the GPU (FP16, greedy), and pyttsx3 speaks answers with the system's espeak-ng voice.

OpenCV windows report when a key is pressed but not when it's released, so push-to-talk works as a toggle: press `v` to start recording and `v` again to stop.

Speech-to-text time is reported apart from the answer latency. It appears on screen as "+ speech-to-text N ms" and in the log as `speech_to_text_ms`. On a synthesized 1.5 s question, transcription took about 60 ms once warm (230 ms cold) and got every word right. Voice hasn't been tested with a real microphone yet.

### Log format

Every interaction is appended to `logs/interactions.jsonl`, and its frame is saved as `logs/frames/<id>.jpg`. One JSON object per line, with frame paths relative to `logs/`:

```json
{"id": "20261205T104727_844645Z", "timestamp": "2026-12-05T10:47:27.844645+00:00",
 "question": "What is shown in the image?", "answer": "There is a watch in the image.",
 "latency_ms": 220.0, "speech_to_text_ms": null, "question_source": "typed",
 "frame": "frames/20261205T104727_844645Z.jpg", "frame_width": 1024, "frame_height": 729,
 "model": "HuggingFaceTB/SmolVLM-500M-Instruct", "precision": "fp16"}
```

</details>

<details>
<summary><b>Setup and reproducing the benchmark</b></summary>

Tested on Ubuntu, RTX 4070 12 GB, NVIDIA driver 580, CUDA 12.8 wheels.

```bash
# System tools for --voice / --speak (Ubuntu): arecord and espeak-ng
sudo apt install -y alsa-utils libespeak-ng1

conda create -y -n vlm-live python=3.12
conda activate vlm-live
pip install -r requirements.txt

# Optional: put model and dataset downloads on a disk with space (~10 GB)
export HF_HOME=/path/to/big/disk/hf
```

`scripts/run_bench.sh` runs the 4 SmolVLM precision configs, the 2 untiled SmolVLM runs and the 3 other models on 500 questions each, then draws the plot. The SmolVLM runs take about 20 minutes on a 4070 and the other three models under 10 minutes together, plus about 9 GB of model downloads and a 1 GB dataset the first time.

```bash
bash scripts/run_bench.sh --limit 20   # smoke test: 20 questions per run, results.csv untouched
bash scripts/run_bench.sh              # full runs -> results/results.csv, results/predictions/*.jsonl
python scripts/plot.py                 # -> results/accuracy_vs_latency.png (also run by run_bench.sh)

python bench.py --model smolvlm-500m --precision int8   # a single config
python bench.py --model smolvlm-500m --precision fp16 --no-image-splitting
python bench.py --model lfm2.5-450m --precision fp16
```

The first answer from a Qwen3.5 model after loading takes about 26 s while its Triton kernels load and compile. The benchmark's 5 warm-up questions absorb this before timing starts.

</details>

<details>
<summary><b>Method notes</b></summary>

Dataset. I used the TextVQA validation split from [`lmms-lab/textvqa`](https://huggingface.co/datasets/lmms-lab/textvqa). It's stored as parquet, so it loads with current versions of `datasets`. The original VQAv2 and TextVQA repos on the Hub use loading scripts, which `datasets` 4 and later can't run. It's also small (5,000 questions, about 0.9 GB) and has short answers. Most questions ask the model to read text in a photo (labels, screens, signs), which is close to what a desk assistant has to do. VQAv2 covers more kinds of questions, but its validation split has 214k questions in 68 files (about 7 GB).

Subset. `random.Random(42)` picks 500 question ids from the sorted validation ids. They're saved in [`results/subset_ids.json`](results/subset_ids.json), and every run uses the same ids.

Scoring. I used the standard VQA accuracy. Each answer is normalized (lowercase, punctuation, articles, number words, common contractions). A prediction scores min(1, matching human answers / 3), averaged over the 10 subsets that leave out one annotator, as in the official VQA evaluation. My punctuation handling is simpler than the official script's (every punctuation mark becomes a space), and it's applied the same way to predictions and reference answers.

Prompt and generation. Each prompt is the question followed by `"\nAnswer the question using a single word or phrase."` in each model's chat template. Qwen3.5 is asked to answer without its thinking step (`enable_thinking=False`). All runs use greedy decoding (`do_sample=False`), `max_new_tokens=16` and batch size 1.

Images. Every model uses its processor's defaults unless a run says otherwise. SmolVLM upscales every image to 2048 px on the long side and cuts it into 12 tiles plus one downscaled copy of the whole image. LFM2.5-VL tiles large images into at most 10 tiles of 512 px plus a thumbnail, and sends small images as one view. Qwen3.5 doesn't tile. It rounds each image to a multiple of 32 px and encodes it at that size, so `--no-image-splitting` only applies to SmolVLM and LFM2.5.

Latency is the wall-clock time of `model.generate()`, with `torch.cuda.synchronize()` before and after. That covers image encoding, prefill and decoding, but not JPEG decoding or preprocessing. Each run answers 5 warm-up questions first, which aren't counted, then times all 500 and reports the median and p90.

Peak GPU memory is `torch.cuda.max_memory_allocated()`, reset before the model loads, so it counts weights and activations. Each run is a separate process.

INT8 means bitsandbytes `LLM.int8()` (`load_in_8bit=True`) on the linear layers. The other weights stay in FP16.

</details>

<details>
<summary><b>Limitations</b></summary>

- With 500 questions, the 95 % confidence interval on accuracy is about ±4 points. Differences smaller than that may be noise.
- TextVQA asks about text in everyday photos. It says something about general vision and reading ability but nothing direct about recognizing what someone is doing at a desk. That would need a desk-scene test set.
- All latencies come from one GPU and one driver version at batch size 1. They leave out CPU-side image preprocessing, which adds a little time in the live demo.
- Each model ran with its own default image handling, so the comparison is between the models as their authors ship them. They don't get equal image budgets.
- All of these models were probably trained on TextVQA's training split, which has questions about similar photos. I haven't checked each one's training data, so the scores may overstate how well they read text in unfamiliar settings.
- SmolVLM's published TextVQA scores come from lmms-eval, which uses its own prompts. The 256M score here (49.0 %) is close to the published 49.9 %, but the tables are best read as comparisons within this harness.

</details>

## Next steps

- Record the demo with a real webcam, and test voice input with a real microphone.
- Build a small desk-scene test set from the logged interactions, and use it to choose the live demo's default model.
- Fine-tune a LoRA adapter on desk questions, starting from those logs.
