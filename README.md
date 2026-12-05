# vlm-live: small vision-language models on a desktop GPU, benchmarked and live

I wanted to know how accurate and how fast the smallest SmolVLM models (256M and 500M parameters) are on a consumer GPU, whether 8-bit quantization helps, how they compare with other small vision-language models, and whether the better one can answer questions about a live webcam feed.

On an RTX 4070, SmolVLM-500M in FP16 scored 56.0 % on a 500-question TextVQA sample with a median latency of 138 ms (179 ms p90, 1.4 GB peak GPU memory). The 256M model scored 49.0 % and was only 10 ms faster. INT8 through bitsandbytes made both models 2.4–2.6× slower (307–354 ms median), saved at most 0.25 GB, and didn't change accuracy beyond the noise of a 500-question sample. Newer small models do much better on the same questions: LFM2.5-VL-450M scored 71.4 % at 75 ms, and Qwen3.5-2B 78.6 % at 197 ms.

The live demo shows the webcam feed in a window. You type a question in the terminal, or press `n` for a preset one such as "What is the person doing?", and the model answers about the most recent frame. It runs in a background thread, so the video keeps playing. The answer and its latency appear on screen, and each question, answer and frame is logged for later fine-tuning.

## 1. Benchmark (phase 1)

Four configs, the same fixed 500 TextVQA validation questions, greedy decoding, `max_new_tokens=16`, batch size 1, RTX 4070 12 GB.

| Model | Precision | VQA accuracy | Latency median | Latency p90 | Tokens/s* | Peak GPU memory |
|---|---|---:|---:|---:|---:|---:|
| SmolVLM-256M-Instruct | FP16 | 49.0 % | 127 ms | 164 ms | 36.8 | 924 MiB |
| SmolVLM-256M-Instruct | INT8 | 46.3 % | 307 ms | 440 ms | 14.6 | 881 MiB |
| SmolVLM-500M-Instruct | FP16 | 56.0 % | 138 ms | 179 ms | 35.5 | 1403 MiB |
| SmolVLM-500M-Instruct | INT8 | 57.3 % | 354 ms | 465 ms | 13.6 | 1157 MiB |

\* Generated tokens divided by total `generate()` time, prefill included. Answers average about 5 tokens; see the method notes.

Raw data: [`results/results.csv`](results/results.csv). Per-question predictions: [`results/predictions/`](results/predictions/).

![Accuracy vs latency](results/accuracy_vs_latency.png)

The chart also includes the two SmolVLM runs with image tiling switched off (hollow squares) and three other small VLMs (green and purple), both described below.

### Recommendation

I use SmolVLM-500M in FP16 for the live demo, and it is the default in `live.py`.

It scores 7 points higher than 256M FP16 and costs 10 ms more per question. Both latencies are well under the second or two people expect to wait after asking something, so the extra accuracy is worth more than the 10 ms.

INT8 is slower on this GPU because bitsandbytes' LLM.int8() splits out outlier columns and dequantizes weights on every matrix multiply, and with models this small that overhead outweighs any gain. The memory it saves (at most 0.25 GB) doesn't matter on a 12 GB card. INT8 500M scored 1.3 points above FP16, which is within the ±4-point noise of 500 samples; 80 % of its answers are identical to the FP16 answers.

256M FP16 is the better choice only when another program needs most of the VRAM, since it runs in under 1 GB.

### Extra runs: image tiling off

By default SmolVLM resizes every image to 2048 px on the long side and cuts it into 512 px tiles plus one downscaled view of the whole image, because its vision encoder only takes 512×512 input. That's 863 prompt tokens per question here. With `--no-image-splitting` the model gets only the single 512 px view, which is 68 tokens. I ran this for both models in FP16 on the same 500 questions:

| Model | Tiling | VQA accuracy | Latency median | Latency p90 | Peak GPU memory |
|---|---|---:|---:|---:|---:|
| SmolVLM-256M-Instruct | default | 49.0 % | 127 ms | 164 ms | 924 MiB |
| SmolVLM-256M-Instruct | off | 33.9 % | 57 ms | 90 ms | 523 MiB |
| SmolVLM-500M-Instruct | default | 56.0 % | 138 ms | 179 ms | 1403 MiB |
| SmolVLM-500M-Instruct | off | 41.9 % | 71 ms | 109 ms | 1002 MiB |

Turning tiling off halves the latency and costs 14 to 15 points of accuracy. On TextVQA that's a bad trade: the 500M model without tiling is less accurate than the 256M model with it, and only about 55 ms faster. Most TextVQA questions are about small printed text, which is what the tiles are there to resolve, so this benchmark is close to the worst case for turning them off.

For the live demo the saving is smaller. With sentence-length answers on a 640×480 frame, the 500M model's median answer time went from 211 ms to 144 ms, because generating the longer answer takes the same time either way. I kept tiling on as the default. `live.py --no-image-splitting` switches it off, which may be good enough for questions like "what is the person doing?" that don't depend on fine detail. Measuring that needs desk data.

### Other small VLMs

To see where SmolVLM stands, I ran three newer small models through the same harness: the same 500 questions, prompt, scoring and settings, FP16, each with its own default image handling.

| Model | Parameters | VQA accuracy | Latency median | Latency p90 | Peak GPU memory |
|---|---:|---:|---:|---:|---:|
| SmolVLM-500M-Instruct | 507M | 56.0 % | 138 ms | 179 ms | 1403 MiB |
| [LFM2.5-VL-450M](https://huggingface.co/LiquidAI/LFM2.5-VL-450M) (Liquid AI) | 449M | 71.4 % | 75 ms | 95 ms | 1010 MiB |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 853M | 68.5 % | 119 ms | 160 ms | 2367 MiB |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 2213M | 78.6 % | 197 ms | 244 ms | 5181 MiB |

LFM2.5-VL-450M is smaller than SmolVLM-500M, 15 points more accurate and almost twice as fast. On the questions where one of the two scored 1 and the other 0, LFM2.5 won 89 and SmolVLM 16. The difference is in reading: for "how much for a can of skoal?" SmolVLM answered "3.49" and LFM2.5 "3.82", and for the cigarette brand SmolVLM answered "Honge" and LFM2.5 "honghe". It isn't a formatting effect. All four models give answers of 1 to 2 words on average, and almost none run into the 16-token limit.

Qwen3.5-2B is the most accurate model here and the slowest at FP16, and it needs 5 GB of GPU memory, which is still comfortable on a 12 GB card.

The live demo still defaults to SmolVLM-500M, because none of these models has been tried on desk scenes yet. `live.py --model lfm2.5-450m` runs the Liquid model instead.

## 2. Live webcam Q&A (phase 2)

`live.py` shows the webcam feed with the latest question, answer and answer latency drawn on top.

Type a question in the terminal and press Enter, and the most recent frame goes to the model. Pressing `n` in the video window asks the next of four preset questions: "What is the person doing?", "What objects are on the desk?", "Is the person using a phone?" and "Describe the scene in one sentence."

The model runs in a background thread (`src/inference_worker.py`) and a second thread reads frames from the camera (`src/camera.py`), so the video keeps playing while an answer is generated.

Every interaction is appended to `logs/interactions.jsonl`, and its frame is saved as `logs/frames/<id>.jpg`. These logs are the starting dataset for fine-tuning.

Demo video: TODO, to be recorded once the webcam is connected.

With SmolVLM-500M FP16 on the RTX 4070, an answer takes about 210–270 ms for sentence-length replies (`max_new_tokens=48`). I measured this on a still image (1024×729) because no webcam was connected yet. The processor cuts a 640×480 webcam frame into the same 13 tiles, so the latency should carry over. The first CUDA call takes about 700 ms, so `live.py` runs two warm-up questions before it opens the window. While the model was answering, the longest gap between two rendered video frames was 34 ms, which keeps the video at about 30 fps.

### Voice (stretch goal)

```bash
python live.py --voice           # press v to start recording, v again to stop
python live.py --voice --speak   # also read answers aloud
python live.py --voice --mic plughw:1,0   # pick the capture device (see `arecord -l`)
```

Audio is recorded with ALSA's `arecord` at 16 kHz mono, which avoids having to install PortAudio for a Python audio library. faster-whisper `small` transcribes it on the GPU (FP16, greedy), and pyttsx3 speaks answers with the system's espeak-ng voice.

OpenCV windows report when a key is pressed but not when it is released, so push-to-talk works as a toggle: press `v` to start recording and `v` again to stop.

Speech-to-text time is reported apart from the answer latency. It appears on screen as "+ speech-to-text N ms" and in the log as `speech_to_text_ms`. On a synthesized 1.5 s question, transcription took about 60 ms once warm (230 ms cold) and got every word right.

I haven't tested voice with a real microphone yet. The onboard input recorded only silence during development because no mic was connected.

### Log format

One JSON object per line in `logs/interactions.jsonl`. Frame paths are relative to `logs/`:

```json
{"id": "20261205T104727_844645Z", "timestamp": "2026-12-05T10:47:27.844645+00:00",
 "question": "What is shown in the image?", "answer": "There is a watch in the image.",
 "latency_ms": 220.0, "speech_to_text_ms": null, "question_source": "typed",
 "frame": "frames/20261205T104727_844645Z.jpg", "frame_width": 1024, "frame_height": 729,
 "model": "HuggingFaceTB/SmolVLM-500M-Instruct", "precision": "fp16"}
```

## 3. Setup and reproduction

Tested on Ubuntu, RTX 4070 12 GB, NVIDIA driver 580, CUDA 12.8 wheels.

```bash
# System tools for --voice / --speak (Ubuntu): arecord and espeak-ng
sudo apt install -y alsa-utils libespeak-ng1

conda create -y -n vlm-live python=3.12
conda activate vlm-live
pip install -r requirements.txt

# Optional: put model/dataset downloads on a disk with space (~10 GB)
export HF_HOME=/path/to/big/disk/hf
```

Phase 1, the benchmark. It runs the 4 SmolVLM configs, the 2 untiled SmolVLM runs and the 3 other models on 500 questions each, then draws the plot. The SmolVLM runs take about 20 minutes on a 4070 and the other three models under 10 minutes together, plus about 9 GB of model downloads and a 1 GB dataset the first time:

```bash
bash scripts/run_bench.sh --limit 20   # smoke test: 20 samples per run, results.csv untouched
bash scripts/run_bench.sh              # full runs -> results/results.csv, results/predictions/*.jsonl
python scripts/plot.py                 # -> results/accuracy_vs_latency.png (also run by run_bench.sh)

python bench.py --model smolvlm-500m --precision int8   # a single config
python bench.py --model smolvlm-500m --precision fp16 --no-image-splitting
python bench.py --model lfm2.5-450m --precision fp16
```

Phase 2, the live demo:

```bash
python live.py                              # recommended config, webcam 0
python live.py --model smolvlm-500m --precision fp16
python live.py --model lfm2.5-450m          # one of the other models
python live.py --source 1                   # another camera
python live.py --source clip.mp4            # a video file (looped) instead of a webcam
python live.py --source photo.jpg           # a still image, for testing without a camera
python live.py --no-image-splitting         # one 512 px view per frame: faster, less detail
```

## 4. Method notes

Dataset. I used the TextVQA validation split from [`lmms-lab/textvqa`](https://huggingface.co/datasets/lmms-lab/textvqa). It is stored as parquet, so it loads with current versions of `datasets`; the original VQAv2 and TextVQA repos on the Hub use loading scripts, which `datasets` 4 and later can't run. It is also small (5,000 questions, about 0.9 GB) and has short answers. Most questions ask the model to read text in a photo (labels, screens, signs), which is close to what a desk assistant has to do. VQAv2 covers more kinds of questions, but its validation split has 214k questions in 68 files (about 7 GB).

Subset. `random.Random(42)` picks 500 question ids from the sorted validation ids. They are saved in [`results/subset_ids.json`](results/subset_ids.json), and every run uses the same ids.

Scoring. I used the standard VQA accuracy. Each answer is normalized (lowercase, punctuation, articles, number words, common contractions). A prediction scores min(1, matching human answers / 3), averaged over the 10 subsets that leave out one annotator, as in the official VQA evaluation. My punctuation handling is simpler than the official script's (every punctuation mark becomes a space), and it's applied the same way to predictions and reference answers.

Prompt and generation. Each prompt is the question followed by `"\nAnswer the question using a single word or phrase."` in each model's chat template. Qwen3.5 is asked to answer without its thinking step (`enable_thinking=False`). All runs use greedy decoding (`do_sample=False`), `max_new_tokens=16` and batch size 1.

Images. The main four runs use the processor defaults. SmolVLM upscales every image to 2048 px on the long side and cuts it into 12 tiles plus one downscaled copy of the whole image, which adds up to 863 prompt tokens per question. Most of the prefill time goes to these tokens; the extra runs above measure what happens without the tiles. The other models also use their defaults. LFM2.5-VL tiles large images too, into at most 10 tiles of 512 px. Qwen3.5 doesn't tile; it resizes each image to a pixel budget and cuts it into 16 px patches, so `--no-image-splitting` only applies to SmolVLM and LFM2.5.

Latency is the wall-clock time of `model.generate()`, with `torch.cuda.synchronize()` before and after. That covers image encoding, prefill and decoding, but not JPEG decoding or preprocessing. Each run answers 5 warm-up questions first, which aren't counted, and then times all 500 and reports the median and p90.

Tokens/s is the number of generated tokens, including the end-of-utterance token, divided by total `generate()` time. Answers average about 5 tokens, so prefill dominates this number, and it says little about decoding speed.

Peak GPU memory is `torch.cuda.max_memory_allocated()`, reset before the model loads, so it counts weights and activations. Each run is a separate process.

INT8 means bitsandbytes `LLM.int8()` (`load_in_8bit=True`) on the linear layers. The other weights stay in FP16.

## 5. Limitations

- With 500 questions, the 95 % confidence interval on accuracy is about ±4 points. Differences smaller than that may be noise.
- TextVQA asks about text in everyday photos. It says something about general vision and reading ability but nothing direct about recognizing what someone is doing at a desk. A desk-scene test set would be needed for that.
- All latencies come from one GPU and one driver version at batch size 1. They leave out CPU-side image preprocessing, which adds a little time in the live demo.
- Each model ran with its own default image handling, so the comparison is between models as shipped, not between equal image budgets.
- All of these models were probably trained on TextVQA's training split, which has questions about similar photos. I haven't checked each one's training data, so the scores may overstate how well they read text in unfamiliar settings.
- SmolVLM's published TextVQA scores come from lmms-eval, which uses its own prompts. The 256M score here (49.0 %) is close to the published 49.9 %, but the table is best read as a comparison between configs.

## 6. Next steps

I plan to train a LoRA adapter on SmolVLM-500M for my own desk questions, starting from the phase 2 logs.
