"""Loading SmolVLM checkpoints and answering one question about one image."""

import time
from dataclasses import dataclass

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

MODEL_IDS = {
    "256m": "HuggingFaceTB/SmolVLM-256M-Instruct",
    "500m": "HuggingFaceTB/SmolVLM-500M-Instruct",
}
PRECISIONS = ("fp16", "int8")


@dataclass
class Answer:
    text: str
    new_tokens: int
    latency_ms: float


class VisionLanguageModel:
    def __init__(self, size: str, precision: str, image_splitting: bool = True, device: str = "cuda"):
        """image_splitting=True is SmolVLM's default: the image is resized to 2048 px on the long
        side and cut into 512 px tiles plus a global view. False sends a single 512 px view."""
        if size not in MODEL_IDS:
            raise ValueError(f"size must be one of {list(MODEL_IDS)}, got {size!r}")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
        self.model_id = MODEL_IDS[size]
        self.precision = precision
        self.image_splitting = image_splitting
        self.device = device
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, **_load_kwargs(precision, device)
        ).eval()

    @torch.inference_mode()
    def answer(self, image: Image.Image, question: str, max_new_tokens: int) -> Answer:
        inputs = self._prepare_inputs(image, question)
        prompt_length = inputs["input_ids"].shape[1]

        torch.cuda.synchronize()
        start = time.perf_counter()
        output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - start) * 1000

        new_ids = output_ids[0, prompt_length:]
        text = self.processor.decode(new_ids, skip_special_tokens=True).strip()
        return Answer(text=text, new_tokens=len(new_ids), latency_ms=latency_ms)

    def _prepare_inputs(self, image: Image.Image, question: str) -> dict:
        messages = [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt",
                                do_image_splitting=self.image_splitting)
        return inputs.to(self.device, dtype=torch.float16)


def _load_kwargs(precision: str, device: str) -> dict:
    kwargs = {"dtype": torch.float16, "device_map": device}
    if precision == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    return kwargs
