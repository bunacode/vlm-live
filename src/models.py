"""Loading small vision-language models and answering one question about one image."""

import time
from dataclasses import dataclass

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    # True if the processor can cut the image into tiles (SmolVLM, LFM2-VL). Qwen instead
    # resizes each image to a pixel budget, so there is nothing to switch off.
    has_image_splitting: bool
    # Extra arguments for the chat template. Qwen3.5 thinks before answering unless told not to.
    chat_template_kwargs: tuple[tuple[str, object], ...] = ()


MODELS = {
    "smolvlm-256m": ModelSpec("HuggingFaceTB/SmolVLM-256M-Instruct", has_image_splitting=True),
    "smolvlm-500m": ModelSpec("HuggingFaceTB/SmolVLM-500M-Instruct", has_image_splitting=True),
    "lfm2.5-450m": ModelSpec("LiquidAI/LFM2.5-VL-450M", has_image_splitting=True),
    "qwen3.5-0.8b": ModelSpec("Qwen/Qwen3.5-0.8B", has_image_splitting=False,
                              chat_template_kwargs=(("enable_thinking", False),)),
    "qwen3.5-2b": ModelSpec("Qwen/Qwen3.5-2B", has_image_splitting=False,
                            chat_template_kwargs=(("enable_thinking", False),)),
}
MODEL_IDS = {name: spec.model_id for name, spec in MODELS.items()}
PRECISIONS = ("fp16", "int8")


@dataclass
class Answer:
    text: str
    new_tokens: int
    latency_ms: float


class VisionLanguageModel:
    def __init__(self, name: str, precision: str, image_splitting: bool = True, device: str = "cuda"):
        """image_splitting=True keeps each model's default image handling. For SmolVLM that means
        resizing to 2048 px on the long side and cutting 512 px tiles plus a global view; False
        sends a single 512 px view. Only models whose processor tiles can switch it off."""
        if name not in MODELS:
            raise ValueError(f"model must be one of {list(MODELS)}, got {name!r}")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
        self.spec = MODELS[name]
        self.name = name
        if not image_splitting and not self.spec.has_image_splitting:
            raise ValueError(f"{name} doesn't tile images, so image splitting can't be switched off")
        self.model_id = self.spec.model_id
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
        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, **dict(self.spec.chat_template_kwargs)
        )
        image_kwargs = {"do_image_splitting": self.image_splitting} if self.spec.has_image_splitting else {}
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt", **image_kwargs)
        return inputs.to(self.device, dtype=torch.float16)


def _load_kwargs(precision: str, device: str) -> dict:
    kwargs = {"dtype": torch.float16, "device_map": device}
    if precision == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    return kwargs
