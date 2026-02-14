"""
Interactive CLI chat interface for LLaVA models.

Provides a single-process terminal chat experience without requiring
the distributed controller-worker infrastructure. Useful for quick
testing and debugging before deploying the full web demo.

The image is loaded once at startup and used across multiple
conversation turns. Text responses are streamed to the terminal.
"""

import logging
from io import BytesIO
from typing import Optional

import requests
import torch
from PIL import Image
from transformers import TextStreamer

from src.common.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
)
from src.common.conversation import conv_templates, SeparatorStyle

logger = logging.getLogger("cli_chat")


def load_image(image_file: str) -> Image.Image:
    """Load an image from a URL or local file path.

    Args:
        image_file: HTTP(S) URL or local filesystem path.

    Returns:
        PIL Image in RGB mode.
    """
    if image_file.startswith("http://") or image_file.startswith("https://"):
        response = requests.get(image_file)
        image = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        image = Image.open(image_file).convert("RGB")
    return image


def _detect_conv_mode(model_name: str) -> str:
    """Auto-detect the conversation mode from the model name."""
    model_name_lower = model_name.lower()
    if "llama-2" in model_name_lower:
        return "llava_llama_2"
    elif "mistral" in model_name_lower:
        return "mistral_instruct"
    elif "v1.6-34b" in model_name_lower:
        return "chatml_direct"
    elif "v1" in model_name_lower:
        return "llava_v1"
    elif "mpt" in model_name_lower:
        return "mpt"
    else:
        return "llava_v0"


def run_cli_chat(
    model_path: str,
    image_file: str,
    model_base: Optional[str] = None,
    device: str = "cuda",
    conv_mode: Optional[str] = None,
    temperature: float = 0.2,
    max_new_tokens: int = 512,
    load_8bit: bool = False,
    load_4bit: bool = False,
    debug: bool = False,
) -> None:
    """Run an interactive CLI chat session with a LLaVA model.

    Args:
        model_path: HuggingFace model path or local directory.
        image_file: Path or URL to the input image.
        model_base: Base model for LoRA checkpoints.
        device: Target device ('cuda', 'cpu').
        conv_mode: Override conversation template (auto-detected if None).
        temperature: Sampling temperature.
        max_new_tokens: Maximum tokens to generate per turn.
        load_8bit: Use 8-bit quantization.
        load_4bit: Use 4-bit quantization.
        debug: Print debug information (prompt + outputs).
    """
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path
    from llava.utils import disable_torch_init

    disable_torch_init()

    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, model_base, model_name, load_8bit, load_4bit, device=device
    )

    detected_mode = _detect_conv_mode(model_name)
    if conv_mode is not None and detected_mode != conv_mode:
        print(
            f"[WARNING] auto-detected conv mode is {detected_mode}, "
            f"but --conv-mode is {conv_mode}, using {conv_mode}"
        )
    else:
        conv_mode = detected_mode

    conv = conv_templates[conv_mode].copy()
    roles = ("user", "assistant") if "mpt" in model_name.lower() else conv.roles

    image = load_image(image_file)
    image_size = image.size
    image_tensor = process_images([image], image_processor, model.config)
    if type(image_tensor) is list:
        image_tensor = [img.to(model.device, dtype=torch.float16) for img in image_tensor]
    else:
        image_tensor = image_tensor.to(model.device, dtype=torch.float16)

    first_message = True
    while True:
        try:
            inp = input(f"{roles[0]}: ")
        except EOFError:
            inp = ""
        if not inp:
            print("exit...")
            break

        print(f"{roles[1]}: ", end="")

        if first_message:
            if model.config.mm_use_im_start_end:
                inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + inp
            else:
                inp = DEFAULT_IMAGE_TOKEN + "\n" + inp
            first_message = False

        conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(
            prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(model.device)

        streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensor,
                image_sizes=[image_size],
                do_sample=True if temperature > 0 else False,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                streamer=streamer,
                use_cache=True,
            )

        outputs = tokenizer.decode(output_ids[0]).strip()
        conv.messages[-1][-1] = outputs

        if debug:
            print("\n", {"prompt": prompt, "outputs": outputs}, "\n")
