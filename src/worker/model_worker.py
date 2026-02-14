"""
Model worker that loads a LLaVA model and serves streaming inference.

Each worker process:
1. Loads a LLaVA checkpoint using the HuggingFace model builder
2. Registers with the central controller
3. Sends periodic heartbeats
4. Handles streaming generation requests via a FastAPI endpoint

Multiple workers can serve different model checkpoints simultaneously,
enabling A/B comparison between models.
"""

import json
import logging
import time
import threading
import uuid
from typing import Optional

import requests
import torch
from transformers import TextIteratorStreamer
from threading import Thread

from src.common.constants import (
    WORKER_HEART_BEAT_INTERVAL,
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
)
from src.common.logging_utils import server_error_msg

logger = logging.getLogger("model_worker")

GB = 1 << 30


def _heart_beat_worker(worker: "ModelWorker") -> None:
    """Background thread that periodically sends heartbeats to the controller."""
    while True:
        time.sleep(WORKER_HEART_BEAT_INTERVAL)
        worker.send_heart_beat()


class ModelWorker:
    """A worker that loads a LLaVA model and handles inference requests.

    Args:
        controller_addr: HTTP address of the controller (e.g. http://localhost:21001).
        worker_addr: This worker's HTTP address (e.g. http://localhost:21002).
        worker_id: Unique identifier for this worker.
        no_register: If True, don't register with the controller.
        model_path: HuggingFace model path or local directory.
        model_base: Base model path (required for LoRA checkpoints).
        model_name: Display name; auto-detected from path if None.
        load_8bit: Use 8-bit quantization.
        load_4bit: Use 4-bit quantization.
        device: Target device ('cuda', 'cpu', etc.).
        use_flash_attn: Enable Flash Attention 2.
        limit_model_concurrency: Max concurrent requests (for semaphore tracking).
    """

    def __init__(
        self,
        controller_addr: str,
        worker_addr: str,
        worker_id: str,
        no_register: bool,
        model_path: str,
        model_base: Optional[str],
        model_name: Optional[str],
        load_8bit: bool,
        load_4bit: bool,
        device: str,
        use_flash_attn: bool = False,
        limit_model_concurrency: int = 5,
    ) -> None:
        self.controller_addr = controller_addr
        self.worker_addr = worker_addr
        self.worker_id = worker_id
        self.limit_model_concurrency = limit_model_concurrency

        if model_path.endswith("/"):
            model_path = model_path[:-1]

        if model_name is None:
            model_paths = model_path.split("/")
            if model_paths[-1].startswith("checkpoint-"):
                self.model_name = model_paths[-2] + "_" + model_paths[-1]
            else:
                self.model_name = model_paths[-1]
        else:
            self.model_name = model_name

        self.device = device
        logger.info("Loading model %s on worker %s ...", self.model_name, worker_id)

        from llava.model.builder import load_pretrained_model
        from llava.mm_utils import process_images, load_image_from_base64, tokenizer_image_token

        self._process_images = process_images
        self._load_image_from_base64 = load_image_from_base64
        self._tokenizer_image_token = tokenizer_image_token

        self.tokenizer, self.model, self.image_processor, self.context_len = (
            load_pretrained_model(
                model_path, model_base, self.model_name,
                load_8bit, load_4bit, device=self.device,
                use_flash_attn=use_flash_attn,
            )
        )
        self.is_multimodal = "llava" in self.model_name.lower()

        if not no_register:
            self.register_to_controller()
            self.heart_beat_thread = threading.Thread(
                target=_heart_beat_worker, args=(self,), daemon=True
            )
            self.heart_beat_thread.start()

    def register_to_controller(self) -> None:
        """Register this worker with the controller."""
        logger.info("Register to controller")
        url = self.controller_addr + "/register_worker"
        data = {
            "worker_name": self.worker_addr,
            "check_heart_beat": True,
            "worker_status": self.get_status(),
        }
        r = requests.post(url, json=data)
        assert r.status_code == 200

    def send_heart_beat(self) -> None:
        """Send a heartbeat to the controller, re-registering if needed."""
        logger.info(
            "Send heart beat. Models: %s. global_counter: n/a",
            [self.model_name],
        )
        url = self.controller_addr + "/receive_heart_beat"
        while True:
            try:
                ret = requests.post(
                    url,
                    json={
                        "worker_name": self.worker_addr,
                        "queue_length": self.get_queue_length(),
                    },
                    timeout=5,
                )
                exist = ret.json()["exist"]
                break
            except requests.exceptions.RequestException as e:
                logger.error("heart beat error: %s", e)
            time.sleep(5)

        if not exist:
            self.register_to_controller()

    def get_queue_length(self) -> int:
        """Return current queue length (placeholder for semaphore tracking)."""
        return 0

    def get_status(self) -> dict:
        """Return worker status for controller registration."""
        return {
            "model_names": [self.model_name],
            "speed": 1,
            "queue_length": self.get_queue_length(),
        }

    @torch.inference_mode()
    def generate_stream(self, params: dict):
        """Generate text in a streaming fashion for the given parameters.

        Args:
            params: Dict containing 'prompt', 'images', 'temperature',
                    'top_p', 'max_new_tokens', and 'stop'.

        Yields:
            JSON-encoded chunks with 'text' and 'error_code' fields.
        """
        tokenizer, model, image_processor = (
            self.tokenizer, self.model, self.image_processor
        )

        prompt = params["prompt"]
        ori_prompt = prompt
        images = params.get("images", None)
        num_image_tokens = 0

        if images is not None and len(images) > 0 and self.is_multimodal:
            if len(images) > 0:
                if len(images) != prompt.count(DEFAULT_IMAGE_TOKEN):
                    raise ValueError(
                        "Number of images does not match number of <image> tokens in prompt"
                    )
                images = [self._load_image_from_base64(image) for image in images]
                image_sizes = [image.size for image in images]
                images = self._process_images(images, image_processor, model.config)

                if type(images) is list:
                    images = [
                        image.to(self.model.device, dtype=torch.float16)
                        for image in images
                    ]
                else:
                    images = images.to(self.model.device, dtype=torch.float16)

                replace_token = DEFAULT_IMAGE_TOKEN
                if getattr(self.model.config, "mm_use_im_start_end", False):
                    replace_token = (
                        DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
                    )
                prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token)
                num_image_tokens = (
                    prompt.count(replace_token) * model.get_vision_tower().num_patches
                )
            else:
                images = None
                image_sizes = None
            image_args = {"images": images, "image_sizes": image_sizes}
        else:
            images = None
            image_args = {}

        temperature = float(params.get("temperature", 1.0))
        top_p = float(params.get("top_p", 1.0))
        max_context_length = getattr(model.config, "max_position_embeddings", 2048)
        max_new_tokens = min(int(params.get("max_new_tokens", 256)), 1024)
        stop_str = params.get("stop", None)
        do_sample = True if temperature > 0.001 else False

        input_ids = (
            self._tokenizer_image_token(
                prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            )
            .unsqueeze(0)
            .to(self.device)
        )
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=15
        )

        max_new_tokens = min(
            max_new_tokens,
            max_context_length - input_ids.shape[-1] - num_image_tokens,
        )

        if max_new_tokens < 1:
            yield (
                json.dumps({
                    "text": ori_prompt + "Exceeds max token length. Please start a new conversation, thanks.",
                    "error_code": 0,
                }).encode() + b"\0"
            )
            return

        thread = Thread(
            target=model.generate,
            kwargs=dict(
                inputs=input_ids,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                streamer=streamer,
                use_cache=True,
                **image_args,
            ),
        )
        thread.start()

        generated_text = ori_prompt
        for new_text in streamer:
            generated_text += new_text
            if stop_str and generated_text.endswith(stop_str):
                generated_text = generated_text[: -len(stop_str)]
            yield (
                json.dumps({"text": generated_text, "error_code": 0}).encode() + b"\0"
            )

    def generate_stream_gate(self, params: dict):
        """Wrapper around generate_stream that catches and reports errors."""
        try:
            for x in self.generate_stream(params):
                yield x
        except ValueError as e:
            logger.error("Caught ValueError: %s", e)
            ret = {"text": server_error_msg, "error_code": 1}
            yield json.dumps(ret).encode() + b"\0"
        except torch.cuda.CudaError as e:
            logger.error("Caught torch.cuda.CudaError: %s", e)
            ret = {"text": server_error_msg, "error_code": 1}
            yield json.dumps(ret).encode() + b"\0"
        except Exception as e:
            logger.error("Caught Unknown Error: %s", e)
            ret = {"text": server_error_msg, "error_code": 1}
            yield json.dumps(ret).encode() + b"\0"
