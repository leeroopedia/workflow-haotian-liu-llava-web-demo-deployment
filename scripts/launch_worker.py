#!/usr/bin/env python3
"""
Launch a LLaVA model worker.

The model worker loads a LLaVA checkpoint and registers with the
controller to serve inference requests. Multiple workers can run
simultaneously on different ports to serve different models.

Usage:
    python scripts/launch_worker.py --model-path liuhaotian/llava-v1.5-7b
    python scripts/launch_worker.py --model-path ./my-lora-checkpoint --model-base lmsys/vicuna-7b-v1.5
    python scripts/launch_worker.py --model-path liuhaotian/llava-v1.5-13b --load-4bit
    python scripts/launch_worker.py --help
"""

import argparse
import logging
import sys
import uuid
from pathlib import Path

import uvicorn

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.logging_utils import build_logger

worker_id = str(uuid.uuid4())[:6]
logger = build_logger("model_worker", f"model_worker_{worker_id}.log")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--host", type=str, default="localhost",
        help="Host to bind the worker server (default: localhost)",
    )
    parser.add_argument(
        "--port", type=int, default=21002,
        help="Port for the worker server (default: 21002)",
    )
    parser.add_argument(
        "--worker-address", type=str, default="http://localhost:21002",
        help="Public address of this worker (default: http://localhost:21002)",
    )
    parser.add_argument(
        "--controller-address", type=str, default="http://localhost:21001",
        help="Address of the controller (default: http://localhost:21001)",
    )
    parser.add_argument(
        "--model-path", type=str, required=True,
        help="HuggingFace model ID or local path to LLaVA checkpoint",
    )
    parser.add_argument(
        "--model-base", type=str, default=None,
        help="Base model path (required for LoRA checkpoints)",
    )
    parser.add_argument(
        "--model-name", type=str, default=None,
        help="Override display name (auto-detected from path if omitted)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device to load the model on (default: cuda)",
    )
    parser.add_argument(
        "--limit-model-concurrency", type=int, default=5,
        help="Max concurrent inference requests (default: 5)",
    )
    parser.add_argument(
        "--no-register", action="store_true",
        help="Don't register with the controller (standalone mode)",
    )
    parser.add_argument(
        "--load-8bit", action="store_true",
        help="Use 8-bit quantization to reduce GPU memory",
    )
    parser.add_argument(
        "--load-4bit", action="store_true",
        help="Use 4-bit quantization to reduce GPU memory",
    )
    parser.add_argument(
        "--use-flash-attn", action="store_true",
        help="Enable Flash Attention 2 for faster inference",
    )
    args = parser.parse_args()
    logger.info("args: %s", args)

    from src.worker.model_worker import ModelWorker
    from src.worker.app import app, set_worker

    w = ModelWorker(
        controller_addr=args.controller_address,
        worker_addr=args.worker_address,
        worker_id=worker_id,
        no_register=args.no_register,
        model_path=args.model_path,
        model_base=args.model_base,
        model_name=args.model_name,
        load_8bit=args.load_8bit,
        load_4bit=args.load_4bit,
        device=args.device,
        use_flash_attn=args.use_flash_attn,
        limit_model_concurrency=args.limit_model_concurrency,
    )
    set_worker(w, concurrency_limit=args.limit_model_concurrency)

    logger.info("Starting worker at http://%s:%d", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
