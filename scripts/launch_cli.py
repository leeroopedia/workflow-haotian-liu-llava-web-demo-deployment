#!/usr/bin/env python3
"""
Launch the CLI chat interface for LLaVA.

Provides a single-process interactive terminal session for quick
model testing without the distributed controller-worker setup.

Usage:
    python scripts/launch_cli.py --model-path liuhaotian/llava-v1.5-7b --image-file image.jpg
    python scripts/launch_cli.py --model-path ./checkpoint --model-base lmsys/vicuna-7b-v1.5 --image-file photo.png
    python scripts/launch_cli.py --model-path liuhaotian/llava-v1.5-13b --image-file image.jpg --load-4bit
    python scripts/launch_cli.py --help
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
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
        "--image-file", type=str, required=True,
        help="Path or URL to the input image",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device to load the model on (default: cuda)",
    )
    parser.add_argument(
        "--conv-mode", type=str, default=None,
        help="Override conversation template (auto-detected if omitted)",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.2,
        help="Sampling temperature (default: 0.2)",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=512,
        help="Maximum tokens to generate per turn (default: 512)",
    )
    parser.add_argument(
        "--load-8bit", action="store_true",
        help="Use 8-bit quantization",
    )
    parser.add_argument(
        "--load-4bit", action="store_true",
        help="Use 4-bit quantization",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Print debug information",
    )
    args = parser.parse_args()

    from src.cli.chat import run_cli_chat

    run_cli_chat(
        model_path=args.model_path,
        image_file=args.image_file,
        model_base=args.model_base,
        device=args.device,
        conv_mode=args.conv_mode,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        load_8bit=args.load_8bit,
        load_4bit=args.load_4bit,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
