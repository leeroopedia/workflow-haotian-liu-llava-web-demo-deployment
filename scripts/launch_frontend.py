#!/usr/bin/env python3
"""
Launch the Gradio web frontend for LLaVA chat.

The frontend provides an interactive chat interface with image upload,
model selection, and streaming text generation. It connects to the
controller to discover available models and route requests.

Usage:
    python scripts/launch_frontend.py
    python scripts/launch_frontend.py --port 7860 --share
    python scripts/launch_frontend.py --controller-url http://remote-host:21001
    python scripts/launch_frontend.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.logging_utils import build_logger

logger = build_logger("gradio_web_server", "gradio_web_server.log")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0",
        help="Host to bind the web server (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port", type=int, default=7860,
        help="Port for the web server (default: 7860)",
    )
    parser.add_argument(
        "--controller-url", type=str, default="http://localhost:21001",
        help="Address of the controller (default: http://localhost:21001)",
    )
    parser.add_argument(
        "--concurrency-count", type=int, default=16,
        help="Max concurrent Gradio requests (default: 16)",
    )
    parser.add_argument(
        "--model-list-mode", type=str, default="once",
        choices=["once", "reload"],
        help="How to populate the model list: 'once' at start, or 'reload' on each page load",
    )
    parser.add_argument(
        "--share", action="store_true",
        help="Create a public Gradio sharing link",
    )
    parser.add_argument(
        "--embed", action="store_true",
        help="Embed mode: hide title and ToS sections",
    )
    args = parser.parse_args()
    logger.info("args: %s", args)

    from src.frontend.gradio_server import get_model_list, build_demo

    models = get_model_list(args.controller_url)
    logger.info("Available models: %s", models)

    demo = build_demo(
        embed_mode=args.embed,
        models=models,
        controller_url=args.controller_url,
        concurrency_count=args.concurrency_count,
        model_list_mode=args.model_list_mode,
    )

    demo.queue(api_open=False).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
