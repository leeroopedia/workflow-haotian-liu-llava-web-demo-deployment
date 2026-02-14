#!/usr/bin/env python3
"""
Launch the LLaVA controller service.

The controller manages model worker registration, heartbeat monitoring,
and request dispatching. Start this first before launching workers.

Usage:
    python scripts/launch_controller.py
    python scripts/launch_controller.py --host 0.0.0.0 --port 21001
    python scripts/launch_controller.py --dispatch-method lottery
    python scripts/launch_controller.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.logging_utils import build_logger
from src.controller.controller import Controller
from src.controller.app import app, set_controller

logger = build_logger("controller", "controller.log")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--host", type=str, default="localhost",
        help="Host to bind the controller server (default: localhost)",
    )
    parser.add_argument(
        "--port", type=int, default=21001,
        help="Port for the controller server (default: 21001)",
    )
    parser.add_argument(
        "--dispatch-method", type=str, default="shortest_queue",
        choices=["lottery", "shortest_queue"],
        help="Strategy for routing requests to workers (default: shortest_queue)",
    )
    args = parser.parse_args()
    logger.info("args: %s", args)

    ctrl = Controller(args.dispatch_method)
    set_controller(ctrl)

    logger.info(
        "Starting controller at http://%s:%d with dispatch=%s",
        args.host, args.port, args.dispatch_method,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
