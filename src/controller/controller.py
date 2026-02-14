"""
Distributed worker controller for LLaVA model serving.

The controller maintains a registry of active model workers, monitors their
health via heartbeats, and dispatches inference requests using configurable
strategies (lottery or shortest-queue).

Endpoints:
    POST /register_worker    - Register a new model worker
    POST /refresh_all_workers - Re-check all registered workers
    POST /list_models        - List all available model names
    POST /get_worker_address - Get a worker address for a given model
    POST /receive_heart_beat - Receive a heartbeat from a worker
    POST /worker_generate_stream - Proxy streaming generation to a worker
    POST /worker_get_status  - Aggregate status across all workers
"""

import dataclasses
import json
import logging
import time
import threading
from enum import Enum, auto
from typing import Dict, List, Optional

import numpy as np
import requests
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from src.common.constants import CONTROLLER_HEART_BEAT_EXPIRATION
from src.common.logging_utils import server_error_msg

logger = logging.getLogger("controller")


class DispatchMethod(Enum):
    """Strategy for routing requests to workers."""
    LOTTERY = auto()
    SHORTEST_QUEUE = auto()

    @classmethod
    def from_str(cls, name: str) -> "DispatchMethod":
        if name == "lottery":
            return cls.LOTTERY
        elif name == "shortest_queue":
            return cls.SHORTEST_QUEUE
        else:
            raise ValueError(f"Invalid dispatch method: {name}")


@dataclasses.dataclass
class WorkerInfo:
    """Metadata about a registered worker."""
    model_names: List[str]
    speed: int
    queue_length: int
    check_heart_beat: bool
    last_heart_beat: float


def _heart_beat_controller(controller: "Controller") -> None:
    """Background thread that removes workers whose heartbeats have expired."""
    while True:
        time.sleep(CONTROLLER_HEART_BEAT_EXPIRATION)
        controller.remove_stale_workers_by_expiration()


class Controller:
    """Central coordinator that manages model worker registration and dispatch.

    Args:
        dispatch_method: Strategy name — 'lottery' or 'shortest_queue'.
    """

    def __init__(self, dispatch_method: str) -> None:
        self.worker_info: Dict[str, WorkerInfo] = {}
        self.dispatch_method = DispatchMethod.from_str(dispatch_method)

        self.heart_beat_thread = threading.Thread(
            target=_heart_beat_controller, args=(self,), daemon=True
        )
        self.heart_beat_thread.start()
        logger.info("Controller initialized with dispatch_method=%s", dispatch_method)

    def register_worker(
        self,
        worker_name: str,
        check_heart_beat: bool,
        worker_status: Optional[dict],
    ) -> bool:
        """Register or re-register a worker.

        Args:
            worker_name: The worker's HTTP address (e.g. http://host:port).
            check_heart_beat: Whether to monitor this worker's heartbeats.
            worker_status: Pre-fetched status dict, or None to query the worker.

        Returns:
            True if registration succeeded.
        """
        if worker_name not in self.worker_info:
            logger.info("Register a new worker: %s", worker_name)
        else:
            logger.info("Register an existing worker: %s", worker_name)

        if not worker_status:
            worker_status = self.get_worker_status(worker_name)
        if not worker_status:
            return False

        self.worker_info[worker_name] = WorkerInfo(
            model_names=worker_status["model_names"],
            speed=worker_status["speed"],
            queue_length=worker_status["queue_length"],
            check_heart_beat=check_heart_beat,
            last_heart_beat=time.time(),
        )
        logger.info("Register done: %s, %s", worker_name, worker_status)
        return True

    def get_worker_status(self, worker_name: str) -> Optional[dict]:
        """Query a worker for its current status."""
        try:
            r = requests.post(worker_name + "/worker_get_status", timeout=5)
        except requests.exceptions.RequestException as e:
            logger.error("Get status fails: %s, %s", worker_name, e)
            return None
        if r.status_code != 200:
            logger.error("Get status fails: %s, %s", worker_name, r)
            return None
        return r.json()

    def remove_worker(self, worker_name: str) -> None:
        """Remove a worker from the registry."""
        del self.worker_info[worker_name]

    def refresh_all_workers(self) -> None:
        """Re-check all workers and remove stale ones."""
        old_info = dict(self.worker_info)
        self.worker_info = {}
        for w_name, w_info in old_info.items():
            if not self.register_worker(w_name, w_info.check_heart_beat, None):
                logger.info("Remove stale worker: %s", w_name)

    def list_models(self) -> List[str]:
        """Return a deduplicated list of all model names across workers."""
        model_names = set()
        for w_name, w_info in self.worker_info.items():
            model_names.update(w_info.model_names)
        return list(model_names)

    def get_worker_address(self, model_name: str) -> str:
        """Select a worker address for the given model using the dispatch strategy.

        Args:
            model_name: The model to route to.

        Returns:
            Worker HTTP address, or empty string if no worker is available.
        """
        if self.dispatch_method == DispatchMethod.LOTTERY:
            worker_names = []
            worker_speeds = []
            for w_name, w_info in self.worker_info.items():
                if model_name in w_info.model_names:
                    worker_names.append(w_name)
                    worker_speeds.append(w_info.speed)
            worker_speeds = np.array(worker_speeds, dtype=np.float32)
            norm = np.sum(worker_speeds)
            if norm < 1e-4:
                return ""
            worker_speeds = worker_speeds / norm
            pt = np.random.choice(np.arange(len(worker_names)), p=worker_speeds)
            return worker_names[pt]

        elif self.dispatch_method == DispatchMethod.SHORTEST_QUEUE:
            worker_names = []
            worker_qlen = []
            for w_name, w_info in self.worker_info.items():
                if model_name in w_info.model_names:
                    worker_names.append(w_name)
                    worker_qlen.append(w_info.queue_length / w_info.speed)
            if len(worker_names) == 0:
                return ""
            min_index = int(np.argmin(worker_qlen))
            w_name = worker_names[min_index]
            self.worker_info[w_name].queue_length += 1
            logger.info(
                "names: %s, queue_lens: %s, ret: %s",
                worker_names, worker_qlen, w_name,
            )
            return w_name
        else:
            raise ValueError(f"Invalid dispatch method: {self.dispatch_method}")

    def receive_heart_beat(self, worker_name: str, queue_length: int) -> bool:
        """Process a heartbeat from a worker.

        Returns:
            True if the worker is known; False otherwise.
        """
        if worker_name not in self.worker_info:
            logger.info("Receive unknown heart beat. %s", worker_name)
            return False
        self.worker_info[worker_name].queue_length = queue_length
        self.worker_info[worker_name].last_heart_beat = time.time()
        logger.info("Receive heart beat. %s", worker_name)
        return True

    def remove_stale_workers_by_expiration(self) -> None:
        """Remove workers whose heartbeats have expired."""
        expire = time.time() - CONTROLLER_HEART_BEAT_EXPIRATION
        to_delete = []
        for worker_name, w_info in self.worker_info.items():
            if w_info.check_heart_beat and w_info.last_heart_beat < expire:
                to_delete.append(worker_name)
        for worker_name in to_delete:
            self.remove_worker(worker_name)

    def worker_api_generate_stream(self, params: dict):
        """Proxy a streaming generation request to the appropriate worker."""
        worker_addr = self.get_worker_address(params["model"])
        if not worker_addr:
            logger.info("no worker: %s", params["model"])
            ret = {"text": server_error_msg, "error_code": 2}
            yield json.dumps(ret).encode() + b"\0"
            return

        try:
            response = requests.post(
                worker_addr + "/worker_generate_stream",
                json=params, stream=True, timeout=5,
            )
            for chunk in response.iter_lines(decode_unicode=False, delimiter=b"\0"):
                if chunk:
                    yield chunk + b"\0"
        except requests.exceptions.RequestException:
            logger.info("worker timeout: %s", worker_addr)
            ret = {"text": server_error_msg, "error_code": 3}
            yield json.dumps(ret).encode() + b"\0"

    def worker_api_get_status(self) -> dict:
        """Aggregate status across all workers (hierarchical management)."""
        model_names = set()
        speed = 0
        queue_length = 0
        for w_name in self.worker_info:
            worker_status = self.get_worker_status(w_name)
            if worker_status is not None:
                model_names.update(worker_status["model_names"])
                speed += worker_status["speed"]
                queue_length += worker_status["queue_length"]
        return {
            "model_names": list(model_names),
            "speed": speed,
            "queue_length": queue_length,
        }
