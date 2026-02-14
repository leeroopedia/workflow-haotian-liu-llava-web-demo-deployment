"""
FastAPI application for the model worker service.

Exposes streaming inference and status endpoints. The worker instance
and concurrency semaphore are initialized by the launch script.
"""

import asyncio
from functools import partial

from fastapi import FastAPI, Request, BackgroundTasks
from fastapi.responses import StreamingResponse

from src.worker.model_worker import ModelWorker

app = FastAPI()

# Set at startup by the launch script
worker: ModelWorker = None  # type: ignore[assignment]
model_semaphore = None
global_counter = 0
limit_model_concurrency = 5


def set_worker(w: ModelWorker, concurrency_limit: int = 5) -> None:
    """Initialize the global worker and concurrency settings."""
    global worker, limit_model_concurrency
    worker = w
    limit_model_concurrency = concurrency_limit


def release_model_semaphore(fn=None):
    model_semaphore.release()
    if fn is not None:
        fn()


@app.post("/worker_generate_stream")
async def generate_stream(request: Request):
    global model_semaphore, global_counter
    global_counter += 1
    params = await request.json()

    if model_semaphore is None:
        model_semaphore = asyncio.Semaphore(limit_model_concurrency)
    await model_semaphore.acquire()
    worker.send_heart_beat()
    generator = worker.generate_stream_gate(params)
    background_tasks = BackgroundTasks()
    background_tasks.add_task(
        partial(release_model_semaphore, fn=worker.send_heart_beat)
    )
    return StreamingResponse(generator, background=background_tasks)


@app.post("/worker_get_status")
async def get_status(request: Request):
    return worker.get_status()
