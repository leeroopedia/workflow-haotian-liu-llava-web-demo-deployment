"""
FastAPI application for the controller service.

This module defines the HTTP routes that expose the Controller's
functionality to workers and frontends.
"""

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from src.controller.controller import Controller

app = FastAPI()

# Initialized at startup by the launch script
controller: Controller = None  # type: ignore[assignment]


def set_controller(ctrl: Controller) -> None:
    """Set the global controller instance (called by the launch script)."""
    global controller
    controller = ctrl


@app.post("/register_worker")
async def register_worker(request: Request):
    data = await request.json()
    controller.register_worker(
        data["worker_name"],
        data["check_heart_beat"],
        data.get("worker_status", None),
    )


@app.post("/refresh_all_workers")
async def refresh_all_workers():
    controller.refresh_all_workers()


@app.post("/list_models")
async def list_models():
    models = controller.list_models()
    return {"models": models}


@app.post("/get_worker_address")
async def get_worker_address(request: Request):
    data = await request.json()
    addr = controller.get_worker_address(data["model"])
    return {"address": addr}


@app.post("/receive_heart_beat")
async def receive_heart_beat(request: Request):
    data = await request.json()
    exist = controller.receive_heart_beat(
        data["worker_name"], data["queue_length"]
    )
    return {"exist": exist}


@app.post("/worker_generate_stream")
async def worker_api_generate_stream(request: Request):
    params = await request.json()
    generator = controller.worker_api_generate_stream(params)
    return StreamingResponse(generator)


@app.post("/worker_get_status")
async def worker_api_get_status(request: Request):
    return controller.worker_api_get_status()
