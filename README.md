# LLaVA Web Demo Deployment

> Deploy a LLaVA vision-language model as an interactive web demo using a distributed controller-worker-frontend architecture.

## Overview

### What is this?

This project provides a ready-to-use serving infrastructure for [LLaVA](https://github.com/haotian-liu/LLaVA) (Large Language and Vision Assistant) models. It sets up a three-tier system — controller, model worker, and web frontend — that lets users chat with a multimodal AI through a browser interface, uploading images and receiving streamed text responses.

### Why use this?

Deploying a multimodal model for interactive use involves coordinating model loading, request routing, and a user-facing interface. Without this workflow, you would need to manually wire together a web server, model inference pipeline, and load balancing logic. This project packages all of that into a structured, configurable system that supports multiple concurrent models, quantized inference, and LoRA checkpoints out of the box.

### When to use this?

Use this workflow when you want to:
- Interactively test a trained LLaVA checkpoint through a web browser
- Demo a vision-language model to stakeholders or collaborators
- Run a persistent multimodal chat service with image understanding
- Compare multiple model checkpoints side by side (A/B testing)

**Example use cases:**
- Deploying a fine-tuned LLaVA-v1.5 model for internal evaluation
- Setting up a shared demo server for a research team
- Quick local testing of a LoRA-adapted model before production deployment

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with sufficient VRAM (7B model: ~16 GB; 13B model: ~28 GB; use `--load-4bit` to reduce by ~4x)
- [LLaVA](https://github.com/haotian-liu/LLaVA) package installed

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-haotian-liu-llava-web-demo-deployment.git
cd workflow-haotian-liu-llava-web-demo-deployment
pip install -r requirements.txt

# Install LLaVA (required for model loading)
pip install git+https://github.com/haotian-liu/LLaVA.git
```

### Basic Usage — Web Demo (3 terminals)

**Terminal 1: Start the controller**
```bash
python scripts/launch_controller.py --host localhost --port 21001
```

**Terminal 2: Start a model worker**
```bash
python scripts/launch_worker.py \
    --model-path liuhaotian/llava-v1.5-7b \
    --controller-address http://localhost:21001 \
    --port 21002
```
Wait for the "Uvicorn running on..." message before proceeding.

**Terminal 3: Start the web frontend**
```bash
python scripts/launch_frontend.py \
    --controller-url http://localhost:21001 \
    --port 7860
```

Open `http://localhost:7860` in your browser.

### Basic Usage — CLI Chat (single process)

```bash
python scripts/launch_cli.py \
    --model-path liuhaotian/llava-v1.5-7b \
    --image-file path/to/image.jpg
```

---

## Project Structure

```
workflow-haotian-liu-llava-web-demo-deployment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── serving_config.yaml        # Default configuration reference
├── src/
│   ├── __init__.py
│   ├── common/                    # Shared utilities and constants
│   │   ├── __init__.py
│   │   ├── constants.py           # Heartbeat intervals, token indices
│   │   ├── conversation.py        # Conversation templates and prompt formatting
│   │   └── logging_utils.py       # Logger builder and error messages
│   ├── controller/                # Central dispatch service
│   │   ├── __init__.py
│   │   ├── controller.py          # Controller class with worker management
│   │   └── app.py                 # FastAPI routes for the controller
│   ├── worker/                    # Model inference service
│   │   ├── __init__.py
│   │   ├── model_worker.py        # ModelWorker class with streaming generation
│   │   └── app.py                 # FastAPI routes for the worker
│   ├── frontend/                  # Browser-based chat UI
│   │   ├── __init__.py
│   │   └── gradio_server.py       # Gradio interface with image upload and chat
│   └── cli/                       # Terminal-based chat
│       ├── __init__.py
│       └── chat.py                # Interactive REPL with streaming output
├── scripts/                       # Entry points
│   ├── launch_controller.py       # Start the controller service
│   ├── launch_worker.py           # Start a model worker
│   ├── launch_frontend.py         # Start the Gradio web UI
│   └── launch_cli.py              # Start the CLI chat
└── tests/
    ├── __init__.py
    ├── test_controller.py         # Controller unit tests
    └── test_conversation.py       # Conversation template tests
```

**Why this structure?** This is an inference/serving workflow with four distinct components (controller, worker, frontend, CLI) that share common utilities. Separating each component into its own module under `src/` mirrors the distributed deployment architecture: each can be developed, tested, and deployed independently. The `scripts/` directory provides clear entry points with `--help` documentation for each component.

---

## Configuration

All configuration is done via command-line arguments to the launch scripts. The `config/serving_config.yaml` file documents the default values for reference.

### Key Parameters

| Parameter | Component | Description | Default |
|-----------|-----------|-------------|---------|
| `--host` | All | Network interface to bind | `localhost` (controller/worker), `0.0.0.0` (frontend) |
| `--port` | All | Port number | `21001` (controller), `21002` (worker), `7860` (frontend) |
| `--model-path` | Worker, CLI | HuggingFace model ID or local path | Required |
| `--model-base` | Worker, CLI | Base model for LoRA checkpoints | `None` |
| `--load-4bit` | Worker, CLI | 4-bit quantization (~4x memory savings) | `false` |
| `--load-8bit` | Worker, CLI | 8-bit quantization (~2x memory savings) | `false` |
| `--dispatch-method` | Controller | `lottery` (speed-weighted random) or `shortest_queue` | `shortest_queue` |
| `--share` | Frontend | Create a public Gradio URL | `false` |
| `--temperature` | CLI | Sampling temperature | `0.2` |
| `--max-new-tokens` | CLI | Max tokens per response | `512` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Launch the Controller

The controller is a lightweight FastAPI service that maintains a registry of model workers and routes inference requests.

```bash
python scripts/launch_controller.py --host localhost --port 21001 --dispatch-method shortest_queue
```

#### Step 2: Launch Model Worker(s)

Each worker loads a LLaVA model and registers with the controller. You can run multiple workers on different ports.

```bash
# Standard model
python scripts/launch_worker.py --model-path liuhaotian/llava-v1.5-7b --port 21002

# LoRA checkpoint with base model
python scripts/launch_worker.py --model-path ./my-lora --model-base lmsys/vicuna-7b-v1.5 --port 21003

# 4-bit quantized (lower VRAM)
python scripts/launch_worker.py --model-path liuhaotian/llava-v1.5-13b --load-4bit --port 21004
```

#### Step 3: Launch the Web Frontend

```bash
python scripts/launch_frontend.py --port 7860 --controller-url http://localhost:21001
```

The frontend auto-discovers available models from the controller. Use `--model-list-mode reload` to refresh the model list on each page load.

#### Step 4 (Alternative): CLI Chat

For quick testing without the distributed setup:

```bash
python scripts/launch_cli.py \
    --model-path liuhaotian/llava-v1.5-7b \
    --image-file https://example.com/photo.jpg \
    --temperature 0.2
```

### Advanced Options

- **Multiple workers for A/B testing:** Launch two workers with different `--model-path` values on different ports. Both appear in the frontend dropdown.
- **Flash Attention 2:** Add `--use-flash-attn` to the worker for faster inference (requires `flash-attn` package).
- **Public sharing:** Add `--share` to the frontend to generate a temporary public URL via Gradio.
- **Embed mode:** Add `--embed` to the frontend to hide the title and terms of use (for embedding in an iframe).

---

## Architecture

```
┌──────────┐     ┌──────────────┐     ┌──────────────┐
│ Frontend │────▶│  Controller  │────▶│ Model Worker │
│ (Gradio) │     │  (FastAPI)   │     │  (FastAPI)   │
│ :7860    │     │  :21001      │     │  :21002      │
└──────────┘     └──────────────┘     └──────────────┘
                        │                    │
                        │              ┌─────┴─────┐
                        └─────────────▶│ Worker 2  │
                                       │  :21003   │
                                       └───────────┘
```

- **Controller** manages worker registration, heartbeat monitoring, and request dispatch
- **Workers** load models and handle streaming inference
- **Frontend** provides the chat UI and routes requests through the controller
- **CLI** is a standalone single-process alternative for quick testing

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints, docstrings, and follows standard Python conventions. Each module has a docstring explaining its purpose.

---

## References

- [LLaVA: Large Language and Vision Assistant](https://github.com/haotian-liu/LLaVA)
- [LLaVA Paper (NeurIPS 2023)](https://arxiv.org/abs/2304.08485)
- [LLaVA-v1.5 Paper](https://arxiv.org/abs/2310.03744)
- [LLaVA Model Zoo](https://github.com/haotian-liu/LLaVA/blob/main/docs/MODEL_ZOO.md)

---

## License

This project follows the license terms of the original [LLaVA repository](https://github.com/haotian-liu/LLaVA). The service is intended for research and non-commercial use, subject to the [LLaMA Model License](https://github.com/facebookresearch/llama/blob/main/MODEL_CARD.md) and [OpenAI Terms of Use](https://openai.com/policies/terms-of-use) for training data.
