"""
Constants shared across the LLaVA serving components.

These values configure heartbeat intervals, token indices, and default
directories used by the controller, worker, and frontend.
"""

# Heartbeat configuration
CONTROLLER_HEART_BEAT_EXPIRATION: int = 30
WORKER_HEART_BEAT_INTERVAL: int = 15

# Default log directory
LOGDIR: str = "."

# Model token constants
IGNORE_INDEX: int = -100
IMAGE_TOKEN_INDEX: int = -200
DEFAULT_IMAGE_TOKEN: str = "<image>"
DEFAULT_IMAGE_PATCH_TOKEN: str = "<im_patch>"
DEFAULT_IM_START_TOKEN: str = "<im_start>"
DEFAULT_IM_END_TOKEN: str = "<im_end>"
IMAGE_PLACEHOLDER: str = "<image-placeholder>"
