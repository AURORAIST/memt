"""Deployment mode selection for the state agent."""

import os

MODE_ENV = "MEMT_STATE_MODE"
URL_ENV = "MEMT_STATE_URL"
API_KEY_ENV = "MEMT_STATE_API_KEY"
NODE_ENV = "MEMT_STATE_NODE_ID"


def state_mode(*, environment=None):
    environment = os.environ if environment is None else environment
    mode = environment.get(MODE_ENV, "embedded")
    if mode not in ("embedded", "service"):
        raise ValueError(f"{MODE_ENV} must be embedded or service")
    return mode
