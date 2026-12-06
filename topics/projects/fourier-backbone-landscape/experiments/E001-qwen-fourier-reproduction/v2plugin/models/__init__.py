"""Add two transparent observed adapters to the historical model dispatcher."""
from lmms_eval.models import AVAILABLE_CHAT_TEMPLATE_MODELS, AVAILABLE_SIMPLE_MODELS

for name, prefix in (("qwen2_5_vl", "Observed"), ("qwen2_5_vl_fourier", "Fourier")):
    AVAILABLE_CHAT_TEMPLATE_MODELS[name] = f"v2plugin.models.adapter.{prefix}Chat"
    AVAILABLE_SIMPLE_MODELS[name] = f"v2plugin.models.adapter.{prefix}Simple"
AVAILABLE_MODELS = {}
