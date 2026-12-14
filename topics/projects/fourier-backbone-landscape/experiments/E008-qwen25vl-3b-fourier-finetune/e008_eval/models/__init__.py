"""Historical lmms-eval external model registry (same Chat path as E001)."""
from lmms_eval.models import AVAILABLE_CHAT_TEMPLATE_MODELS

AVAILABLE_CHAT_TEMPLATE_MODELS["e008_qwen"] = "e008_eval.models.adapter.CalibrationChat"
AVAILABLE_MODELS = {}
