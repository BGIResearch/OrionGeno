"""OrionGeno gene prediction package."""

__all__ = ["__version__"]
__version__ = "1.1.2"
from .inference_runtime import configure_inference_environment

configure_inference_environment()
