from typing import Any

import numpy as np
import tensorflow as tf


def configure_tensorflow_runtime(config: dict[str, Any]) -> None:
    """Set deterministic seeds and TensorFlow runtime options."""
    hardware = config.get("hardware", {})
    seed = hardware.get("seed", 42)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    if hardware.get("gpu_memory_growth", True):
        for gpu in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass

    if hardware.get("mixed_precision", False):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

