"""The two prespecified lighting treatments for RGB leaf crops."""

from hashlib import sha256
from math import log

import numpy as np

PARAMETERS = {
    "gray_world": {"gain_bounds": [0.75, 1.33], "epsilon": 1e-6},
    "color_jitter": {
        "probability": 0.80, "brightness": [0.70, 1.30],
        "contrast": [0.75, 1.25], "red_gain": [1 / 1.20, 1.20],
    },
}
METHODS = tuple(PARAMETERS)
LUMA = np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)


def gray_world(image):
    x = np.ascontiguousarray(image, dtype=np.float32) / np.float32(255)
    config = PARAMETERS["gray_world"]
    means = x.mean(axis=(0, 1), dtype=np.float64)
    gains = np.clip(means.mean() / np.maximum(means, config["epsilon"]), *config["gain_bounds"]).astype(np.float32)
    return np.clip(x * gains, 0, 1) * np.float32(255)


def color_jitter(image, rng):
    config = PARAMETERS["color_jitter"]
    x = np.ascontiguousarray(image, dtype=np.float32)
    if rng.random() >= config["probability"]:
        return x
    x = x / np.float32(255)
    brightness = np.float32(rng.uniform(*config["brightness"]))
    contrast = np.float32(rng.uniform(*config["contrast"]))
    red = np.exp(rng.uniform(*(log(v) for v in config["red_gain"])))
    gains = np.asarray([red, 1, 1 / red], dtype=np.float32)
    center = np.float32(np.mean(x @ LUMA, dtype=np.float64))
    adjusted = (center + contrast * (x - center)) * brightness * gains
    return np.clip(adjusted, 0, 1) * np.float32(255)


def augmentation_seed(protocol, code, direction):
    digest = sha256(f"E4|42|{protocol}|{code}|{direction}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def input_transform(method, training, seed=None):
    if method == "gray_world":
        return gray_world
    if method == "color_jitter":
        if not training:
            return None
        if seed is None:
            raise ValueError("Training-time color jitter requires a dedicated RNG seed")
        rng = np.random.default_rng(seed)
        return lambda image: color_jitter(image, rng)
    raise ValueError(f"Unknown lighting method {method}")


def attach_transform(generator, method, training, seed=None):
    """Run the lighting transform after the existing geometric augmentation."""
    transform = input_transform(method, training, seed)
    if transform is not None:
        datagen = generator.image_data_generator
        original = datagen.preprocessing_function
        datagen.preprocessing_function = lambda image: original(transform(image))
    return generator
