"""Image embedding helpers built on open_clip."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps

from .config import MODELS

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_rgb_image(source: str | Path | Image.Image) -> Image.Image:
    """Open an image, honour EXIF rotation, compositing transparency onto white."""
    if isinstance(source, Image.Image):
        image = source
    else:
        image = Image.open(source)
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    return image.convert("RGB")


def l2_normalize(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.clip(norms, 1e-12, None)


class ImageEmbedder:
    """Thin, reusable wrapper around an open_clip image encoder."""

    def __init__(self, model_key: str, device: str | None = None) -> None:
        if model_key not in MODELS:
            raise KeyError(f"Unknown model {model_key!r}; choose from {sorted(MODELS)}")
        self.model_key = model_key
        self.spec = MODELS[model_key]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.spec["repo"], device=self.device
        )
        model.eval()
        self.model = model
        self.preprocess = preprocess
        self.dim: int = self.spec["dim"]

    def _tensor(self, images: Sequence[Image.Image]) -> torch.Tensor:
        tensors = [self.preprocess(image.convert("RGB")) for image in images]
        return torch.stack(tensors).to(self.device)

    def encode_images(
        self,
        images: Sequence[Image.Image],
        batch_size: int = 32,
        flip_tta: bool = False,
        progress: Iterable | None = None,
    ) -> np.ndarray:
        """Return L2-normalised float32 embeddings, one row per input image.

        flip_tta=True averages the normalised embedding of the image and its
        horizontal mirror. It is a cheap, training-free query-time improvement.
        """
        images = [image.convert("RGB") for image in images]
        if not images:
            return np.empty((0, self.dim), dtype=np.float32)
        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = images[start : start + batch_size]
                features = self.model.encode_image(self._tensor(batch))
                features = torch.nn.functional.normalize(features.float(), dim=-1)
                if flip_tta:
                    flipped = [image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for image in batch]
                    flip_features = self.model.encode_image(self._tensor(flipped))
                    flip_features = torch.nn.functional.normalize(
                        flip_features.float(), dim=-1
                    )
                    features = torch.nn.functional.normalize(
                        features + flip_features, dim=-1
                    )
                outputs.append(features.cpu().numpy().astype(np.float32))
                if progress is not None:
                    progress.update(len(batch))
        return np.concatenate(outputs, axis=0)

    def encode_query(self, image: Image.Image, flip_tta: bool = False) -> np.ndarray:
        """Encode a single query image and return one L2-normalised vector."""
        vector = self.encode_images([image], batch_size=1, flip_tta=flip_tta)
        return l2_normalize(vector)[0]
