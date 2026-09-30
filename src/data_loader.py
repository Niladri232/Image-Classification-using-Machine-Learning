from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def discover_images(dataset_dir: str) -> Tuple[List[Path], List[str]]:
    root = Path(dataset_dir)

    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    image_paths = []
    labels = []

    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                image_paths.append(image_path)
                labels.append(class_dir.name)

    if not image_paths:
        raise ValueError(
            f"No supported images were found under {root}. "
            "Expected one subdirectory per class."
        )

    return image_paths, labels


def load_image(path: Path, image_size=(64, 64)) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("L")
        image = image.resize(image_size, Image.Resampling.LANCZOS)
        array = np.asarray(image, dtype=np.float32) / 255.0

    return array
