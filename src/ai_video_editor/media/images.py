"""Small image helpers that work with plain numpy (OpenCV is used when installed)."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

try:  # OpenCV comes with the 'scenes' extra; everything works without it.
    import cv2

    _HAS_CV2 = True
except Exception:  # pragma: no cover - depends on environment
    _HAS_CV2 = False


def write_png(path: Path, rgb: np.ndarray) -> Path:
    h, w = rgb.shape[:2]
    channels = 1 if rgb.ndim == 2 else rgb.shape[2]
    color_type = 0 if channels == 1 else 2
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(
            ">I", zlib.crc32(tag + data) & 0xFFFFFFFF
        )

    header = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    payload = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(
        b"IDAT", zlib.compress(raw, 6)
    ) + chunk(b"IEND", b"")
    path.write_bytes(payload)
    return path


def write_image(path_without_suffix: Path, rgb: np.ndarray) -> Path:
    """Write a JPEG with OpenCV when available, else a PNG. Returns the written path."""
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    if _HAS_CV2:
        path = path_without_suffix.with_suffix(".jpg")
        bgr = rgb[..., ::-1] if rgb.ndim == 3 else rgb
        if cv2.imwrite(str(path), np.ascontiguousarray(bgr), [cv2.IMWRITE_JPEG_QUALITY, 85]):
            return path
    return write_png(path_without_suffix.with_suffix(".png"), np.ascontiguousarray(rgb))


def resize_area(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """Block-average resize (adequate for tiny thumbnails used in hashing)."""
    h, w = img.shape[:2]
    ys = np.linspace(0, h, height + 1).astype(int)
    xs = np.linspace(0, w, width + 1).astype(int)
    out = np.empty((height, width, *img.shape[2:]), dtype=np.float64)
    for i in range(height):
        for j in range(width):
            block = img[ys[i] : max(ys[i + 1], ys[i] + 1), xs[j] : max(xs[j + 1], xs[j] + 1)]
            out[i, j] = block.reshape(-1, *img.shape[2:]).mean(axis=0)
    return out


def dhash(gray: np.ndarray, size: int = 8) -> str:
    small = resize_area(gray.astype(np.float64), size + 1, size)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:0{size * size // 4}x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def laplacian_variance(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = (
        -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    )
    return float(lap.var())


def to_gray(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim == 2:
        return rgb
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.uint8)


def color_histogram(rgb: np.ndarray, bins: int = 4) -> np.ndarray:
    q = (rgb.astype(np.int32) * bins) // 256
    idx = q[..., 0] * bins * bins + q[..., 1] * bins + q[..., 2]
    hist = np.bincount(idx.ravel(), minlength=bins**3).astype(np.float64)
    return hist / max(hist.sum(), 1.0)
