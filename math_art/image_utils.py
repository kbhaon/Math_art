import cv2
import numpy as np


MAX_SIZE = 1024
CANNY_LOW = 50
CANNY_HIGH = 150


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess(img: np.ndarray, max_size: int = MAX_SIZE) -> dict:
    h, w = img.shape[:2]
    scale = min(max_size / max(h, w), 1.0)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    return {
        "original": img,
        "gray": gray,
        "blurred": blurred,
        "edges": edges,
        "binary": binary,
    }


def extract_contours(edge_img: np.ndarray, top_k: int = 5) -> list:
    contours, _ = cv2.findContours(edge_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = sorted(contours, key=lambda c: cv2.arcLength(c, True), reverse=True)
    return [c.squeeze() for c in contours[:top_k] if len(c) >= 5]


def px_to_math(x: np.ndarray, y: np.ndarray, img_shape: tuple) -> tuple:
    h, w = img_shape[:2]
    cx, cy = w / 2.0, h / 2.0
    return x - cx, -(y - cy)


def math_to_px(mx: np.ndarray, my: np.ndarray, img_shape: tuple) -> tuple:
    h, w = img_shape[:2]
    cx, cy = w / 2.0, h / 2.0
    return mx + cx, -my + cy
