from dataclasses import dataclass
from pathlib import Path
from sys import flags, path

import cv2
import pymupdf  # PyMuPDF
import numpy as np

# Starting defaults — inspect the printed numbers from your test pack and tune if needed
TARGET_WIDTH = 1000
MIN_BLUR_SCORE = 120.0
MIN_BRIGHTNESS = 60.0
OVEREXPOSED_BRIGHTNESS = 235.0
OVEREXPOSED_INK_FLOOR = 200.0  # If even the darkest 0.5% pixels are this pale, ink is washed out
MAX_SKEW_DEGREES = 3.0

SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class PrescanResult:
    file_name: str
    passed: bool
    blur_score: float
    brightness: float
    ink_level: float
    skew_angle: float
    deskew_angle: float
    flags: list[str]


def compute_ink_level(gray: np.ndarray) -> float:
    """Intensity of the darkest 0.5% pixels — low means crisp ink, high means washed out."""
    return float(np.percentile(gray, 0.5))


def load_as_gray(file_path: Path, dpi: int = 150) -> np.ndarray:
    """Loads page 1 of a PDF or an image file into a single-channel uint8 array."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        with pymupdf.open(path) as doc:
            if len(doc) == 0:
                raise ValueError(f"PDF has no pages: {path}")
            pix = doc[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
            gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.stride
            )[:, : pix.width]
            return gray.copy()

    if suffix in SUPPORTED_IMAGES:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"OpenCV could not decode image: {path}")
        return gray

    raise ValueError(f"Unsupported file format: {suffix}")


def resize_to_width(gray: np.ndarray, target_width: int = TARGET_WIDTH) -> np.ndarray:
    """Resizes image to a fixed width (keeping aspect ratio) so blur scores stay comparable."""
    h, w = gray.shape[:2]
    if w == target_width:
        return gray
    scale = target_width / float(w)
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if w > target_width else cv2.INTER_CUBIC
    return cv2.resize(gray, (target_width, new_h), interpolation=interp)


def compute_blur_score(gray: np.ndarray) -> float:
    """Variance of the Laplacian — lower values indicate softer/blurrier edges."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_brightness(gray: np.ndarray) -> float:
    """Mean pixel intensity on the 0 (black) to 255 (white) scale."""
    return float(gray.mean())


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Returns a signed deskew angle (degrees) in [-45, 45] to straighten the text block."""
    # Adaptive thresholding handles uneven brightness and tinted borders better than global Otsu
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )
    # findNonZero returns (x, y) order, avoiding the row/col swap bug from np.where
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 50:
        return 0.0

    (_, _), (_, _), angle = cv2.minAreaRect(coords)

    # Normalize angle to [-45, 45] across both OpenCV >= 4.5 (0, 90] and older [-90, 0)
    if angle > 45.0:
        deskew_angle = angle - 90.0
    elif angle < -45.0:
        deskew_angle = angle + 90.0
    else:
        deskew_angle = angle

    return float(deskew_angle)


def deskew_image(gray: np.ndarray, deskew_angle: float) -> np.ndarray:
    """Rotates an image around its center to straighten tilt (for extractor.py later)."""
    if abs(deskew_angle) < 0.5:
        return gray
    h, w = gray.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, deskew_angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def prescan_invoice(file_path: Path) -> PrescanResult:
    """Runs quality checks on an uploaded invoice before OCR executes."""
    path = Path(file_path)
    gray = load_as_gray(path)
    norm_gray = resize_to_width(gray, TARGET_WIDTH)

    blur_score = compute_blur_score(norm_gray)
    brightness = compute_brightness(norm_gray)
    ink_level = compute_ink_level(norm_gray)
    deskew_angle = estimate_skew_angle(norm_gray)
    skew_angle = abs(deskew_angle)

    flags: list[str] = []
    if brightness < MIN_BRIGHTNESS:
        flags.append("TOO_DARK")
    elif brightness > OVEREXPOSED_BRIGHTNESS and ink_level > OVEREXPOSED_INK_FLOOR:
        flags.append("OVEREXPOSED")

    # Only judge focus when contrast isn't already crushed by bad exposure
    if "TOO_DARK" not in flags and "OVEREXPOSED" not in flags:
        if blur_score < MIN_BLUR_SCORE:
            flags.append("BLURRY_IMAGE")

    if skew_angle > MAX_SKEW_DEGREES:
        flags.append("HIGH_SKEW")

    return PrescanResult(
    file_name=path.name,
    passed=len(flags) == 0,
    blur_score=round(blur_score, 2),
    brightness=round(brightness, 2),
    ink_level=round(ink_level, 2),
    skew_angle=round(skew_angle, 2),
    deskew_angle=round(deskew_angle, 2),
    flags=flags,
    )


if __name__ == "__main__":
    test_dir = Path("data/test_pack")
    files = sorted(
        p
        for p in test_dir.iterdir()
        if p.is_file() and (p.suffix.lower() == ".pdf" or p.suffix.lower() in SUPPORTED_IMAGES)
    )

    print(f"{'FILE':<32} {'BLUR':>8} {'BRIGHT':>8} {'SKEW':>6}  {'STATUS':<6}  FLAGS")
    print("-" * 82)
    for f in files:
        res = prescan_invoice(f)
        status = "PASS" if res.passed else "REJECT"
        flag_str = ", ".join(res.flags) if res.flags else "-"
        print(
            f"{res.file_name:<32} {res.blur_score:>8.2f} {res.brightness:>8.2f} "
            f"{res.skew_angle:>6.2f}  {status:<6}  {flag_str}"
        )