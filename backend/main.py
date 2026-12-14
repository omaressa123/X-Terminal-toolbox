# Image Processing Toolbox - FastAPI Backend
from io import BytesIO
import base64
import json
import math
import os
from pathlib import Path
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

if __package__:
    from .advanced_image_ops import ADVANCED_OPERATION_IDS, process_advanced, visualization_payload
else:
    from advanced_image_ops import ADVANCED_OPERATION_IDS, process_advanced, visualization_payload


MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000


# ---------- Utilities ----------
def read_image_arabic(path):
    """Open images from paths that may contain non-ASCII characters."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img)
    except Exception:
        try:
            return Image.open(path).convert("RGB")
        except Exception:
            return None


def pil_to_cv(img_pil):
    arr = np.array(img_pil.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def cv_to_pil(img_cv):
    img = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img)


def mse(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return np.mean((a - b) ** 2)


def rmse(a, b):
    return math.sqrt(mse(a, b))


def psnr(a, b, maxval=255.0):
    err = mse(a, b)
    if err == 0:
        return float("inf")
    return 10 * math.log10((maxval ** 2) / err)


def _odd_kernel(value, minimum=1):
    value = max(minimum, int(value))
    if value % 2 == 0:
        value += 1
    return value


def _coerce_coordinate(value, default, name):
    """Coerce a UI coordinate to int; missing/empty/None/non-finite fall back to ``default``."""
    if value is None or value == "":
        return int(default)
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=f"{name} must be a number") from error
    if not math.isfinite(numeric):
        raise HTTPException(status_code=400, detail=f"{name} must be a finite number")
    return int(numeric)


def _clamp_box(image, left, top, right, bottom, *, right_is_exclusive=True,
               right_default=0, bottom_default=0, zero_means_edge=True):
    """Normalize a (left, top, right, bottom) box against the image bounds.

    Missing/empty values fall back to their defaults; with ``zero_means_edge``
    (crop/inpaint) a ``right``/``bottom`` of 0 also means the far edge, matching
    the UI defaults. Reversed corners are swapped and out-of-image coordinates
    are clamped to the image instead of failing outright. Returns ``None`` when
    the box does not intersect the image at all. With
    ``right_is_exclusive=False`` (PIL rectangle semantics, inclusive far
    corner) the far edge clamps to ``width - 1`` / ``height - 1``.
    """
    width, height = image.size
    left = _coerce_coordinate(left, 0, "Left")
    top = _coerce_coordinate(top, 0, "Top")
    right = _coerce_coordinate(right, right_default, "Right")
    bottom = _coerce_coordinate(bottom, bottom_default, "Bottom")
    if zero_means_edge and right == 0:
        right = width if right_is_exclusive else width - 1
    if zero_means_edge and bottom == 0:
        bottom = height if right_is_exclusive else height - 1
    if right < left:
        left, right = right, left
    if bottom < top:
        top, bottom = bottom, top
    max_right = width if right_is_exclusive else width - 1
    max_bottom = height if right_is_exclusive else height - 1
    # Empty box (e.g. zero-size crop) keeps its (clamped) position so callers
    # can produce a precise error; truly disjoint boxes clamp to an edge.
    if left > max_right or right < 0 or top > max_bottom or bottom < 0:
        return None
    return (
        max(0, min(left, max_right)),
        max(0, min(top, max_bottom)),
        max(0, min(right, max_right)),
        max(0, min(bottom, max_bottom)),
    )


# ---------- Image Processing Functions ----------
def apply_grayscale(image):
    return ImageOps.grayscale(image).convert("RGB")


def apply_invert(image):
    return ImageOps.invert(image.convert("RGB"))


def apply_sepia(image):
    arr = np.array(image.convert("RGB"), dtype=np.float64)
    tr = arr[:, :, 0] * 0.393 + arr[:, :, 1] * 0.769 + arr[:, :, 2] * 0.189
    tg = arr[:, :, 0] * 0.349 + arr[:, :, 1] * 0.686 + arr[:, :, 2] * 0.168
    tb = arr[:, :, 0] * 0.272 + arr[:, :, 1] * 0.534 + arr[:, :, 2] * 0.131
    out = np.clip(np.stack([tr, tg, tb], axis=2), 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def apply_brightness(image, factor=1.0):
    return ImageEnhance.Brightness(image).enhance(float(factor))


def apply_contrast(image, factor=1.0):
    return ImageEnhance.Contrast(image).enhance(float(factor))


def apply_saturation(image, factor=1.0):
    return ImageEnhance.Color(image).enhance(float(factor))


def apply_gamma(image, gamma=1.0):
    gamma = float(gamma)
    if gamma <= 0:
        raise HTTPException(status_code=400, detail="Gamma must be greater than zero")
    lut = [pow(i / 255.0, 1.0 / gamma) * 255 for i in range(256)]
    return image.point(lut * 3)


def apply_log(image, c=1.0):
    """Logarithmic transformation: s = c * log(1 + r), scaled so r=255 maps to 255 when c=1."""
    try:
        c = float(c)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail="Log factor must be a number") from error
    if not math.isfinite(c) or c <= 0:
        raise HTTPException(status_code=400, detail="Log factor must be greater than zero")
    arr = np.asarray(image.convert("RGB"), dtype=np.float64)
    lut = np.log1p(np.arange(256, dtype=np.float64)) * c * (255.0 / math.log(256.0))
    out = np.clip(np.rint(lut[arr.astype(np.uint8)]), 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def apply_dynamic_range(image):
    """Contrast stretching: extract each channel's min/max and stretch it to 0-255."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float64)
    out = np.zeros_like(arr)
    for channel in range(3):
        values = arr[:, :, channel]
        low, high = float(values.min()), float(values.max())
        if high > low:
            out[:, :, channel] = (values - low) * (255.0 / (high - low))
    return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))


def apply_bit_plane(image, bit_plane=7):
    """Isolate one bit plane (0=LSB .. 7=MSB); set bits render as 255, clear bits as 0."""
    try:
        numeric = float(bit_plane)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail="Bit plane must be an integer between 0 and 7") from error
    if isinstance(bit_plane, bool) or not numeric.is_integer() or not 0 <= numeric <= 7:
        raise HTTPException(status_code=400, detail="Bit plane must be an integer between 0 and 7")
    arr = np.asarray(image.convert("L"), dtype=np.uint8)
    plane = ((arr >> int(numeric)) & 1) * 255
    return Image.fromarray(plane.astype(np.uint8), mode="L").convert("RGB")


def apply_gray_level_slicing(image, lower=100, upper=200, mode="with_background"):
    """Highlight intensities in [lower, upper]: with_background -> outside=0, inside=255;
    without_background -> outside unchanged, inside=255. Applied per RGB channel."""
    try:
        lower, upper = int(lower), int(upper)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail="Gray-level bounds must be integers") from error
    if mode not in ("with_background", "without_background"):
        raise HTTPException(status_code=400, detail="Mode must be 'with_background' or 'without_background'")
    if not 0 <= lower <= upper <= 255:
        raise HTTPException(status_code=400, detail="Gray-level bounds must satisfy 0 <= lower <= upper <= 255")
    arr = np.asarray(image.convert("RGB"))
    inside = (arr >= lower) & (arr <= upper)
    if mode == "with_background":
        out = np.where(inside, 255, 0).astype(np.uint8)
    else:
        out = arr.copy()
        out[inside] = 255
    return Image.fromarray(out)


def apply_histogram(image):
    """Render the grayscale histogram of the image as a 512x220 chart image."""
    counts = np.bincount(np.asarray(image.convert("L")).reshape(-1), minlength=256)
    width, height = 512, 220
    chart = Image.new("RGB", (width, height), (8, 18, 19))
    draw = ImageDraw.Draw(chart)
    left, top, right, bottom = 28, 12, width - 12, height - 25
    draw.line((left, bottom, right, bottom), fill=(0, 255, 136), width=1)
    max_count = max(1, int(counts.max()))
    for value, count in enumerate(counts):
        if not count:
            continue
        x0 = left + round(value * (right - left) / 256)
        x1 = left + round((value + 1) * (right - left) / 256)
        y = bottom - round(int(count) * (bottom - top) / max_count)
        draw.rectangle((x0, y, max(x0, x1 - 1), bottom), fill=(0, 255, 136))
    return chart


def apply_clahe(image, clip_limit=2.0, tile_size=8):
    cv = pil_to_cv(image)
    lab = cv2.cvtColor(cv, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    tile = max(1, int(tile_size))
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile, tile))
    out = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
    return cv_to_pil(out)


def apply_hist_eq(image):
    cv = pil_to_cv(image)
    yuv = cv2.cvtColor(cv, cv2.COLOR_BGR2YUV)
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    return cv_to_pil(cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR))


def apply_sharpen(image):
    return image.filter(ImageFilter.SHARPEN)


def apply_unsharp(image, radius=2.0, percent=150, threshold=3):
    return image.filter(
        ImageFilter.UnsharpMask(
            radius=float(radius),
            percent=int(percent),
            threshold=int(threshold),
        )
    )


def apply_gaussian(image, radius=2.0):
    return image.filter(ImageFilter.GaussianBlur(radius=float(radius)))


def apply_median(image, size=3, ignore_padding=True):
    result, _, _ = process_advanced(
        image,
        "median",
        {"kernel_size": size, "ignore_padding": ignore_padding},
    )
    return result


def apply_bilateral(image, diameter=9, sigma_color=75.0, sigma_space=75.0):
    cv = pil_to_cv(image)
    out = cv2.bilateralFilter(
        cv,
        d=int(diameter),
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
    )
    return cv_to_pil(out)


def apply_denoise(image, h=10.0, h_color=10.0):
    cv = pil_to_cv(image)
    out = cv2.fastNlMeansDenoisingColored(
        cv,
        None,
        h=float(h),
        hColor=float(h_color),
        templateWindowSize=7,
        searchWindowSize=21,
    )
    return cv_to_pil(out)


def apply_deblur(image, blur_sigma=2.0, regularization=0.01):
    try:
        blur_sigma = float(blur_sigma)
        regularization = float(regularization)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail="Blur parameters must be numbers") from error
    if not math.isfinite(blur_sigma) or blur_sigma <= 0 or blur_sigma > 20:
        raise HTTPException(status_code=400, detail="Blur sigma must be greater than zero and at most 20")
    if not math.isfinite(regularization) or regularization <= 0 or regularization > 1:
        raise HTTPException(status_code=400, detail="Regularization must be greater than zero and at most 1")

    pixels = np.asarray(image.convert("RGB"), dtype=np.float64)
    padding = max(1, math.ceil(3 * blur_sigma))
    padded = np.pad(
        pixels,
        ((padding, padding), (padding, padding), (0, 0)),
        mode="reflect",
    )
    height, width = padded.shape[:2]
    y = np.arange(height, dtype=np.float64) - height // 2
    x = np.arange(width, dtype=np.float64) - width // 2
    xx, yy = np.meshgrid(x, y)
    point_spread = np.exp(-(xx ** 2 + yy ** 2) / (2 * blur_sigma ** 2))
    point_spread /= point_spread.sum()

    transfer = np.fft.fft2(np.fft.ifftshift(point_spread))
    inverse = np.conj(transfer) / (np.abs(transfer) ** 2 + regularization)
    frequency_image = np.fft.fft2(padded, axes=(0, 1))
    restored = np.fft.ifft2(frequency_image * inverse[:, :, None], axes=(0, 1)).real
    restored = restored[padding:padding + image.height, padding:padding + image.width]
    return Image.fromarray(np.clip(restored, 0, 255).astype(np.uint8))


def apply_smoothing(image, kernel_size=5):
    """Apply smoothing filter using averaging."""
    cv = pil_to_cv(image)
    k = _odd_kernel(kernel_size, 1)
    out = cv2.filter2D(cv, -1, np.ones((k, k), np.float32) / (k * k))
    return cv_to_pil(out)


def apply_emboss(image):
    return image.filter(ImageFilter.EMBOSS)


def apply_canny(image, threshold1=100, threshold2=200):
    cv = pil_to_cv(image)
    gray = cv2.cvtColor(cv, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, int(threshold1), int(threshold2))
    return cv_to_pil(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))


def apply_sobel(image, kernel_size=3, ignore_padding=True):
    """Apply Sobel edge detection."""
    result, _, _ = process_advanced(
        image,
        "sobel",
        {"kernel_size": kernel_size, "ignore_padding": ignore_padding},
    )
    return result


def apply_lowpass(image, kernel_size=9, sigma=3.0):
    """Apply low-pass filter (blurring)."""
    cv = pil_to_cv(image)
    k = _odd_kernel(kernel_size, 3)
    out = cv2.GaussianBlur(cv, (k, k), float(sigma))
    return cv_to_pil(out)


def apply_highpass(image, kernel_size=9, sigma=3.0):
    """Apply high-pass filter (edge enhancement)."""
    result, _, _ = process_advanced(
        image,
        "highpass_spatial",
        {"kernel_size": kernel_size, "sigma": sigma},
    )
    return result


def apply_rotate(image, degrees=90):
    return image.rotate(-float(degrees), expand=True)


def apply_crop(image, left=0, top=0, right=0, bottom=0):
    box = _clamp_box(image, left, top, right, bottom)
    if box is None or box[2] <= box[0] or box[3] <= box[1]:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid crop bounds ({left}, {top}, {right}, {bottom}) for a "
                f"{image.width}x{image.height} image (width x height); "
                "right/bottom of 0 means the image edge"
            ),
        )
    return image.crop(box)


def apply_affine(image, translate_x=0, translate_y=0, scale=1.0, shear_x=0.0, shear_y=0.0, angle=0.0):
    """General affine transform about the image centre (cv2.warpAffine), canvas size unchanged.

    Combines rotation (angle, degrees counter-clockwise), uniform scale, shear, and
    translation (pixels; +x right, +y down). Regions mapped outside the frame are 0.
    """
    try:
        translate_x, translate_y = float(translate_x), float(translate_y)
        scale, shear_x, shear_y, angle = float(scale), float(shear_x), float(shear_y), float(angle)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail="Affine parameters must be numbers") from error
    values = (translate_x, translate_y, scale, shear_x, shear_y, angle)
    if not all(math.isfinite(v) for v in values):
        raise HTTPException(status_code=400, detail="Affine parameters must be finite")
    if scale <= 0:
        raise HTTPException(status_code=400, detail="Affine scale must be greater than zero")

    radians = math.radians(angle)
    rotation = np.array([[math.cos(radians), -math.sin(radians)], [math.sin(radians), math.cos(radians)]])
    shear = np.array([[1.0, shear_x], [shear_y, 1.0]])
    linear = rotation @ shear * scale
    center = np.array([(image.width - 1) / 2.0, (image.height - 1) / 2.0])
    offset = center - linear @ center + np.array([translate_x, translate_y])
    matrix = np.hstack([linear, offset.reshape(2, 1)]).astype(np.float64)
    cv = pil_to_cv(image)
    out = cv2.warpAffine(cv, matrix, (image.width, image.height), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return cv_to_pil(out)


def create_collage(image):
    w, h = image.size
    new = Image.new("RGB", (w * 2, h * 2))
    new.paste(image, (0, 0))
    new.paste(image.rotate(90), (w, 0))
    new.paste(image.rotate(180), (0, h))
    new.paste(image.rotate(270), (w, h))
    return new


def add_text(image, text="Text", x=10, y=10, font_size=48):
    result = image.copy()
    d = ImageDraw.Draw(result)
    size = int(font_size)
    font = None
    for font_name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            font = ImageFont.truetype(font_name, size)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    d.text((int(x), int(y)), str(text), fill=(255, 200, 0), font=font)
    return result


def draw_black(image, left=0, top=0, right=10, bottom=10):
    result = image.copy()
    box = _clamp_box(
        image, left, top, right, bottom,
        right_is_exclusive=False, right_default=10, bottom_default=10,
        zero_means_edge=False,
    )
    if box is None:
        # Rectangle entirely outside the image: nothing to draw.
        return result
    d = ImageDraw.Draw(result)
    d.rectangle(box, fill=(0, 0, 0))
    return result


def apply_salt_pepper(image, amount=10):
    """Add salt and pepper noise."""
    cv = pil_to_cv(image)
    noise = cv.copy()
    thresh = int(amount)
    salt = np.random.randint(0, 255, cv.shape[:2])
    pepper = np.random.randint(0, 255, cv.shape[:2])
    noise[salt < thresh] = [255, 255, 255]
    noise[pepper < thresh] = [0, 0, 0]
    return cv_to_pil(noise)


def auto_enhance(image):
    """Denoise -> CLAHE -> Unsharp."""
    denoised = apply_denoise(image)
    clahe = apply_clahe(denoised)
    return apply_unsharp(clahe)


def apply_inpainting(
    image,
    left=0,
    top=0,
    right=0,
    bottom=0,
    radius=3,
    method="telea",
    refine_with_grabcut=False,
):
    w, h = image.size
    box = _clamp_box(image, left, top, right, bottom)
    if box is None or box[2] <= box[0] or box[3] <= box[1]:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid inpaint region ({left}, {top}, {right}, {bottom}) for a "
                f"{w}x{h} image (width x height); right/bottom of 0 means the image edge"
            ),
        )
    left, top, right, bottom = box
    cv = pil_to_cv(image)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[top:bottom, left:right] = 255

    if refine_with_grabcut:
        try:
            margin = 10
            rx0 = max(0, left - margin)
            ry0 = max(0, top - margin)
            rx1 = min(w - 1, right + margin)
            ry1 = min(h - 1, bottom + margin)
            rect_gc = (rx0, ry0, max(1, rx1 - rx0), max(1, ry1 - ry0))
            mask_gc = np.zeros(cv.shape[:2], np.uint8)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(cv, mask_gc, rect_gc, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
            new_mask = np.where((mask_gc == 2) | (mask_gc == 0), 0, 255).astype("uint8")
            mask = np.clip(mask | new_mask, 0, 255)
        except Exception:
            pass

    cv_method = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    inp_radius = max(1, int(radius))
    return cv_to_pil(cv2.inpaint(cv, mask, inp_radius, cv_method))


# ---------- FastAPI Application ----------
app = FastAPI(title="Image Processing Toolbox")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Metadata", "X-Image-ID"],
)

_uploaded_images = {}


def _decode_upload(data):
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the 25 MB limit")
    arr = np.frombuffer(data, dtype=np.uint8)
    cv = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if cv is None:
        raise HTTPException(status_code=400, detail="Could not decode the uploaded image")
    if cv.dtype != np.uint8:
        raise HTTPException(status_code=400, detail="Only 8-bit images are supported")
    if cv.shape[0] * cv.shape[1] > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=413, detail="Image dimensions exceed the 40 million pixel limit")
    if cv.ndim == 2:
        pil = Image.fromarray(cv, mode="L").convert("RGB")
    elif cv.shape[2] == 4:
        pil = Image.fromarray(cv2.cvtColor(cv, cv2.COLOR_BGRA2RGBA)).convert("RGB")
    elif cv.shape[2] == 3:
        pil = Image.fromarray(cv2.cvtColor(cv, cv2.COLOR_BGR2RGB))
    else:
        raise HTTPException(status_code=400, detail="Only grayscale, RGB, or RGBA images are supported")
    return pil


def _encode_image(image):
    output = BytesIO()
    image.convert("RGB").save(output, format="PNG")
    return output.getvalue()


def _store_image(image, filename):
    image_id = uuid.uuid4().hex
    _uploaded_images[image_id] = {"image": image.convert("RGB").copy(), "filename": filename}
    return image_id


def _get_image(image_id):
    record = _uploaded_images.get(image_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Unknown or expired image ID")
    return record["image"].copy(), record["filename"]


LABS = {
    "lab1": {
        "title": "Color & Tone",
        "operations": {
            "grayscale": {"name": "Grayscale", "parameters": []},
            "invert": {"name": "Invert", "parameters": []},
            "sepia": {"name": "Sepia", "parameters": []},
            "brightness": {"name": "Brightness", "parameters": [
                {"id": "factor", "label": "Brightness factor", "type": "number", "default": 1.0, "min": 0.2, "max": 2.5, "step": 0.05}
            ]},
            "contrast": {"name": "Contrast", "parameters": [
                {"id": "factor", "label": "Contrast factor", "type": "number", "default": 1.0, "min": 0.2, "max": 2.5, "step": 0.05}
            ]},
            "saturation": {"name": "Saturation", "parameters": [
                {"id": "factor", "label": "Saturation factor", "type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}
            ]},
            "gamma": {"name": "Gamma", "parameters": [
                {"id": "gamma", "label": "Gamma", "type": "number", "default": 1.0, "min": 0.2, "max": 3.0, "step": 0.05}
            ]},
            "clahe": {"name": "CLAHE", "parameters": [
                {"id": "clip_limit", "label": "Clip limit", "type": "number", "default": 2.0, "min": 0.1, "max": 10.0, "step": 0.1},
                {"id": "tile_size", "label": "Tile grid size", "type": "number", "default": 8, "min": 2, "max": 64, "step": 1}
            ]},
            "histogram_equalization": {"name": "Histogram Equalization", "parameters": []},
            "log_transform": {"name": "Logarithmic Transformation", "parameters": [
                {"id": "c", "label": "Log factor (c)", "type": "number", "default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1}
            ]},
            "dynamic_range": {"name": "Dynamic Range Stretch", "parameters": []},
            "bit_plane_slicing": {"name": "Bit Plane Slicing", "parameters": [
                {"id": "bit_plane", "label": "Bit plane (0=LSB, 7=MSB)", "type": "number", "default": 7, "min": 0, "max": 7, "step": 1}
            ]},
            "gray_level_slicing": {"name": "Gray Level Slicing", "parameters": [
                {"id": "lower", "label": "Lower intensity", "type": "number", "default": 100, "min": 0, "max": 255, "step": 1},
                {"id": "upper", "label": "Upper intensity", "type": "number", "default": 200, "min": 0, "max": 255, "step": 1},
                {"id": "mode", "label": "Slicing mode", "type": "select", "default": "with_background", "options": ["with_background", "without_background"]}
            ]},
            "histogram_display": {"name": "Histogram", "parameters": []},
        },
    },
    "lab2": {
        "title": "Detail & Noise",
        "operations": {
            "sharpen": {"name": "Sharpen", "parameters": []},
            "unsharp": {"name": "Unsharp Mask", "parameters": [
                {"id": "radius", "label": "Radius", "type": "number", "default": 2.0, "min": 0.1, "max": 20.0, "step": 0.1},
                {"id": "percent", "label": "Percent", "type": "number", "default": 150, "min": 1, "max": 500, "step": 1},
                {"id": "threshold", "label": "Threshold", "type": "number", "default": 3, "min": 0, "max": 255, "step": 1}
            ]},
            "gaussian": {"name": "Gaussian Blur", "parameters": [
                {"id": "radius", "label": "Radius", "type": "number", "default": 2.0, "min": 0.1, "max": 30.0, "step": 0.1}
            ]},
            "median": {"name": "Median Blur", "parameters": [
                {"id": "size", "label": "Kernel size", "type": "number", "default": 3, "min": 3, "max": 31, "step": 2},
                {"id": "ignore_padding", "label": "Preserve border pixels", "type": "boolean", "default": True}
            ]},
            "bilateral": {"name": "Bilateral Filter", "parameters": [
                {"id": "diameter", "label": "Diameter", "type": "number", "default": 9, "min": 1, "max": 31, "step": 1},
                {"id": "sigma_color", "label": "Sigma color", "type": "number", "default": 75.0, "min": 1.0, "max": 250.0, "step": 1.0},
                {"id": "sigma_space", "label": "Sigma space", "type": "number", "default": 75.0, "min": 1.0, "max": 250.0, "step": 1.0}
            ]},
            "denoise": {"name": "Fast NLM Denoise", "parameters": [
                {"id": "h", "label": "Luma strength", "type": "number", "default": 10.0, "min": 1.0, "max": 50.0, "step": 1.0},
                {"id": "h_color", "label": "Color strength", "type": "number", "default": 10.0, "min": 1.0, "max": 50.0, "step": 1.0}
            ]},
            "smoothing": {"name": "Averaging Smoothing", "parameters": [
                {"id": "kernel_size", "label": "Kernel size", "type": "number", "default": 5, "min": 1, "max": 31, "step": 2}
            ]},
            "emboss": {"name": "Emboss", "parameters": []},
        },
    },
    "lab3": {
        "title": "Edge & Frequency",
        "operations": {
            "canny": {"name": "Canny Edge", "parameters": [
                {"id": "threshold1", "label": "Lower threshold", "type": "number", "default": 100, "min": 0, "max": 255, "step": 1},
                {"id": "threshold2", "label": "Upper threshold", "type": "number", "default": 200, "min": 0, "max": 255, "step": 1}
            ]},
            "sobel": {"name": "Sobel Combined", "analysis": True, "parameters": [
                {"id": "kernel_size", "label": "Kernel size", "type": "number", "default": 3, "min": 1, "max": 31, "step": 2},
                {"id": "ignore_padding", "label": "Preserve border pixels", "type": "boolean", "default": True}
            ]},
            "sobel_gx": {"name": "Sobel Horizontal (Gx)", "analysis": True, "parameters": [
                {"id": "ignore_padding", "label": "Preserve border pixels", "type": "boolean", "default": True}
            ]},
            "sobel_gy": {"name": "Sobel Vertical (Gy)", "analysis": True, "parameters": [
                {"id": "ignore_padding", "label": "Preserve border pixels", "type": "boolean", "default": True}
            ]},
            "sobel_gd": {"name": "Sobel Diagonal (Gd)", "analysis": True, "parameters": [
                {"id": "ignore_padding", "label": "Preserve border pixels", "type": "boolean", "default": True}
            ]},
            "lowpass": {"name": "Low Pass", "parameters": [
                {"id": "kernel_size", "label": "Kernel size", "type": "number", "default": 9, "min": 3, "max": 31, "step": 2},
                {"id": "sigma", "label": "Sigma", "type": "number", "default": 3.0, "min": 0.1, "max": 30.0, "step": 0.1}
            ]},
            "highpass": {"name": "High Pass", "parameters": [
                {"id": "kernel_size", "label": "Kernel size", "type": "number", "default": 9, "min": 3, "max": 31, "step": 2},
                {"id": "sigma", "label": "Sigma", "type": "number", "default": 3.0, "min": 0.1, "max": 30.0, "step": 0.1}
            ]},
        },
    },
    "lab4": {
        "title": "Geometric Tools",
        "operations": {
            "rotate": {"name": "Rotate", "parameters": [
                {"id": "degrees", "label": "Degrees clockwise", "type": "number", "default": 90, "min": -360, "max": 360, "step": 1}
            ]},
            "crop": {"name": "Crop", "parameters": [
                {"id": "left", "label": "Left", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "top", "label": "Top", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "right", "label": "Right (0 = image width)", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "bottom", "label": "Bottom (0 = image height)", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1}
            ]},
            "collage": {"name": "2x2 Collage", "parameters": []},
            "affine_transform": {"name": "Affine Transformation", "parameters": [
                {"id": "translate_x", "label": "Translate X (px, +right)", "type": "number", "default": 0, "min": -100000, "max": 100000, "step": 1},
                {"id": "translate_y", "label": "Translate Y (px, +down)", "type": "number", "default": 0, "min": -100000, "max": 100000, "step": 1},
                {"id": "scale", "label": "Scale factor", "type": "number", "default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1},
                {"id": "shear_x", "label": "Shear X", "type": "number", "default": 0.0, "min": -2.0, "max": 2.0, "step": 0.05},
                {"id": "shear_y", "label": "Shear Y", "type": "number", "default": 0.0, "min": -2.0, "max": 2.0, "step": 0.05},
                {"id": "angle", "label": "Rotation angle (degrees, counter-clockwise)", "type": "number", "default": 0, "min": -360, "max": 360, "step": 1}
            ]},
        },
    },
    "lab5": {
        "title": "Drawing & Text",
        "operations": {
            "add_text": {"name": "Add Text", "parameters": [
                {"id": "text", "label": "Text", "type": "text", "default": "Text"},
                {"id": "x", "label": "X position", "type": "number", "default": 10, "min": 0, "max": 100000, "step": 1},
                {"id": "y", "label": "Y position", "type": "number", "default": 10, "min": 0, "max": 100000, "step": 1},
                {"id": "font_size", "label": "Font size", "type": "number", "default": 48, "min": 6, "max": 500, "step": 1}
            ]},
            "draw_black": {"name": "Draw Black Rectangle", "parameters": [
                {"id": "left", "label": "Left", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "top", "label": "Top", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "right", "label": "Right", "type": "number", "default": 10, "min": 1, "max": 100000, "step": 1},
                {"id": "bottom", "label": "Bottom", "type": "number", "default": 10, "min": 1, "max": 100000, "step": 1}
            ]},
        },
    },
    "lab6": {
        "title": "Noise & Enhancement",
        "operations": {
            "salt_pepper": {"name": "Salt & Pepper Noise", "parameters": [
                {"id": "amount", "label": "Amount threshold", "type": "number", "default": 10, "min": 1, "max": 255, "step": 1}
            ]},
            "auto_enhance": {"name": "Auto Enhance", "parameters": []},
        },
    },
    "lab7": {
        "title": "Object Removal",
        "operations": {
            "inpaint": {"name": "Inpaint Region", "parameters": [
                {"id": "left", "label": "Region left", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "top", "label": "Region top", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "right", "label": "Region right", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "bottom", "label": "Region bottom", "type": "number", "default": 0, "min": 0, "max": 100000, "step": 1},
                {"id": "radius", "label": "Inpaint radius", "type": "number", "default": 3, "min": 1, "max": 100, "step": 1},
                {"id": "method", "label": "Inpaint method", "type": "select", "default": "telea", "options": ["telea", "ns"]},
                {"id": "refine_with_grabcut", "label": "Refine mask with GrabCut", "type": "boolean", "default": False}
            ]},
        },
    },
    "lab8": {
        "title": "Image Restoration",
        "operations": {
            "restore_denoise": {"name": "Denoise (NLM)", "parameters": [
                {"id": "h", "label": "Luma strength", "type": "number", "default": 10.0, "min": 1.0, "max": 50.0, "step": 1.0},
                {"id": "h_color", "label": "Color strength", "type": "number", "default": 10.0, "min": 1.0, "max": 50.0, "step": 1.0}
            ]},
            "deblur": {"name": "Deblur (Wiener)", "parameters": [
                {"id": "blur_sigma", "label": "Blur radius", "type": "number", "default": 2.0, "min": 0.1, "max": 20.0, "step": 0.1},
                {"id": "regularization", "label": "Regularization", "type": "number", "default": 0.01, "min": 0.001, "max": 1.0, "step": 0.001}
            ]},
            "minimum": {"name": "Minimum Filter", "analysis": True, "parameters": [
                {"id": "kernel_size", "label": "Kernel size", "type": "number", "default": 3, "min": 3, "max": 31, "step": 2},
                {"id": "ignore_padding", "label": "Preserve border pixels", "type": "boolean", "default": True}
            ]},
            "maximum": {"name": "Maximum Filter", "analysis": True, "parameters": [
                {"id": "kernel_size", "label": "Kernel size", "type": "number", "default": 3, "min": 3, "max": 31, "step": 2},
                {"id": "ignore_padding", "label": "Preserve border pixels", "type": "boolean", "default": True}
            ]},
        },
    },
    "lab9": {
        "title": "Spatial Domain",
        "operations": {
            "laplacian": {"name": "Laplacian Filter", "analysis": True, "parameters": [
                {"id": "kernel_size", "label": "Kernel size", "type": "select", "default": "3", "options": ["1", "3"]},
                {"id": "ignore_padding", "label": "Preserve border pixels", "type": "boolean", "default": True}
            ]},
            "normalize": {"name": "Image Normalization", "analysis": True, "parameters": []},
        },
    },
    "lab10": {
        "title": "Frequency Domain",
        "operations": {
            "frequency_lowpass": {"name": "DFT Ideal Low-Pass", "analysis": True, "parameters": [
                {"id": "cutoff", "label": "Cutoff frequency", "type": "number", "default": 30, "min": 1, "max": 4096, "step": 1}
            ]},
        },
    },
    "lab11": {
        "title": "Image Segmentation",
        "operations": {
            "threshold_segment": {"name": "Threshold Segmentation", "analysis": True, "parameters": [
                {"id": "threshold", "label": "Threshold", "type": "number", "default": 127, "min": 0, "max": 255, "step": 1}
            ]},
            "threshold_iterative": {"name": "Automatic Iterative Threshold", "analysis": True, "parameters": [
                {"id": "initial_threshold", "label": "Initial threshold", "type": "number", "default": 127, "min": 0, "max": 255, "step": 1},
                {"id": "tolerance", "label": "Stopping tolerance", "type": "number", "default": 0.5, "min": 0, "max": 10, "step": 0.1},
                {"id": "max_iterations", "label": "Maximum iterations", "type": "number", "default": 100, "min": 1, "max": 500, "step": 1}
            ]},
            "edge_segment": {"name": "Edge-Based Segmentation (LoG)", "analysis": True, "parameters": [
                {"id": "sigma", "label": "Gaussian sigma", "type": "number", "default": 1.0, "min": 0.1, "max": 20, "step": 0.1},
                {"id": "threshold", "label": "Edge threshold", "type": "number", "default": 30, "min": 0, "max": 255, "step": 1}
            ]},
            "region_grow": {"name": "4-Way Region Growing", "analysis": True, "parameters": [
                {"id": "seed_x", "label": "Seed X (column, zero-based)", "type": "number", "default": 4, "min": 0, "max": 100000, "step": 1},
                {"id": "seed_y", "label": "Seed Y (row, zero-based)", "type": "number", "default": 5, "min": 0, "max": 100000, "step": 1},
                {"id": "similarity_threshold", "label": "Similarity threshold", "type": "number", "default": 5, "min": 0, "max": 255, "step": 1},
                {"id": "similarity_mode", "label": "Similarity criterion", "type": "select", "default": "region_mean", "options": ["region_mean", "seed"]}
            ]},
        },
    },
    "lab12": {
        "title": "Morphological Processing",
        "operations": {
            "morph_erosion": {"name": "Erosion", "analysis": True, "parameters": [
                {"id": "structuring_element_size", "label": "Structuring element size", "type": "number", "default": 3, "min": 1, "max": 31, "step": 2},
                {"id": "shape", "label": "Structuring element shape", "type": "select", "default": "square", "options": ["square", "cross", "ellipse"]},
                {"id": "iterations", "label": "Iterations", "type": "number", "default": 1, "min": 1, "max": 10, "step": 1},
                {"id": "threshold", "label": "Binary threshold", "type": "number", "default": 127, "min": 0, "max": 255, "step": 1}
            ]},
            "morph_dilation": {"name": "Dilation", "analysis": True, "parameters": [
                {"id": "structuring_element_size", "label": "Structuring element size", "type": "number", "default": 3, "min": 1, "max": 31, "step": 2},
                {"id": "shape", "label": "Structuring element shape", "type": "select", "default": "square", "options": ["square", "cross", "ellipse"]},
                {"id": "iterations", "label": "Iterations", "type": "number", "default": 1, "min": 1, "max": 10, "step": 1},
                {"id": "threshold", "label": "Binary threshold", "type": "number", "default": 127, "min": 0, "max": 255, "step": 1}
            ]},
            "morph_gradient": {"name": "Morphological Gradient", "analysis": True, "parameters": [
                {"id": "structuring_element_size", "label": "Structuring element size", "type": "number", "default": 3, "min": 1, "max": 31, "step": 2},
                {"id": "shape", "label": "Structuring element shape", "type": "select", "default": "square", "options": ["square", "cross", "ellipse"]},
                {"id": "iterations", "label": "Iterations", "type": "number", "default": 1, "min": 1, "max": 10, "step": 1},
                {"id": "threshold", "label": "Binary threshold", "type": "number", "default": 127, "min": 0, "max": 255, "step": 1}
            ]},
            "morph_opening": {"name": "Opening", "analysis": True, "parameters": [
                {"id": "structuring_element_size", "label": "Structuring element size", "type": "number", "default": 3, "min": 1, "max": 31, "step": 2},
                {"id": "shape", "label": "Structuring element shape", "type": "select", "default": "square", "options": ["square", "cross", "ellipse"]},
                {"id": "iterations", "label": "Iterations", "type": "number", "default": 1, "min": 1, "max": 10, "step": 1},
                {"id": "threshold", "label": "Binary threshold", "type": "number", "default": 127, "min": 0, "max": 255, "step": 1}
            ]},
            "morph_closing": {"name": "Closing", "analysis": True, "parameters": [
                {"id": "structuring_element_size", "label": "Structuring element size", "type": "number", "default": 3, "min": 1, "max": 31, "step": 2},
                {"id": "shape", "label": "Structuring element shape", "type": "select", "default": "square", "options": ["square", "cross", "ellipse"]},
                {"id": "iterations", "label": "Iterations", "type": "number", "default": 1, "min": 1, "max": 10, "step": 1},
                {"id": "threshold", "label": "Binary threshold", "type": "number", "default": 127, "min": 0, "max": 255, "step": 1}
            ]},
        },
    },
    "lab13": {
        "title": "Image Compression",
        "operations": {
            "compress_huffman": {"name": "Huffman Encode / Decode", "analysis": True, "parameters": [
                {"id": "mode", "label": "Compression mode", "type": "select", "default": "lossless", "options": ["lossless", "lossy"]},
                {"id": "quantization_step", "label": "Lossy quantization step", "type": "number", "default": 16, "min": 1, "max": 255, "step": 1}
            ]},
        },
    },
}


def _process_image(image, operation_id, params):
    operations = {
        "grayscale": lambda img, p: apply_grayscale(img),
        "invert": lambda img, p: apply_invert(img),
        "sepia": lambda img, p: apply_sepia(img),
        "brightness": lambda img, p: apply_brightness(img, p.get("factor", 1.0)),
        "contrast": lambda img, p: apply_contrast(img, p.get("factor", 1.0)),
        "saturation": lambda img, p: apply_saturation(img, p.get("factor", 1.0)),
        "gamma": lambda img, p: apply_gamma(img, p.get("gamma", 1.0)),
        "clahe": lambda img, p: apply_clahe(img, p.get("clip_limit", 2.0), p.get("tile_size", 8)),
        "histogram_equalization": lambda img, p: apply_hist_eq(img),
        "log_transform": lambda img, p: apply_log(img, p.get("c", 1.0)),
        "dynamic_range": lambda img, p: apply_dynamic_range(img),
        "bit_plane_slicing": lambda img, p: apply_bit_plane(img, p.get("bit_plane", 7)),
        "gray_level_slicing": lambda img, p: apply_gray_level_slicing(img, p.get("lower", 100), p.get("upper", 200), p.get("mode", "with_background")),
        "histogram_display": lambda img, p: apply_histogram(img),
        "sharpen": lambda img, p: apply_sharpen(img),
        "unsharp": lambda img, p: apply_unsharp(img, p.get("radius", 2.0), p.get("percent", 150), p.get("threshold", 3)),
        "gaussian": lambda img, p: apply_gaussian(img, p.get("radius", 2.0)),
        "median": lambda img, p: apply_median(img, p.get("size", 3), p.get("ignore_padding", True)),
        "bilateral": lambda img, p: apply_bilateral(img, p.get("diameter", 9), p.get("sigma_color", 75.0), p.get("sigma_space", 75.0)),
        "denoise": lambda img, p: apply_denoise(img, p.get("h", 10.0), p.get("h_color", 10.0)),
        "restore_denoise": lambda img, p: apply_denoise(img, p.get("h", 10.0), p.get("h_color", 10.0)),
        "deblur": lambda img, p: apply_deblur(img, p.get("blur_sigma", 2.0), p.get("regularization", 0.01)),
        "smoothing": lambda img, p: apply_smoothing(img, p.get("kernel_size", 5)),
        "emboss": lambda img, p: apply_emboss(img),
        "canny": lambda img, p: apply_canny(img, p.get("threshold1", 100), p.get("threshold2", 200)),
        "sobel": lambda img, p: apply_sobel(img, p.get("kernel_size", 3), p.get("ignore_padding", True)),
        "lowpass": lambda img, p: apply_lowpass(img, p.get("kernel_size", 9), p.get("sigma", 3.0)),
        "highpass": lambda img, p: apply_highpass(img, p.get("kernel_size", 9), p.get("sigma", 3.0)),
        "rotate": lambda img, p: apply_rotate(img, p.get("degrees", 90)),
        "crop": lambda img, p: apply_crop(img, p.get("left", 0), p.get("top", 0), p.get("right", 0), p.get("bottom", 0)),
        "collage": lambda img, p: create_collage(img),
        "affine_transform": lambda img, p: apply_affine(img, p.get("translate_x", 0), p.get("translate_y", 0), p.get("scale", 1.0), p.get("shear_x", 0.0), p.get("shear_y", 0.0), p.get("angle", 0.0)),
        "add_text": lambda img, p: add_text(img, p.get("text", "Text"), p.get("x", 10), p.get("y", 10), p.get("font_size", 48)),
        "draw_black": lambda img, p: draw_black(img, p.get("left", 0), p.get("top", 0), p.get("right", 10), p.get("bottom", 10)),
        "salt_pepper": lambda img, p: apply_salt_pepper(img, p.get("amount", 10)),
        "auto_enhance": lambda img, p: auto_enhance(img),
        "inpaint": lambda img, p: apply_inpainting(
            img,
            p.get("left", 0),
            p.get("top", 0),
            p.get("right", 0),
            p.get("bottom", 0),
            p.get("radius", 3),
            p.get("method", "telea"),
            bool(p.get("refine_with_grabcut", False)),
        ),
    }

    handler = operations.get(operation_id)
    if handler is not None:
        return handler(image, params)
    if operation_id == "metrics":
        raise HTTPException(status_code=400, detail="Metrics require an original and processed image")
    raise HTTPException(status_code=400, detail=f"Unknown operation: {operation_id}")


@app.get("/api/labs")
async def api_labs():
    return {"labs": LABS}


@app.get("/api/health")
async def api_health():
    return {"status": "ok"}


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)):
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the 25 MB limit")
    image = _decode_upload(data)
    image_id = _store_image(image, file.filename or "image.png")
    arr = np.array(image)
    return {
        "image_id": image_id,
        "filename": file.filename or "image.png",
        "rows": image.height,
        "columns": image.width,
        "channels": 1 if arr.ndim == 2 else arr.shape[2],
        "dtype": str(arr.dtype),
        "total_pixels": image.width * image.height,
        "content_type": file.content_type,
    }


@app.get("/api/image/{image_id}")
async def api_image_info(image_id: str):
    image, filename = _get_image(image_id)
    arr = np.array(image)
    return {
        "image_id": image_id,
        "filename": filename,
        "rows": image.height,
        "columns": image.width,
        "channels": 1 if arr.ndim == 2 else arr.shape[2],
        "dtype": str(arr.dtype),
        "total_pixels": image.width * image.height,
    }


@app.post("/api/compare")
async def api_compare(source_image_id: str = Form(...), result_image_id: str = Form(...)):
    source, _ = _get_image(source_image_id)
    result, _ = _get_image(result_image_id)
    dimensions_match = source.size == result.size
    metrics = None

    if dimensions_match:
        source_pixels = np.asarray(source, dtype=np.float64)
        result_pixels = np.asarray(result, dtype=np.float64)
        error = mse(source_pixels, result_pixels)
        identical = bool(error == 0)
        metrics = {
            "mse": error,
            "rmse": math.sqrt(error),
            "psnr": None if identical else 10 * math.log10((255.0 ** 2) / error),
            "identical": identical,
        }

    return {
        "source": {"image_id": source_image_id, "width": source.width, "height": source.height},
        "result": {"image_id": result_image_id, "width": result.width, "height": result.height},
        "dimensions_match": dimensions_match,
        "metrics": metrics,
    }


@app.post("/api/process/{lab_id}/{operation_id}")
async def api_process(
    lab_id: str,
    operation_id: str,
    image_id: str = Form(...),
    params: str = Form("{}"),
    analysis: bool = False,
):
    if lab_id not in LABS or operation_id not in LABS[lab_id]["operations"]:
        raise HTTPException(status_code=404, detail="Unknown lab or operation")
    try:
        parsed_params = json.loads(params)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON parameters")
    if not isinstance(parsed_params, dict):
        raise HTTPException(status_code=400, detail="Parameters must be a JSON object")

    image, filename = _get_image(image_id)
    if operation_id in ADVANCED_OPERATION_IDS:
        try:
            result, numerical_results, visualizations = process_advanced(
                image,
                operation_id,
                parsed_params,
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except cv2.error as error:
            raise HTTPException(status_code=400, detail=f"Image processing failed: {error}") from error
        new_id = _store_image(result, filename)
        if analysis:
            return JSONResponse({
                "status": "ok",
                "operation": operation_id,
                "parameters": parsed_params,
                "image_id": new_id,
                "result": {
                    "media_type": "image/png",
                    "image_base64": base64.b64encode(_encode_image(result)).decode("ascii"),
                    "width": result.width,
                    "height": result.height,
                },
                "results": numerical_results,
                "visualizations": visualization_payload(visualizations),
            })
        scalar_results = {
            key: value
            for key, value in numerical_results.items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
        metadata = {
            "operation": operation_id,
            "parameters": parsed_params,
            "results": scalar_results,
        }
        return Response(
            content=_encode_image(result),
            media_type="image/png",
            headers={
                "X-Metadata": json.dumps(metadata, allow_nan=False),
                "X-Image-ID": new_id,
            },
        )
    if operation_id == "metrics":
        o = np.array(image, dtype=np.float64)
        value = psnr(o, o)
        rm = rmse(o, o)
        metadata = {"metrics": {"psnr": value, "rmse": rm}}
        png = _encode_image(image)
        return Response(
            content=png,
            media_type="image/png",
            headers={"X-Metadata": json.dumps(metadata), "X-Image-ID": image_id},
        )

    try:
        result = _process_image(image, operation_id, parsed_params)
    except HTTPException:
        raise
    except (TypeError, ValueError, OverflowError, cv2.error) as error:
        raise HTTPException(status_code=400, detail=f"Invalid parameters or processing input: {error}") from error
    new_id = _store_image(result, filename)
    png = _encode_image(result)
    metadata = {"operation": operation_id, "lab": lab_id, "parameters": parsed_params}
    return Response(
        content=png,
        media_type="image/png",
        headers={"X-Metadata": json.dumps(metadata), "X-Image-ID": new_id},
    )


_project_root = Path(__file__).resolve().parent.parent
_frontend_dir = _project_root / "frontend"
if _frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(_frontend_dir), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))