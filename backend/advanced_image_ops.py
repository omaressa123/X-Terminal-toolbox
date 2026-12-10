"""Reusable implementations for the image-processing lecture operations."""

from collections import deque
from io import BytesIO
import heapq
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw


MAX_FREQUENCY_PIXELS = 6_000_000
MAX_COMPRESSION_PIXELS = 4_000_000

LAPLACIAN_3X3 = np.array(
    [[1, 1, 1], [1, -8, 1], [1, 1, 1]],
    dtype=np.float64,
)
SOBEL_KERNELS = {
    "sobel_gx": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64),
    "sobel_gy": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64),
    "sobel_gd": np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], dtype=np.float64),
}

ADVANCED_OPERATION_IDS = {
    "laplacian",
    "sobel",
    "sobel_gx",
    "sobel_gy",
    "sobel_gd",
    "normalize",
    "frequency_lowpass",
    "threshold_segment",
    "threshold_iterative",
    "edge_segment",
    "region_grow",
    "minimum",
    "maximum",
    "morph_erosion",
    "morph_dilation",
    "morph_gradient",
    "morph_opening",
    "morph_closing",
    "compress_huffman",
}


def _integer(value, name, minimum, maximum):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be an integer") from error
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"{name} must be an integer")
    result = int(numeric)
    if result < minimum or result > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return result


def _number(value, name, minimum, maximum, *, minimum_inclusive=True):
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if (result < minimum if minimum_inclusive else result <= minimum) or result > maximum:
        relation = "at least" if minimum_inclusive else "greater than"
        raise ValueError(f"{name} must be {relation} {minimum} and at most {maximum}")
    return result


def _as_rgb(image):
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _gray(image):
    return cv2.cvtColor(_as_rgb(image), cv2.COLOR_RGB2GRAY)


def _pil_gray(pixels):
    return Image.fromarray(np.asarray(pixels, dtype=np.uint8), mode="L").convert("RGB")


def _pil_rgb(pixels):
    return Image.fromarray(np.asarray(pixels, dtype=np.uint8), mode="RGB")


def _normalize(pixels):
    values = np.asarray(pixels, dtype=np.float64)
    finite = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    low = float(np.min(finite))
    high = float(np.max(finite))
    if high <= low:
        return np.zeros(finite.shape, dtype=np.uint8), low, high
    scaled = (finite - low) * (255.0 / (high - low))
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8), low, high


def _encode_png(image, max_dimension=None):
    if max_dimension and max(image.size) > max_dimension:
        scale = max_dimension / max(image.size)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def _visualization(name, label, image):
    return {
        "name": name,
        "label": label,
        "image": image,
    }


def _bool_param(params, name, default):
    value = params.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _spatial(image, operation_id, params):
    gray = _gray(image)
    height, width = gray.shape

    if operation_id == "sobel":
        size = _integer(params.get("kernel_size", 3), "kernel_size", 1, 31)
        if size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        ignore_padding = _bool_param(params, "ignore_padding", True)
        border_type = cv2.BORDER_CONSTANT if ignore_padding else cv2.BORDER_REFLECT_101
        gray_float = gray.astype(np.float64)
        gx = cv2.Sobel(gray_float, cv2.CV_64F, 1, 0, ksize=size, borderType=border_type)
        gy = cv2.Sobel(gray_float, cv2.CV_64F, 0, 1, ksize=size, borderType=border_type)
        magnitude = np.hypot(gx, gy)
        radius = max(1, size // 2)
        if height > radius * 2 and width > radius * 2:
            valid = np.s_[radius:height - radius, radius:width - radius]
            gx_visual, gx_min, gx_max = _normalize(gx[valid])
            gy_visual, gy_min, gy_max = _normalize(gy[valid])
            result, mag_min, mag_max = _normalize(magnitude[valid])
            if not ignore_padding:
                gx_visual, gx_min, gx_max = _normalize(gx)
                gy_visual, gy_min, gy_max = _normalize(gy)
                result, mag_min, mag_max = _normalize(magnitude)
        else:
            gx_visual = gy_visual = result = gray.copy()
            gx_min = gx_max = gy_min = gy_max = mag_min = mag_max = 0.0
        output = gray.copy()
        if not (height <= radius * 2 or width <= radius * 2):
            output[valid] = result if ignore_padding else result[valid]
        result_image = _pil_gray(output)
        details = {
            "kernel_size": size,
            "magnitude": "sqrt(Gx^2 + Gy^2)",
            "gx_range": [gx_min, gx_max],
            "gy_range": [gy_min, gy_max],
            "magnitude_range": [mag_min, mag_max],
            "border_policy": "preserve original pixels" if ignore_padding else "reflect",
        }
        visualizations = [
            {"name": "sobel_gx", "label": "Sobel horizontal response (Gx)", "image": _pil_gray(gx_visual)},
            {"name": "sobel_gy", "label": "Sobel vertical response (Gy)", "image": _pil_gray(gy_visual)},
            {"name": "sobel_magnitude", "label": "Combined Sobel magnitude", "image": result_image},
        ]
        return result_image, details, visualizations

    if operation_id == "normalize":
        normalized, low, high = _normalize(gray)
        return _pil_gray(normalized), {
            "minimum_input": low,
            "maximum_input": high,
            "output_range": [0, 255],
            "constant_image_output": 0,
        }, []

    ignore_padding = _bool_param(params, "ignore_padding", True)
    if operation_id == "laplacian":
        kernel_size = _integer(params.get("kernel_size", 3), "kernel_size", 1, 3)
        if kernel_size not in (1, 3):
            raise ValueError("Laplacian kernel_size must be 1 or 3")
        kernel = (
            np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
            if kernel_size == 1
            else LAPLACIAN_3X3
        )
    elif operation_id in SOBEL_KERNELS:
        kernel = SOBEL_KERNELS[operation_id]
    elif operation_id == "highpass_spatial":
        size = _integer(params.get("kernel_size", 9), "kernel_size", 3, 31)
        if size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        sigma = _number(params.get("sigma", 3.0), "sigma", 0.0, 30.0, minimum_inclusive=False)
        blurred = cv2.GaussianBlur(gray, (size, size), sigma)
        response = gray.astype(np.float64) - blurred.astype(np.float64)
        output, low, high = _normalize(response)
        return _pil_gray(output), {
            "minimum_response": low,
            "maximum_response": high,
            "normalization": "min-max to [0, 255]",
        }, []
    else:
        raise ValueError(f"Unknown spatial operation: {operation_id}")

    response = cv2.filter2D(
        gray.astype(np.float64),
        cv2.CV_64F,
        kernel,
        borderType=cv2.BORDER_REFLECT_101 if not ignore_padding else cv2.BORDER_CONSTANT,
    )
    radius = kernel.shape[0] // 2
    valid = response[radius:height - radius, radius:width - radius] if height > radius * 2 and width > radius * 2 else response[0:0, 0:0]
    if operation_id == "laplacian":
        response = np.abs(response)
        valid = np.abs(valid)
    output = gray.copy()
    if valid.size:
        normalized, low, high = _normalize(valid)
        if ignore_padding:
            output[radius:height - radius, radius:width - radius] = normalized
        else:
            output, low, high = _normalize(response)
    else:
        low = high = 0.0
    metadata = {
        "kernel": kernel.astype(int).tolist(),
        "kernel_sum": float(kernel.sum()),
        "minimum_response": low,
        "maximum_response": high,
        "normalization": "min-max to [0, 255]",
        "border_policy": "preserve original pixels" if ignore_padding else "reflect",
    }
    return _pil_gray(output), metadata, []


def _frequency_lowpass(image, params):
    gray = _gray(image).astype(np.float32) / 255.0
    height, width = gray.shape
    padded_height = cv2.getOptimalDFTSize(height)
    padded_width = cv2.getOptimalDFTSize(width)
    if padded_height * padded_width > MAX_FREQUENCY_PIXELS:
        raise ValueError("Image is too large for frequency-domain visualization; reduce it to at most 6 million padded pixels")
    maximum_cutoff = max(4096.0, math.hypot(padded_height // 2, padded_width // 2))
    cutoff = _number(params.get("cutoff", 30.0), "cutoff", 0.0, maximum_cutoff, minimum_inclusive=False)
    padded = np.zeros((padded_height, padded_width), dtype=np.float32)
    padded[:height, :width] = gray
    complex_input = cv2.merge([padded, np.zeros_like(padded)])
    spectrum = cv2.dft(complex_input, flags=cv2.DFT_COMPLEX_OUTPUT)
    unshifted_magnitude = cv2.magnitude(spectrum[:, :, 0], spectrum[:, :, 1])
    shifted = np.fft.fftshift(spectrum, axes=(0, 1))
    shifted_magnitude = cv2.magnitude(shifted[:, :, 0], shifted[:, :, 1])
    log_unshifted, _, _ = _normalize(np.log1p(unshifted_magnitude))
    log_shifted, _, _ = _normalize(np.log1p(shifted_magnitude))

    center_y, center_x = padded_height // 2, padded_width // 2
    y, x = np.ogrid[:padded_height, :padded_width]
    distance = np.sqrt((y - center_y) ** 2 + (x - center_x) ** 2)
    mask = (distance <= cutoff).astype(np.float32)
    filtered_shifted = shifted * mask[:, :, None]
    filtered_magnitude = cv2.magnitude(filtered_shifted[:, :, 0], filtered_shifted[:, :, 1])
    log_filtered, _, _ = _normalize(np.log1p(filtered_magnitude))
    unshifted_filtered = np.fft.ifftshift(filtered_shifted, axes=(0, 1)).astype(np.float32)
    inverse = cv2.idft(
        unshifted_filtered,
        flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT,
    )
    magnitude = cv2.magnitude(inverse, np.zeros_like(inverse))
    cropped = magnitude[:height, :width]
    result, minimum, maximum = _normalize(cropped)

    visualizations = [
        _visualization("dft_unshifted", "DFT magnitude · unshifted", _pil_gray(log_unshifted)),
        _visualization("dft_shifted", "DFT magnitude · shifted", _pil_gray(log_shifted)),
        _visualization("ideal_low_pass_mask", "Ideal low-pass filter mask", _pil_gray(mask * 255)),
        _visualization("filtered_spectrum", "Filtered frequency spectrum", _pil_gray(log_filtered)),
        _visualization("idft_magnitude", "IDFT magnitude · normalized output", _pil_gray(result)),
    ]
    return _pil_gray(result), {
        "cutoff_frequency": cutoff,
        "filter": "ideal circular low-pass",
        "normalization": "input [0, 1]; IDFT min-max [0, 255]",
        "original_size": [width, height],
        "optimal_dft_size": [padded_width, padded_height],
        "padding": {"right": padded_width - width, "bottom": padded_height - height},
        "idft_magnitude_range": [minimum, maximum],
    }, visualizations


def _threshold_segment(image, params):
    gray = _gray(image)
    threshold = _number(params.get("threshold", 127), "threshold", 0, 255)
    mask = np.where(gray > threshold, 255, 0).astype(np.uint8)
    return _pil_gray(mask), {
        "threshold": threshold,
        "rule": "foreground = intensity > threshold; background = intensity <= threshold",
        "foreground_pixels": int(np.count_nonzero(mask)),
    }, [{"name": "segmentation_mask", "label": "Threshold segmentation mask", "image": _pil_gray(mask)}]


def _iterative_threshold(image, params):
    gray = _gray(image).astype(np.float64)
    threshold = _number(params.get("initial_threshold", float(gray.mean())), "initial_threshold", 0, 255)
    tolerance = _number(params.get("tolerance", 0.5), "tolerance", 0, 10)
    max_iterations = _integer(params.get("max_iterations", 100), "max_iterations", 1, 500)
    history = [threshold]
    for _ in range(max_iterations):
        high = gray[gray > threshold]
        low = gray[gray <= threshold]
        if high.size == 0 or low.size == 0:
            break
        updated = (float(high.mean()) + float(low.mean())) / 2.0
        history.append(updated)
        if abs(updated - threshold) <= tolerance:
            threshold = updated
            break
        threshold = updated
    mask = np.where(gray > threshold, 255, 0).astype(np.uint8)
    return _pil_gray(mask), {
        "threshold": threshold,
        "initial_threshold": history[0],
        "iterations": len(history) - 1,
        "threshold_history": history,
        "stopping_tolerance": tolerance,
        "foreground_pixels": int(np.count_nonzero(mask)),
    }, [{"name": "segmentation_mask", "label": "Iterative threshold segmentation mask", "image": _pil_gray(mask)}]


def _edge_segment(image, params):
    gray = _gray(image)
    sigma = _number(params.get("sigma", 1.0), "sigma", 0.0, 20.0, minimum_inclusive=False)
    threshold = _number(params.get("threshold", 30), "threshold", 0, 255)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
    laplacian = np.abs(cv2.Laplacian(blurred, cv2.CV_64F, ksize=3))
    normalized, low, high = _normalize(laplacian)
    mask = np.where(normalized > threshold, 255, 0).astype(np.uint8)
    return _pil_gray(mask), {
        "method": "Laplacian of Gaussian",
        "sigma": sigma,
        "threshold": threshold,
        "laplacian_range": [low, high],
        "edge_pixels": int(np.count_nonzero(mask)),
    }, [
        {"name": "log_response", "label": "Normalized LoG response", "image": _pil_gray(normalized)},
        {"name": "edge_mask", "label": "Edge segmentation mask", "image": _pil_gray(mask)},
    ]


def _region_grow(image, params):
    gray = _gray(image)
    height, width = gray.shape
    seed_x = _integer(params.get("seed_x", width // 2), "seed_x", 0, width - 1)
    seed_y = _integer(params.get("seed_y", height // 2), "seed_y", 0, height - 1)
    threshold = _number(params.get("similarity_threshold", 5), "similarity_threshold", 0, 255)
    mode = params.get("similarity_mode", "region_mean")
    if mode not in ("seed", "region_mean"):
        raise ValueError("similarity_mode must be 'seed' or 'region_mean'")

    seed_value = float(gray[seed_y, seed_x])
    visited = np.zeros((height, width), dtype=bool)
    mask = np.zeros((height, width), dtype=np.uint8)
    queue = deque([(seed_y, seed_x)])
    visited[seed_y, seed_x] = True
    members = []
    region_sum = 0.0
    while queue:
        y, x = queue.popleft()
        reference = seed_value if mode == "seed" else region_sum / len(members) if members else seed_value
        value = float(gray[y, x])
        if abs(value - reference) > threshold:
            continue
        mask[y, x] = 255
        members.append(value)
        region_sum += value
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < height and 0 <= nx < width and not visited[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))

    return _pil_gray(mask), {
        "seed": {"x": seed_x, "y": seed_y, "intensity": seed_value},
        "connectivity": 4,
        "similarity_mode": mode,
        "similarity_threshold": threshold,
        "region_pixels": len(members),
        "region_mean": float(region_sum / len(members)) if members else None,
    }, [{"name": "region_mask", "label": "4-connected region-growing mask", "image": _pil_gray(mask)}]


def _order_statistics(image, operation_id, params):
    size = _integer(params.get("kernel_size", params.get("size", 3)), "kernel_size", 3, 31)
    if size % 2 == 0:
        raise ValueError("kernel_size must be odd")
    ignore_padding = _bool_param(params, "ignore_padding", True)
    pixels = _as_rgb(image)
    radius = size // 2
    output = pixels.copy()
    height, width = pixels.shape[:2]

    if ignore_padding:
        if height > 2 * radius and width > 2 * radius:
            for y in range(radius, height - radius):
                neighborhoods = np.lib.stride_tricks.sliding_window_view(
                    pixels[y - radius:y + radius + 1],
                    (size, size),
                    axis=(0, 1),
                )
                neighborhoods = neighborhoods[0]
                if operation_id == "median":
                    values = np.median(neighborhoods, axis=(-2, -1))
                elif operation_id == "minimum":
                    values = np.min(neighborhoods, axis=(-2, -1))
                else:
                    values = np.max(neighborhoods, axis=(-2, -1))
                output[y, radius:width - radius] = values.astype(np.uint8)
    elif operation_id == "median":
        output = cv2.medianBlur(pixels, size)
    else:
        kernel = np.ones((size, size), dtype=np.uint8)
        if operation_id == "minimum":
            output = cv2.erode(pixels, kernel)
        else:
            output = cv2.dilate(pixels, kernel)

    return _pil_rgb(output), {
        "filter": operation_id,
        "kernel_size": size,
        "border_policy": "preserve original border pixels" if ignore_padding else "OpenCV reflected/default border",
    }, []


def _morphology(image, operation_id, params):
    size = _integer(params.get("structuring_element_size", 3), "structuring_element_size", 1, 31)
    if size % 2 == 0:
        raise ValueError("structuring_element_size must be odd")
    iterations = _integer(params.get("iterations", 1), "iterations", 1, 10)
    threshold = _number(params.get("threshold", 127), "threshold", 0, 255)
    shape = params.get("shape", "square")
    if shape not in ("square", "cross", "ellipse"):
        raise ValueError("shape must be 'square', 'cross', or 'ellipse'")
    shape_code = {
        "square": cv2.MORPH_RECT,
        "cross": cv2.MORPH_CROSS,
        "ellipse": cv2.MORPH_ELLIPSE,
    }[shape]
    element = cv2.getStructuringElement(shape_code, (size, size))
    binary = np.where(_gray(image) > threshold, 255, 0).astype(np.uint8)
    if operation_id == "morph_erosion":
        result = cv2.erode(binary, element, iterations=iterations)
    elif operation_id == "morph_dilation":
        result = cv2.dilate(binary, element, iterations=iterations)
    elif operation_id == "morph_gradient":
        dilated = cv2.dilate(binary, element, iterations=iterations)
        eroded = cv2.erode(binary, element, iterations=iterations)
        result = cv2.subtract(dilated, eroded)
    elif operation_id == "morph_opening":
        result = cv2.morphologyEx(binary, cv2.MORPH_OPEN, element, iterations=iterations)
    elif operation_id == "morph_closing":
        result = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, element, iterations=iterations)
    else:
        raise ValueError(f"Unknown morphology operation: {operation_id}")

    result_image = _pil_gray(result)
    return result_image, {
        "operation": operation_id.removeprefix("morph_"),
        "structuring_element": element.tolist(),
        "shape": shape,
        "size": size,
        "iterations": iterations,
        "threshold": threshold,
        "foreground_pixels": int(np.count_nonzero(result)),
    }, [
        {"name": "binary_input", "label": "Thresholded binary input", "image": _pil_gray(binary)},
        {"name": "morphology_result", "label": "Morphology result", "image": result_image},
    ]


def _huffman_codes(counts):
    heap = []
    serial = 0
    for symbol, count in enumerate(counts):
        if count:
            heapq.heappush(heap, (int(count), symbol, serial, ("leaf", symbol)))
            serial += 1
    if not heap:
        raise ValueError("Cannot encode an empty image")
    while len(heap) > 1:
        weight_a, min_a, _, node_a = heapq.heappop(heap)
        weight_b, min_b, _, node_b = heapq.heappop(heap)
        parent = ("branch", node_a, node_b)
        heapq.heappush(heap, (weight_a + weight_b, min(min_a, min_b), serial, parent))
        serial += 1
    root = heap[0][3]
    codes = {}

    def visit(node, prefix):
        if node[0] == "leaf":
            codes[node[1]] = prefix or "0"
            return
        visit(node[1], prefix + "0")
        visit(node[2], prefix + "1")

    visit(root, "")
    return codes, root


def _huffman_encode(symbols, codes):
    packed = bytearray()
    tail = ""
    bit_count = 0
    code_strings = [None] * 256
    for symbol, code in codes.items():
        code_strings[symbol] = code
    chunk_size = 65_536
    flat = np.asarray(symbols, dtype=np.uint8).reshape(-1)
    for start in range(0, flat.size, chunk_size):
        text = tail + "".join(code_strings[int(value)] for value in flat[start:start + chunk_size])
        complete_bits = (len(text) // 8) * 8
        if complete_bits:
            packed.extend(int(text[:complete_bits], 2).to_bytes(complete_bits // 8, "big"))
        tail = text[complete_bits:]
        bit_count += len(text) - (len(text[complete_bits:]) if start + chunk_size < flat.size else 0)
    if tail:
        packed.append(int(tail.ljust(8, "0"), 2))
    code_lengths = np.zeros(256, dtype=np.uint16)
    for symbol, code in enumerate(code_strings):
        if code is not None:
            code_lengths[symbol] = len(code)
    bit_count = int(np.sum(code_lengths[flat], dtype=np.uint64))
    return bytes(packed), bit_count


def _huffman_decode(payload, bit_count, codes, root, symbol_count):
    lookup_bits = 12
    lookup_size = 1 << lookup_bits
    lookup = [None] * lookup_size
    for symbol, code in codes.items():
        if len(code) > lookup_bits:
            continue
        prefix = int(code, 2)
        suffix_bits = lookup_bits - len(code)
        first = prefix << suffix_bits
        for value in range(first, first + (1 << suffix_bits)):
            lookup[value] = (symbol, len(code))

    stream = int.from_bytes(payload, "big")
    total_padded_bits = len(payload) * 8
    position = 0
    decoded = []
    mask = lookup_size - 1
    while position < bit_count:
        remaining = bit_count - position
        if remaining >= lookup_bits:
            prefix = (stream >> (total_padded_bits - position - lookup_bits)) & mask
            entry = lookup[prefix]
            if entry is not None:
                symbol, length = entry
                decoded.append(symbol)
                position += length
                continue
        node = root
        while node[0] != "leaf":
            if position >= bit_count:
                raise ValueError("Corrupt Huffman bitstream")
            bit = (stream >> (total_padded_bits - position - 1)) & 1
            position += 1
            node = node[2] if bit else node[1]
        decoded.append(node[1])
    if len(decoded) != symbol_count:
        raise ValueError("Huffman decoder produced an unexpected symbol count")
    return np.asarray(decoded, dtype=np.uint8)


def _histogram_visual(counts):
    width, height = 512, 220
    image = Image.new("RGB", (width, height), (8, 18, 19))
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = 28, 12, width - 12, height - 25
    draw.line((left, bottom, right, bottom), fill=(0, 255, 136), width=1)
    max_count = max(1, int(np.max(counts)))
    for value, count in enumerate(counts):
        x0 = left + round(value * (right - left) / 256)
        x1 = left + round((value + 1) * (right - left) / 256)
        y = bottom - round(int(count) * (bottom - top) / max_count)
        if count:
            draw.rectangle((x0, y, max(x0, x1 - 1), bottom), fill=(0, 255, 136))
    return image


def _compress_huffman(image, params):
    pixels = _as_rgb(image)
    height, width = pixels.shape[:2]
    if height * width > MAX_COMPRESSION_PIXELS:
        raise ValueError("Image is too large for Huffman encoding; reduce it to at most 4 million pixels")
    mode = params.get("mode", "lossless")
    if mode not in ("lossless", "lossy"):
        raise ValueError("mode must be 'lossless' or 'lossy'")
    step = _integer(params.get("quantization_step", 16), "quantization_step", 1, 255)
    if mode == "lossless":
        step = 1
        coded_pixels = pixels
    else:
        coded_pixels = np.clip(
            np.rint(pixels.astype(np.float64) / step) * step,
            0,
            255,
        ).astype(np.uint8)

    symbols = coded_pixels.reshape(-1)
    counts = np.bincount(symbols, minlength=256)
    codes, root = _huffman_codes(counts)
    payload, bit_count = _huffman_encode(symbols, codes)
    decoded = _huffman_decode(payload, bit_count, codes, root, symbols.size)
    reconstructed = decoded.reshape(pixels.shape)

    error = pixels.astype(np.float64) - reconstructed.astype(np.float64)
    mse = float(np.mean(error ** 2))
    rmse = math.sqrt(mse)
    psnr = None if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)
    codebook = {str(symbol): codes[symbol] for symbol in sorted(codes)}
    codebook_bytes = len(json.dumps(codebook, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    header = {
        "width": width,
        "height": height,
        "channels": 3,
        "mode": mode,
        "quantization_step": step,
        "bit_count": bit_count,
        "codebook": codebook,
    }
    header_bytes = len(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    compressed_size = len(payload) + header_bytes
    raw_size = int(pixels.nbytes)
    compression_ratio = raw_size / compressed_size if compressed_size else 0.0
    histogram = [
        {
            "value": int(symbol),
            "count": int(counts[symbol]),
            "probability": float(counts[symbol] / symbols.size),
            "code": codes[symbol],
        }
        for symbol in np.flatnonzero(counts)
    ]
    reconstructed_image = _pil_rgb(reconstructed)
    results = {
        "mode": mode,
        "quantization_step": step,
        "compression_ratio": compression_ratio,
        "raw_size_bytes": raw_size,
        "compressed_size_bytes": compressed_size,
        "encoded_stream_bytes": len(payload),
        "encoded_bits": bit_count,
        "codebook_size_bytes": codebook_bytes,
        "mse": mse,
        "rmse": rmse,
        "psnr_db": psnr,
        "psnr_infinite": mse == 0,
        "histogram": histogram,
        "huffman_codes": codebook,
    }
    visualizations = [
        {"name": "compression_histogram", "label": "Input byte histogram", "image": _histogram_visual(counts)},
        {"name": "reconstructed_image", "label": "Decoded reconstruction", "image": reconstructed_image},
    ]
    if mode == "lossy":
        visualizations.append({
            "name": "quantized_image",
            "label": "Lossy quantized image before Huffman coding",
            "image": _pil_rgb(coded_pixels),
        })
    return reconstructed_image, results, visualizations


def process_advanced(image, operation_id, params):
    """Run an advanced operation and return (image, numerical results, visualizations)."""
    params = params or {}
    if not isinstance(params, dict):
        raise ValueError("Parameters must be a JSON object")
    if operation_id in {"laplacian", "sobel", "sobel_gx", "sobel_gy", "sobel_gd", "normalize", "highpass_spatial"}:
        return _spatial(image, operation_id, params)
    if operation_id == "frequency_lowpass":
        return _frequency_lowpass(image, params)
    if operation_id == "threshold_segment":
        return _threshold_segment(image, params)
    if operation_id == "threshold_iterative":
        return _iterative_threshold(image, params)
    if operation_id == "edge_segment":
        return _edge_segment(image, params)
    if operation_id == "region_grow":
        return _region_grow(image, params)
    if operation_id in {"median", "minimum", "maximum"}:
        return _order_statistics(image, operation_id, params)
    if operation_id.startswith("morph_"):
        return _morphology(image, operation_id, params)
    if operation_id == "compress_huffman":
        return _compress_huffman(image, params)
    raise ValueError(f"Unknown advanced operation: {operation_id}")


def visualization_payload(items):
    """Convert visualization images into JSON-safe PNG payloads."""
    import base64

    return [
        {
            "name": item["name"],
            "label": item["label"],
            "media_type": "image/png",
            "image_base64": base64.b64encode(
                _encode_png(item["image"], max_dimension=768)
            ).decode("ascii"),
        }
        for item in items
    ]
