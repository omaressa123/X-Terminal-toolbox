# Function Reference — Backend Python

Complete reference for every function in the backend: `backend/main.py` (54 functions)
and `backend/advanced_image_ops.py` (26 functions, including the nested `visit` helper).
Frontend JavaScript and tests are out of scope.

Line numbers refer to the current source at time of writing.

## Conventions used throughout

| Term | Meaning |
|---|---|
| `image` (main.py ops) | `PIL.Image.Image`, normally mode `RGB`. Most `apply_*` functions return a **new** PIL image and do not mutate the input; `add_text`/`draw_black` explicitly copy first. |
| `image` (advanced ops) | `PIL.Image.Image`; converted internally via `_as_rgb()` / `_gray()` to a NumPy `uint8` array. |
| `params` | Plain `dict` of operation parameters (parsed from the JSON `params` form field by the API). Missing keys fall back to each function's documented default. |
| Return triple | Advanced operations return `(result_image: PIL.Image, results: dict, visualizations: list[dict])`, where each visualization is `{"name": str, "label": str, "image": PIL.Image}` (see `_visualization`). |
| Errors — main.py | Invalid input raises FastAPI `HTTPException` (usually `400`; `404`/`413` where noted). |
| Errors — advanced ops | Invalid input raises `ValueError`; `api_process` converts it to `HTTP 400`. Several helpers also surface `cv2.error`, likewise converted to `400` by `api_process`. |
| Numeric coercion | Most parameters accept ints, floats, or numeric strings — they are passed through `int(...)`/`float(...)`. Booleans are **not** accepted where strict validation exists (`_integer`, `_bool_param`). |

## Module constants

### `backend/main.py:25-26`

| Constant | Value | Meaning |
|---|---|---|
| `MAX_UPLOAD_BYTES` | `25 * 1024 * 1024` (25 MB) | Upload size limit enforced in `_decode_upload` and `api_upload`. |
| `MAX_IMAGE_PIXELS` | `40_000_000` | Maximum decoded pixel count (width × height) accepted on upload. |

### `backend/advanced_image_ops.py:14-15`

| Constant | Value | Meaning |
|---|---|---|
| `MAX_FREQUENCY_PIXELS` | `6_000_000` | Max padded pixel count for `_frequency_lowpass`. |
| `MAX_COMPRESSION_PIXELS` | `4_000_000` | Max pixel count for `_compress_huffman`. |

### `backend/advanced_image_ops.py:17-25,27-47`

| Constant | Meaning |
|---|---|
| `LAPLACIAN_3X3` | Fixed 3×3 Laplacian kernel `[[1,1,1],[1,-8,1],[1,1,1]]` (float64). |
| `SOBEL_KERNELS` | Dict mapping `sobel_gx`/`sobel_gy`/`sobel_gd` to their fixed 3×3 kernels (float64). |
| `ADVANCED_OPERATION_IDS` | Set of 19 operation IDs routed to `process_advanced` by `api_process` (plus internal-only `highpass_spatial` and `median`, which reach the dispatcher via `_process_image` wrappers rather than the API set). |

---

# `backend/main.py`

## Utilities

### `read_image_arabic(path)` — `main.py:30`

Opens an image from a filesystem path (including non-ASCII paths) by reading the bytes
and decoding with OpenCV; falls back to Pillow on failure.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `path` | `str` / path-like | — (required) | File path to open. Read in binary mode, so non-ASCII characters in the path are handled by the OS, not by OpenCV's native loader. |

- **Returns:** `PIL.Image.Image` in mode `RGB`, or `None` if decoding fails (never raises — all exceptions are swallowed by the two `try` blocks).
- **Notes:** The OpenCV path forces color decoding (`IMREAD_COLOR`) and converts BGR→RGB; the fallback force-converts to `RGB` via Pillow.

### `pil_to_cv(img_pil)` — `main.py:48`

Converts a PIL image to an OpenCV array.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `img_pil` | `PIL.Image.Image` | — (required) | Any mode; converted to `RGB` first via `.convert("RGB")` (alpha is dropped/flattened by Pillow semantics). |

- **Returns:** `numpy.ndarray` (`uint8`, H×W×3) in **BGR** channel order (OpenCV convention).

### `cv_to_pil(img_cv)` — `main.py:53`

Inverse of `pil_to_cv`.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `img_cv` | `numpy.ndarray` | — (required) | Assumed BGR-ordered, 3-channel array (as produced by OpenCV calls). |

- **Returns:** `PIL.Image.Image` in mode `RGB`.
- **Notes:** No dtype/shape validation; a non-BGR or single-channel array will raise from `cv2.cvtColor`.

### `mse(a, b)` — `main.py:58`

Mean squared error between two arrays/images.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `a` | array-like / `PIL.Image` | — (required) | First operand; converted to `float64` via `.astype(...)` — must therefore be a NumPy array (or array with `astype`), not a raw PIL image. |
| `b` | array-like | — (required) | Second operand; must broadcast-compatible with `a` (no explicit shape check). |

- **Returns:** `float` (NumPy scalar) — mean of `(a − b)²` over all elements/channels.

### `rmse(a, b)` — `main.py:64`

Root mean squared error: `sqrt(mse(a, b))`.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `a` | array-like | — (required) | Same constraints as `mse`. |
| `b` | array-like | — (required) | Same constraints as `mse`. |

- **Returns:** `float`.

### `psnr(a, b, maxval=255.0)` — `main.py:68`

Peak signal-to-noise ratio in decibels: `10·log10(maxval² / mse)`.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `a` | array-like | — (required) | See `mse`. |
| `b` | array-like | — (required) | See `mse`. |
| `maxval` | `float` | `255.0` | Peak possible pixel value for the data range (255 for 8-bit images). |

- **Returns:** `float('inf')` when the images are identical (MSE = 0); otherwise PSNR in dB.
- **Notes:** Callers comparing images should handle the infinite case (see `api_compare`, which emits `psnr: null` + `identical: true` instead).

### `_odd_kernel(value, minimum=1)` — `main.py:75`

Normalizes a kernel size to an odd integer ≥ `minimum`.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `value` | number | — (required) | Requested kernel size; passed through `int(value)` (truncates floats, accepts numeric strings). |
| `minimum` | `int` | `1` | Lower bound; the result is clamped up to this value before odd-adjustment. |

- **Returns:** `int` — `max(minimum, int(value))`, plus 1 if that is even (so the result may exceed `minimum` by 1 when `minimum` is even).

---

## Color & tone operations (`apply_*`, lab1)

All take a PIL `image` and return a new PIL image in `RGB` (except where noted).

### `apply_grayscale(image)` — `main.py:83`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image; converted to luminance then back to 3-channel `RGB`. |

- **Returns:** grayscale image replicated across R/G/B channels.

### `apply_invert(image)` — `main.py:87`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image; inverted per channel (`255 − v`). |

- **Returns:** inverted `RGB` image.

### `apply_sepia(image)` — `main.py:91`

Applies the classic sepia tone matrix, clipping to `[0, 255]`.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image, converted to `RGB` float64 internally. |

- **Returns:** sepia-toned `RGB` image (`uint8`).

### `apply_brightness(image, factor=1.0)` — `main.py:100`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `factor` | `float` | `1.0` | Brightness multiplier (`PIL.ImageEnhance.Brightness`). `1.0` = unchanged, `0` = black, `>1` = brighter. UI range 0.2–2.5 (`LABS`). No validation in-function. |

- **Returns:** enhanced PIL image (same mode as input).

### `apply_contrast(image, factor=1.0)` — `main.py:104`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `factor` | `float` | `1.0` | Contrast multiplier (`ImageEnhance.Contrast`). `1.0` = unchanged, `0` = flat gray. UI range 0.2–2.5. |

- **Returns:** enhanced PIL image.

### `apply_saturation(image, factor=1.0)` — `main.py:108`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `factor` | `float` | `1.0` | Color saturation multiplier (`ImageEnhance.Color`). `0` = grayscale, `1.0` = unchanged. UI range 0.0–2.0. |

- **Returns:** enhanced PIL image.

### `apply_gamma(image, gamma=1.0)` — `main.py:112`

Gamma correction via a 256-entry lookup table: `out = 255·(in/255)^(1/γ)`.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (LUT applied per band). |
| `gamma` | `float` | `1.0` | Gamma value; must be `> 0`. UI range 0.2–3.0. `γ < 1` brightens, `γ > 1` darkens. |

- **Returns:** gamma-corrected PIL image.
- **Raises:** `HTTPException(400, "Gamma must be greater than zero")` if `gamma <= 0`.

### `apply_log(image, c=1.0)` — `main.py:120`

Logarithmic transformation `s = c·log(1+r)`, implemented as a 256-entry LUT scaled by
`255/log(256)` so that with `c=1` the input range `[0,255]` maps onto `[0,255]`
(dark values are stretched, bright values compressed). Applied per RGB channel.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (converted to `RGB`). |
| `c` | `float` | `1.0` | Log factor (constant multiplier); must be finite and `> 0`. UI range 0.1–5.0. Larger `c` brightens overall (values clip at 255). |

- **Returns:** log-transformed `RGB` PIL image.
- **Raises:** `HTTPException(400)` if `c` is non-numeric, non-finite, or `≤ 0`.

### `apply_dynamic_range(image)` — `main.py:134`

Dynamic-range extraction + contrast stretching: for each channel independently,
the extracted min/max are stretched linearly to `[0, 255]`
(`out = (r − min)·255/(max − min)`). A constant channel maps to 0.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (converted to `RGB`); no tunable parameters. |

- **Returns:** stretched `RGB` PIL image where every non-constant channel spans the full 0–255 range. (Distinct from lab9 `normalize`, which uses one global grayscale min/max.)

### `apply_bit_plane(image, bit_plane=7)` — `main.py:146`

Bit-plane slicing: isolates a single bit of each grayscale pixel; set bits render
as 255, clear bits as 0 (`((pixel >> bit) & 1) · 255`). Plane 0 is the least
significant bit, plane 7 the most significant.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (converted to grayscale `L` first). |
| `bit_plane` | `int` | `7` | Bit index, integer 0–7. Booleans and non-integral floats are rejected. UI range 0–7. |

- **Returns:** binary plane as an `RGB` PIL image (gray replicated to 3 channels).
- **Raises:** `HTTPException(400)` if `bit_plane` is not an integer in `[0, 7]`.

### `apply_gray_level_slicing(image, lower=100, upper=200, mode="with_background")` — `main.py:159`

Gray-level slicing: highlights intensities inside `[lower, upper]` (inclusive),
applied independently per RGB channel. Contrast with threshold segmentation
(lab11), which discards one side entirely.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (converted to `RGB`). |
| `lower` | `int` | `100` | Lower intensity bound (inclusive). |
| `upper` | `int` | `200` | Upper intensity bound (inclusive); must satisfy `0 ≤ lower ≤ upper ≤ 255`. UI range 0–255. |
| `mode` | `str` | `"with_background"` | `"with_background"`: inside → 255, outside → 0. `"without_background"`: inside → 255, outside → original value. Any other value is an error. |

- **Returns:** sliced `RGB` PIL image.
- **Raises:** `HTTPException(400)` for non-integer bounds, `lower > upper`, out-of-range bounds, or an unknown `mode`.

### `apply_histogram(image)` — `main.py:180`

Histogram display: renders a 512×220 chart of the image's **grayscale** histogram
(256 bins, heights scaled to the maximum bin count) on a dark background with green
bars, mirroring `_histogram_visual` in `advanced_image_ops.py`.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (converted to `L` for counting); no tunable parameters. |

- **Returns:** chart `PIL.Image` in `RGB`, fixed size 512×220 (the result image *is* the histogram, unlike histogram equalization which transforms the pixels).

### `apply_clahe(image, clip_limit=2.0, tile_size=8)` — `main.py:199`

Contrast-limited adaptive histogram equalization on the L channel of LAB (a/b untouched).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `clip_limit` | `float` | `2.0` | CLAHE clip limit (`cv2.createCLAHE(clipLimit=...)`). UI range 0.1–10.0. |
| `tile_size` | `int` | `8` | Tile grid is `tile_size × tile_size`, clamped to `≥ 1` via `max(1, int(tile_size))`. UI range 2–64. |

- **Returns:** CLAHE-enhanced `RGB` PIL image.

### `apply_hist_eq(image)` — `main.py:130`

Global histogram equalization on the Y channel of YUV (chrominance untouched).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |

- **Returns:** equalized `RGB` PIL image.

---

## Detail & noise operations (lab2)

### `apply_sharpen(image)` — `main.py:137`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image; Pillow's fixed `ImageFilter.SHARPEN` kernel is applied. |

- **Returns:** sharpened PIL image (same mode).

### `apply_unsharp(image, radius=2.0, percent=150, threshold=3)` — `main.py:141`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `radius` | `float` | `2.0` | Gaussian radius of the blurred copy (`ImageFilter.UnsharpMask`). UI range 0.1–20.0. |
| `percent` | `int` | `150` | Strength of the sharpening added back, in percent (100 = neutral). UI range 1–500. |
| `threshold` | `int` | `3` | Minimum brightness difference for sharpening to apply; higher = fewer artifacts. UI range 0–255. |

- **Returns:** unsharp-masked PIL image. Parameters are coerced with `float()`/`int()`.

### `apply_gaussian(image, radius=2.0)` — `main.py:151`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `radius` | `float` | `2.0` | Gaussian blur radius (`ImageFilter.GaussianBlur`). UI range 0.1–30.0. `0`/negative behavior is Pillow's. |

- **Returns:** blurred PIL image.

### `apply_median(image, size=3, ignore_padding=True)` — `main.py:155`

Median filter, implemented by delegating to `process_advanced(image, "median", …)`
and discarding its results/visualizations.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (processed per RGB channel). |
| `size` | `int` | `3` | Kernel size; validated downstream by `_order_statistics` (odd, 3–31). Also accepted under the alias key `kernel_size` downstream. |
| `ignore_padding` | `bool` | `True` | `True` = border pixels with incomplete neighborhoods keep their original values; `False` = OpenCV `medianBlur` with default border handling. |

- **Returns:** median-filtered `RGB` PIL image.
- **Raises:** `ValueError` from `_order_statistics` for an invalid `size` (converted to HTTP 400 by `api_process`).

### `apply_bilateral(image, diameter=9, sigma_color=75.0, sigma_space=75.0)` — `main.py:164`

Edge-preserving bilateral filter (`cv2.bilateralFilter`).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `diameter` | `int` | `9` | Neighborhood diameter in pixels. UI range 1–31. |
| `sigma_color` | `float` | `75.0` | Color-space sigma: larger values blur across wider color differences. UI range 1–250. |
| `sigma_space` | `float` | `75.0` | Coordinate-space sigma: larger values mix more distant pixels. UI range 1–250. |

- **Returns:** filtered `RGB` PIL image.

### `apply_denoise(image, h=10.0, h_color=10.0)` — `main.py:175`

Fast non-local-means color denoising (`cv2.fastNlMeansDenoisingColored`) with fixed
template window 7 and search window 21.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `h` | `float` | `10.0` | Luma denoising strength: higher = more smoothing (and more detail loss). UI range 1–50. |
| `h_color` | `float` | `10.0` | Chroma denoising strength; same trade-off. UI range 1–50. |

- **Returns:** denoised `RGB` PIL image.

### `apply_deblur(image, blur_sigma=2.0, regularization=0.01)` — `main.py:188`

Wiener deconvolution in the Fourier domain: assumes a Gaussian blur of standard
deviation `blur_sigma`, applies `conj(H) / (|H|² + regularization)`, crops the
reflect-padding back off, and clips to `[0, 255]`.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Blurred source image (same dimensions in/out). |
| `blur_sigma` | `float` | `2.0` | Assumed Gaussian blur σ of the degradation. Must be finite, `0 < σ ≤ 20`. UI range 0.1–20. |
| `regularization` | `float` | `0.01` | Wiener regularization (noise-to-signal term): larger = smoother/safer result, more residual blur. Must be finite, `0 < reg ≤ 1`. UI range 0.001–1. |

- **Returns:** deblurred `RGB` PIL image, same size as input.
- **Raises:** `HTTPException(400)` if either parameter is non-numeric (`"Blur parameters must be numbers"`), or out of range as above.

### `apply_smoothing(image, kernel_size=5)` — `main.py:221`

Box (averaging) blur via `cv2.filter2D` with a normalized all-ones kernel.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `kernel_size` | `int` | `5` | Normalized through `_odd_kernel(kernel_size, 1)` (odd, ≥1). UI range 1–31, step 2. |

- **Returns:** smoothed `RGB` PIL image.

### `apply_emboss(image)` — `main.py:229`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image; Pillow's fixed `ImageFilter.EMBOSS` kernel is applied. |

- **Returns:** embossed PIL image (same mode).

---

## Edge & frequency operations (lab3)

### `apply_canny(image, threshold1=100, threshold2=200)` — `main.py:233`

Canny edge detection on the grayscale image (`cv2.Canny`).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (converted to gray internally). |
| `threshold1` | `int` | `100` | Lower hysteresis threshold. UI range 0–255. |
| `threshold2` | `int` | `200` | Upper hysteresis threshold. UI range 0–255. |

- **Returns:** edge map as a 3-channel `RGB` PIL image (white edges on black).

### `apply_sobel(image, kernel_size=3, ignore_padding=True)` — `main.py:240`

Combined Sobel magnitude, delegated to `process_advanced(image, "sobel", …)`
(results/visualizations discarded here; the API's advanced path is used when called
via `api_process` directly).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (grayscaled internally). |
| `kernel_size` | `int` | `3` | Sobel aperture; must be odd, 1–31 (validated by `_spatial`). UI range 1–31, step 2. |
| `ignore_padding` | `bool` | `True` | `True` = border pixels keep original gray values; `False` = reflect-101 border and process everywhere. |

- **Returns:** `RGB` PIL image wrapping the min-max-normalized magnitude.
- **Raises:** `ValueError` for invalid `kernel_size` / non-bool `ignore_padding`.

### `apply_lowpass(image, kernel_size=9, sigma=3.0)` — `main.py:250`

Gaussian low-pass (blur), `cv2.GaussianBlur`.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `kernel_size` | `int` | `9` | Normalized via `_odd_kernel(kernel_size, 3)` (odd, ≥3). UI range 3–31, step 2. |
| `sigma` | `float` | `3.0` | Gaussian σ. UI range 0.1–30.0. |

- **Returns:** blurred `RGB` PIL image.

### `apply_highpass(image, kernel_size=9, sigma=3.0)` — `main.py:258`

High-pass = original − Gaussian blur, min-max normalized; delegated to
`process_advanced(image, "highpass_spatial", …)`.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (grayscaled internally). |
| `kernel_size` | `int` | `9` | Gaussian kernel size; odd, 3–31 (validated by `_spatial`). |
| `sigma` | `float` | `3.0` | Gaussian σ; must satisfy `0 < sigma ≤ 30` (strictly positive, validated by `_number`). |

- **Returns:** normalized high-pass response as `RGB` PIL image (grayscale content replicated).
- **Raises:** `ValueError` for invalid parameters.

---

## Geometric operations (lab4)

### `apply_rotate(image, degrees=90)` — `main.py:268`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `degrees` | `float` | `90` | Rotation **clockwise** (implemented as `image.rotate(-degrees, expand=True)` because PIL rotates counter-clockwise). UI range −360–360. |

- **Returns:** rotated PIL image with expanded canvas (`expand=True`, so dimensions grow to fit; corners are transparent/black-filled per PIL defaults).

### `apply_crop(image, left=0, top=0, right=0, bottom=0)` — `main.py:272`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `left` | `int` | `0` | Left edge in pixels; negative values are clamped to 0. |
| `top` | `int` | `0` | Top edge in pixels; negative values clamped to 0. |
| `right` | `int` | `0` | Right edge (exclusive, PIL convention). **Sentinel:** `0` means the image width. Values `> width` are an error (not clamped). |
| `bottom` | `int` | `0` | Bottom edge (exclusive). **Sentinel:** `0` means the image height. Values `> height` are an error. |

- **Returns:** cropped PIL image `(left, top, right, bottom)`.
- **Raises:** `HTTPException(400, "Invalid crop bounds")` if `right <= left`, `bottom <= top`, `right > width`, or `bottom > height`.

### `apply_affine(image, translate_x=0, translate_y=0, scale=1.0, shear_x=0.0, shear_y=0.0, angle=0.0)` — `main.py:362`

General affine transformation about the image centre via `cv2.warpAffine`
(canvas size unchanged; areas mapped from outside the frame are filled with 0).
The linear part is `R(angle) · Shear · Scale`; translation is added after the
centre-anchored transform.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `translate_x` | `float` | `0` | Horizontal shift in pixels; `+` moves content right. UI range ±100000. |
| `translate_y` | `float` | `0` | Vertical shift in pixels; `+` moves content down. UI range ±100000. |
| `scale` | `float` | `1.0` | Uniform scale factor about the centre; must be finite and `> 0`. UI range 0.1–5.0. |
| `shear_x` | `float` | `0.0` | Horizontal shear coefficient (added to `x` proportionally to `y`). UI range −2.0–2.0. |
| `shear_y` | `float` | `0.0` | Vertical shear coefficient. UI range −2.0–2.0. |
| `angle` | `float` | `0.0` | Rotation in degrees, **counter-clockwise** positive (note: unlike `apply_rotate`, whose `degrees` is clockwise). UI range −360–360. |

- **Returns:** transformed `RGB` PIL image, same size as the input. All-default parameters return an identical copy.
- **Raises:** `HTTPException(400)` if any parameter is non-numeric/non-finite, or `scale ≤ 0`.

### `create_collage(image)` — `main.py:391`

Builds a 2×2 collage: original, rotated 90°, 180°, and 270° (PIL counter-clockwise rotations).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image; must be `RGB`-compatible (`Image.new("RGB", …)` canvas, so non-RGB source pixels are converted on paste by Pillow). |

- **Returns:** new `RGB` image of size `(2w, 2h)`.

---

## Drawing & text operations (lab5)

### `add_text(image, text="Text", x=10, y=10, font_size=48)` — `main.py:293`

Draws text in fixed orange `(255, 200, 0)` on a **copy** of the image. Font resolution:
tries `DejaVuSans.ttf`, then `arial.ttf`, then Pillow's built-in default font.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (not mutated). |
| `text` | `str` | `"Text"` | String to draw; coerced with `str(...)`. |
| `x` | `int` | `10` | Left anchor pixel of the text (top-left origin); `int(...)`-truncated. No bounds check — off-canvas text is clipped by Pillow. |
| `y` | `int` | `10` | Top anchor pixel; same handling as `x`. |
| `font_size` | `int` | `48` | Point size for the TrueType font; `int(...)`-truncated. UI range 6–500. Ignored if falling back to the default bitmap font. |

- **Returns:** new PIL image with the text drawn.

### `draw_black(image, left=0, top=0, right=10, bottom=10)` — `main.py:310`

Fills a rectangle with solid black on a **copy** of the image.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (not mutated). |
| `left` | `int` | `0` | Left edge; `int(...)`-truncated, no validation. |
| `top` | `int` | `0` | Top edge; same handling. |
| `right` | `int` | `10` | Right edge; same handling. |
| `bottom` | `int` | `10` | Bottom edge; same handling. |

- **Returns:** new PIL image with a black filled rectangle.

---

## Noise & enhancement operations (lab6)

### `apply_salt_pepper(image, amount=10)` — `main.py:318`

Adds impulse noise: each pixel independently becomes white with probability ≈
`amount/255` and black with probability ≈ `amount/255` (two independent uniform
random fields compared against the threshold).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `amount` | `int` | `10` | Noise threshold; `int(...)`-truncated, compared as `random_int < amount` where the random int is uniform in `[0, 255)`. So `amount=0` adds no noise; UI range 1–255. |

- **Returns:** noised `RGB` PIL image. Uses the (unseeded) global NumPy RNG — results are non-deterministic.

### `auto_enhance(image)` — `main.py:330`

Fixed three-step pipeline with default parameters: `apply_denoise` → `apply_clahe` → `apply_unsharp`.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. No tunable parameters. |

- **Returns:** enhanced `RGB` PIL image.

---

## Object removal (lab7)

### `apply_inpainting(image, left=0, top=0, right=0, bottom=0, radius=3, method="telea", refine_with_grabcut=False)` — `main.py:337`

Reconstructs the rectangular region with OpenCV inpainting (`cv2.inpaint`).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `left` | `int` | `0` | Region left edge; clamped to `≥ 0`. |
| `top` | `int` | `0` | Region top edge; clamped to `≥ 0`. |
| `right` | `int` | `0` | Region right edge (exclusive). **Sentinel:** `0` = image width. `> width` is an error. |
| `bottom` | `int` | `0` | Region bottom edge (exclusive). **Sentinel:** `0` = image height. `> height` is an error. |
| `radius` | `int` | `3` | Inpainting neighborhood radius; clamped to `≥ 1` (`max(1, int(radius))`). UI range 1–100. |
| `method` | `str` | `"telea"` | `"telea"` → `cv2.INPAINT_TELEA`; **any other value** → `cv2.INPAINT_NS` (Navier-Stokes). UI options: `telea`, `ns`. |
| `refine_with_grabcut` | `bool` | `False` | If true, first runs GrabCut seeded with the rectangle expanded by 10 px and unions the likely-foreground mask into the inpaint mask. Any GrabCut failure is silently ignored (plain rectangle mask is used). |

- **Returns:** inpainted `RGB` PIL image, same size.
- **Raises:** `HTTPException(400, "Invalid inpaint region")` for empty/out-of-bounds regions (same rules as `apply_crop`).

---

## Upload / storage helpers (`main.py:394-434`)

### `_decode_upload(data)` — `main.py:394`

Decodes raw uploaded bytes into an RGB PIL image, enforcing size limits.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `data` | `bytes` | — (required) | Raw file bytes (PNG/JPEG/BMP/WebP as decodable by OpenCV). |

- **Returns:** `PIL.Image.Image` in mode `RGB`.
- **Raises:** `HTTPException` — `400` empty data; `413` if `len(data) > MAX_UPLOAD_BYTES` (25 MB) or pixel count `> MAX_IMAGE_PIXELS` (40 M); `400` if OpenCV cannot decode it, if dtype is not `uint8` (e.g. 16-bit), or if channel count is not 1/3/4. Grayscale (`L`) and BGRA inputs are converted to RGB.

### `_encode_image(image)` — `main.py:418`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Image to encode; converted to `RGB` first. |

- **Returns:** `bytes` — PNG-encoded image (`BytesIO` buffer contents).

### `_store_image(image, filename)` — `main.py:424`

Stores a copy of the image in the in-memory `_uploaded_images` dict under a fresh ID.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Image to store; an `RGB` copy is kept (later mutation of the caller's image cannot affect the stored one). |
| `filename` | `str` | — (required) | Original filename recorded with the image (used in metadata responses). |

- **Returns:** `str` — `uuid.uuid4().hex` image ID (32 hex chars) used by subsequent API calls.
- **Notes:** Storage is process-local and unbounded; IDs are lost on restart ("unknown or expired").

### `_get_image(image_id)` — `main.py:430`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image_id` | `str` | — (required) | ID previously returned by `_store_image` / `api_upload`. |

- **Returns:** `(image_copy, filename)` tuple — a fresh copy, so callers may mutate safely.
- **Raises:** `HTTPException(404, "Unknown or expired image ID")` if the ID is not in `_uploaded_images`.

---

## Operation dispatch

### `_process_image(image, operation_id, params)` — `main.py:688`

Maps a (non-advanced) operation ID to its `apply_*` function and invokes it. The
internal table binds each ID to a one-line lambda `(img, p) -> apply_*(img, p.get(<key>, <default>))`:

| `operation_id` | Function | Param keys read from `params` (with defaults) |
|---|---|---|
| `grayscale` / `invert` / `sepia` / `histogram_equalization` / `sharpen` / `emboss` / `collage` / `auto_enhance` | corresponding `apply_*` / `create_collage` | — (none) |
| `brightness` / `contrast` / `saturation` | `apply_brightness` / `apply_contrast` / `apply_saturation` | `factor` (1.0) |
| `gamma` | `apply_gamma` | `gamma` (1.0) |
| `log_transform` | `apply_log` | `c` (1.0) |
| `dynamic_range` / `histogram_display` | `apply_dynamic_range` / `apply_histogram` | — (none) |
| `bit_plane_slicing` | `apply_bit_plane` | `bit_plane` (7) |
| `gray_level_slicing` | `apply_gray_level_slicing` | `lower` (100), `upper` (200), `mode` ("with_background") |
| `affine_transform` | `apply_affine` | `translate_x`/`translate_y` (0), `scale` (1.0), `shear_x`/`shear_y` (0.0), `angle` (0.0) |
| `clahe` | `apply_clahe` | `clip_limit` (2.0), `tile_size` (8) |
| `unsharp` | `apply_unsharp` | `radius` (2.0), `percent` (150), `threshold` (3) |
| `gaussian` | `apply_gaussian` | `radius` (2.0) |
| `median` | `apply_median` | `size` (3), `ignore_padding` (True) |
| `bilateral` | `apply_bilateral` | `diameter` (9), `sigma_color` (75.0), `sigma_space` (75.0) |
| `denoise` / `restore_denoise` | `apply_denoise` | `h` (10.0), `h_color` (10.0) |
| `deblur` | `apply_deblur` | `blur_sigma` (2.0), `regularization` (0.01) |
| `smoothing` | `apply_smoothing` | `kernel_size` (5) |
| `canny` | `apply_canny` | `threshold1` (100), `threshold2` (200) |
| `sobel` | `apply_sobel` | `kernel_size` (3), `ignore_padding` (True) |
| `lowpass` / `highpass` | `apply_lowpass` / `apply_highpass` | `kernel_size` (9), `sigma` (3.0) |
| `rotate` | `apply_rotate` | `degrees` (90) |
| `crop` | `apply_crop` | `left`/`top`/`right`/`bottom` (0) |
| `add_text` | `add_text` | `text` ("Text"), `x` (10), `y` (10), `font_size` (48) |
| `draw_black` | `draw_black` | `left` (0), `top` (0), `right` (10), `bottom` (10) |
| `salt_pepper` | `apply_salt_pepper` | `amount` (10) |
| `inpaint` | `apply_inpainting` | `left`/`top`/`right`/`bottom` (0), `radius` (3), `method` ("telea"), `refine_with_grabcut` (`bool(...)` of value, default False) |

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image to process. |
| `operation_id` | `str` | — (required) | One of the IDs in the table above. |
| `params` | `dict` | — (required) | Parameter dictionary; accessed via `.get(key, default)`, so unknown keys are ignored and missing keys use the defaults above. Must support `.get`. |

- **Returns:** result `PIL.Image` from the dispatched function.
- **Raises:** `HTTPException(400, "Metrics require…")` for the literal ID `"metrics"`; `HTTPException(400, "Unknown operation: …")` for anything else not in the table. Parameter errors from the target function propagate unchanged.

---

## REST endpoints (`main.py:740-900`)

All endpoints are `async`. Form fields are declared with FastAPI `Form(...)`;
path/query parameters are plain arguments.

### `api_labs()` — `main.py:741` — `GET /api/labs`

No parameters.

- **Returns:** `{"labs": LABS}` — the full lab/operation catalog (`LABS`, `main.py:437`),
  including each operation's display name, optional `"analysis": true` flag, and its
  parameter schema (`id`, `label`, `type` ∈ `number|boolean|text|select`, `default`,
  and for numbers `min`/`max`/`step`, for selects `options`).

### `api_health()` — `main.py:746` — `GET /api/health`

No parameters.

- **Returns:** `{"status": "ok"}`.

### `api_upload(file)` — `main.py:751` — `POST /api/upload`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `file` | `UploadFile` (`File(...)`, required) | — | Multipart file field. Read as at most `MAX_UPLOAD_BYTES + 1` bytes so oversize uploads are detected without unbounded reads. |

- **Returns:** JSON `{image_id, filename, rows, columns, channels, dtype, total_pixels, content_type}` — `rows`/`columns` are height/width, `channels` is 1 for 2-D arrays else `shape[2]`, `filename` falls back to `"image.png"` when the client sends none.
- **Raises:** `HTTPException(413)` if the file exceeds 25 MB; whatever `_decode_upload` raises (400/413) for undecodable/oversized images.

### `api_image_info(image_id)` — `main.py:771` — `GET /api/image/{image_id}`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image_id` | `str` (path) | — (required) | ID returned by `api_upload` or `api_process`. |

- **Returns:** JSON `{image_id, filename, rows, columns, channels, dtype, total_pixels}` for the stored image (same field meanings as `api_upload`, minus `content_type`).
- **Raises:** `HTTPException(404)` via `_get_image` for unknown IDs.

### `api_compare(source_image_id, result_image_id)` — `main.py:786` — `POST /api/compare`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `source_image_id` | `str` (`Form(...)`, required) | — | ID of the reference (original) image. |
| `result_image_id` | `str` (`Form(...)`, required) | — | ID of the image to compare against it. |

- **Returns:** JSON `{source: {image_id, width, height}, result: {…}, dimensions_match: bool, metrics}`. `metrics` is `null` unless both images have identical dimensions; otherwise `{mse, rmse, psnr, identical}` where `psnr` is `null` (and `identical` is `true`) when the images are pixel-identical (MSE = 0), else a finite dB value.
- **Raises:** `HTTPException(404)` via `_get_image` if either ID is unknown.

### `api_process(lab_id, operation_id, image_id, params="{}", analysis=False)` — `main.py:813` — `POST /api/process/{lab_id}/{operation_id}`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `lab_id` | `str` (path) | — (required) | Lab key in `LABS` (`lab1`…`lab13`). |
| `operation_id` | `str` (path) | — (required) | Operation key within that lab. Must exist in `LABS[lab_id]["operations"]` or the call is `404` — this check runs **before** anything else, so the legacy `"metrics"` branch below is unreachable via the API (no lab defines a `metrics` operation). |
| `image_id` | `str` (`Form(...)`, required) | — | ID of a previously uploaded/stored image to process. |
| `params` | `str` (`Form("{}")`) | `"{}"` | JSON-encoded **object** string of operation parameters, e.g. `{"factor": 1.25}`. Parsed with `json.loads`; missing keys take each operation's defaults. |
| `analysis` | `bool` (query) | `False` | Advanced operations only: `true` → JSON response with base64 PNG + numerical results + visualizations; `false` → raw PNG response (see below). Ignored for basic operations. |

Flow / response shapes:

1. Unknown `lab_id`/`operation_id` → `HTTPException(404, "Unknown lab or operation")`.
2. `params` not valid JSON → `400 "Invalid JSON parameters"`; valid JSON but not an object → `400 "Parameters must be a JSON object"`.
3. Unknown `image_id` → `404` via `_get_image`.
4. **Advanced operation** (`operation_id ∈ ADVANCED_OPERATION_IDS`): runs `process_advanced`, stores the result under a new ID.
   - `analysis=true` → `JSONResponse {status, operation, parameters, image_id, result: {media_type, image_base64, width, height}, results, visualizations}` (visualizations via `visualization_payload`).
   - `analysis=false` → `Response` with PNG bytes, headers `X-Image-ID: <new id>` and `X-Metadata: {"operation", "parameters", "results": <scalar-only subset>}` (non-scalar results such as histograms are dropped; `allow_nan=False`).
   - `ValueError` from the operation → `400` with its message; `cv2.error` → `400 "Image processing failed: …"`.
5. **`operation_id == "metrics"`** (unreachable through `LABS` validation, kept for direct calls): returns the source image unchanged with `X-Metadata {"metrics": {"psnr": ∞, "rmse": 0.0}}` (PSNR of an image vs itself).
6. **Basic operation**: runs `_process_image`; `HTTPException`s propagate, `TypeError`/`ValueError`/`OverflowError`/`cv2.error` become `400 "Invalid parameters or processing input: …"`. Stores the result and returns PNG with headers `X-Image-ID` and `X-Metadata: {"operation", "lab", "parameters"}`.

---

# `backend/advanced_image_ops.py`

## Validation helpers

### `_integer(value, name, minimum, maximum)` — `advanced_image_ops.py:50`

Coerces `value` to an `int` with strict checks.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `value` | any | — (required) | Candidate value. Booleans are rejected outright (even though `bool` subclasses `int`). Converted via `float(value)`, so numeric strings and integral floats (e.g. `3.0`) are accepted; non-integral floats (`3.5`), `NaN`/`inf`, and non-numeric values are rejected. |
| `name` | `str` | — (required) | Parameter name interpolated into error messages. |
| `minimum` | `int` | — (required) | Inclusive lower bound. |
| `maximum` | `int` | — (required) | Inclusive upper bound. |

- **Returns:** `int` within `[minimum, maximum]`.
- **Raises:** `ValueError` — `"<name> must be an integer"` or `"<name> must be between <min> and <max>"`.

### `_number(value, name, minimum, maximum, *, minimum_inclusive=True)` — `advanced_image_ops.py:65`

Coerces `value` to a finite `float` within bounds.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `value` | any | — (required) | Candidate value; converted via `float(value)` (numeric strings accepted). Rejecting non-finite values (`inf`/`NaN`) is explicit. |
| `name` | `str` | — (required) | Name used in error messages. |
| `minimum` | `float` | — (required) | Lower bound. |
| `maximum` | `float` | — (required) | Inclusive upper bound. |
| `minimum_inclusive` | `bool` (keyword-only) | `True` | `True`: `value >= minimum` allowed ("at least"). `False`: `value == minimum` is rejected ("greater than") — used for strictly-positive parameters such as `sigma` and `cutoff`. |

- **Returns:** `float`.
- **Raises:** `ValueError` — `"<name> must be a number"`, `"<name> must be finite"`, or `"<name> must be at least|greater than <min> and at most <max>"`.

### `_bool_param(params, name, default)` — `advanced_image_ops.py:123`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `params` | `dict` | — (required) | Parameter dictionary to read from. |
| `name` | `str` | — (required) | Key to look up. |
| `default` | `bool` | — (required) | Returned when the key is absent. |

- **Returns:** the boolean value of `params[name]` (or `default`).
- **Raises:** `ValueError("<name> must be true or false")` if the key is present but is not a real `bool` — note `1`, `0`, and `"true"` are all rejected (strict `isinstance(value, bool)`).

---

## Image conversion & normalization helpers

### `_as_rgb(image)` — `advanced_image_ops.py:78`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Any PIL image; converted to `RGB` (alpha dropped). |

- **Returns:** `numpy.ndarray` `uint8`, shape `(H, W, 3)`.

### `_gray(image)` — `advanced_image_ops.py:82`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Any PIL image. |

- **Returns:** `numpy.ndarray` `uint8`, shape `(H, W)` — single-channel grayscale (`COLOR_RGB2GRAY`).

### `_pil_gray(pixels)` — `advanced_image_ops.py:86`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `pixels` | array-like | — (required) | 2-D pixel values; coerced to `uint8` and interpreted as mode `L`. |

- **Returns:** `PIL.Image` in `RGB` mode (grayscale replicated to 3 channels) — consistent with the app's RGB-everywhere convention.

### `_pil_rgb(pixels)` — `advanced_image_ops.py:90`

| Parameter | Type | Default | Details |
|---|---|---|---|
| `pixels` | array-like | — (required) | `(H, W, 3)` values; coerced to `uint8`, interpreted as `RGB`. |

- **Returns:** `PIL.Image` in mode `RGB`.

### `_normalize(pixels)` — `advanced_image_ops.py:94`

Min-max normalization to `[0, 255]` with non-finite values first replaced by 0.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `pixels` | array-like (numeric) | — (required) | Any numeric array (float responses, magnitudes, intensities). `NaN`/`±inf` entries become `0.0` before computing min/max. |

- **Returns:** `(normalized: uint8 ndarray, low: float, high: float)` where `low`/`high` are the min/max of the **cleaned** input. If the input is constant (`high <= low`), the normalized array is all zeros (no division by zero). Rounding is `np.rint` (banker's rounding) then clip.

### `_encode_png(image, max_dimension=None)` — `advanced_image_ops.py:105`

PNG-encodes an image, optionally downscaling first.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Image to encode. |
| `max_dimension` | `int` / `None` | `None` | If set and `max(width, height)` exceeds it, the image is downscaled proportionally (LANCZOS, each side `≥ 1` px) before encoding. `None` (or any falsy value, e.g. `0`) = no downscaling. |

- **Returns:** `bytes` — PNG with `optimize=True`.

### `_visualization(name, label, image)` — `advanced_image_ops.py:115`

Builds one visualization record (the shape consumed by `visualization_payload`).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `name` | `str` | — (required) | Machine-readable identifier (e.g. `"segmentation_mask"`). |
| `label` | `str` | — (required) | Human-readable caption shown in the UI. |
| `image` | `PIL.Image` | — (required) | The visualization image (stored as-is, not copied). |

- **Returns:** `dict` `{"name", "label", "image"}`.

---

## Spatial-domain operations

### `_spatial(image, operation_id, params)` — `advanced_image_ops.py:130`

Dispatcher for spatial (convolution/filter) operations. All work on grayscale,
return responses min-max-normalized to `[0, 255]` via `_normalize`, and (except
`sobel`) return an empty visualization list.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (grayscaled internally). |
| `operation_id` | `str` | — (required) | One of: `"sobel"`, `"normalize"`, `"laplacian"`, `"sobel_gx"`, `"sobel_gy"`, `"sobel_gd"`, `"highpass_spatial"` (internal, reached via `apply_highpass`). |
| `params` | `dict` | — (required) | Per-operation parameters (below). |

Per-operation parameters:

| Operation | Params (default) | Details |
|---|---|---|
| `sobel` | `kernel_size` (3), `ignore_padding` (True) | `kernel_size` odd, 1–31. Computes Gx/Gy with `cv2.Sobel`; magnitude `√(Gx²+Gy²)`. With `ignore_padding=True`, border pixels (within `kernel_size//2`) keep original gray values and normalization statistics use only the valid interior; visualizations (Gx, Gy, magnitude) are normalized over the same region. With `False`, reflect-101 border and whole-image normalization. Returns 3 visualizations. |
| `normalize` | — | Min-max normalizes the grayscale image itself. Results: `minimum_input`, `maximum_input`, `output_range [0,255]`, `constant_image_output: 0`. |
| `laplacian` | `kernel_size` (3), `ignore_padding` (True) | `kernel_size` must be 1 or 3 (range-checked 1–3, then membership). `1` → cross kernel `[[0,1,0],[1,-4,1],[0,1,0]]`; `3` → `LAPLACIAN_3X3`. Absolute response is normalized. |
| `sobel_gx` / `sobel_gy` / `sobel_gd` | `ignore_padding` (True) | Fixed 3×3 kernels from `SOBEL_KERNELS`; absolute response normalized. |
| `highpass_spatial` | `kernel_size` (9), `sigma` (3.0) | `kernel_size` odd, 3–31; `sigma` must be `> 0` and `≤ 30`. Response = gray − GaussianBlur, normalized. |

- **Returns:** `(PIL.Image RGB-wrapped grayscale, results dict, visualizations list)`. Shared result keys (kernel ops): `kernel`, `kernel_sum`, `minimum_response`, `maximum_response`, `normalization`, `border_policy` (`"preserve original pixels"` or `"reflect"`).
- **Raises:** `ValueError` for unknown `operation_id`, invalid kernel sizes, or non-bool `ignore_padding`. Note: images no larger than the kernel diameter return the (unfiltered) gray image with zeroed ranges rather than erroring.

---

## Frequency-domain operations

### `_frequency_lowpass(image, params)` — `advanced_image_ops.py:244`

Ideal circular low-pass filtering in the DFT domain: pads to OpenCV's optimal DFT
size, shifts the spectrum, applies a binary disk mask, inverse-transforms, takes the
magnitude, crops back, and min-max normalizes.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (grayscaled, scaled to `[0, 1]` internally). |
| `params` | `dict` | — (required) | Reads `cutoff` (30.0). |

`params["cutoff"]` (`float`, default `30.0`): radius in pixels of the ideal
low-pass disk in the shifted spectrum. Must be `> 0` and `≤ max(4096, hypot(padded_h/2, padded_w/2))`
(strictly-positive lower bound via `_number(..., minimum_inclusive=False)`). UI range 1–4096.

- **Returns:** `(result_image, results, visualizations[5])` — visualizations are the
  log-magnitude DFT (unshifted and shifted), the mask, the filtered spectrum, and the
  normalized IDFT magnitude. Results include `cutoff_frequency`, `filter`, `normalization`,
  `original_size [w,h]`, `optimal_dft_size [w,h]`, `padding {right, bottom}`, `idft_magnitude_range`.
- **Raises:** `ValueError` if the padded size exceeds `MAX_FREQUENCY_PIXELS` (6 M px), or for an invalid `cutoff`.

---

## Segmentation operations

### `_threshold_segment(image, params)` — `advanced_image_ops.py:297`

Global thresholding: foreground (255) where `gray > threshold`, else 0 (**strictly**
greater-than — pixels equal to the threshold are background).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (grayscaled internally). |
| `params["threshold"]` | `float` | `127` | Intensity threshold, 0–255 inclusive (validated by `_number`; fractional values allowed). UI default 127, range 0–255. |

- **Returns:** `(mask_image, {threshold, rule, foreground_pixels}, [segmentation_mask visualization])`.

### `_iterative_threshold(image, params)` — `advanced_image_ops.py:308`

Automatic iterative (Ridler–Calvard / isodata-style) thresholding: repeatedly splits
pixels at the current threshold, replaces it with the mean of the two class means,
and stops when the change is within tolerance or iterations run out.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (grayscaled internally). |
| `params["initial_threshold"]` | `float` | `float(gray.mean())` | Starting threshold, 0–255. **Note:** defaults to the image mean, not the UI's 127. |
| `params["tolerance"]` | `float` | `0.5` | Stop when `\|new − old\| ≤ tolerance`. Range 0–10. UI range 0–10, step 0.1. |
| `params["max_iterations"]` | `int` | `100` | Iteration cap, 1–500. UI range 1–500. |

- **Returns:** `(mask_image, {threshold (final), initial_threshold, iterations, threshold_history (incl. initial), stopping_tolerance, foreground_pixels}, [segmentation_mask])`.
- **Notes:** Stops early if a class becomes empty (all pixels on one side). Final mask uses the same strict `>` rule as `_threshold_segment`.

### `_edge_segment(image, params)` — `advanced_image_ops.py:336`

Laplacian-of-Gaussian edge segmentation: Gaussian blur, 3×3 Laplacian, absolute
value, min-max normalization, then threshold.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (grayscaled internally). |
| `params["sigma"]` | `float` | `1.0` | Gaussian σ; strictly `> 0`, `≤ 20`. UI range 0.1–20. |
| `params["threshold"]` | `float` | `30` | Edge threshold applied to the **normalized** LoG response (0–255 scale), strictly-greater rule. UI range 0–255. |

- **Returns:** `(mask_image, {method, sigma, threshold, laplacian_range [low, high] (pre-normalization), edge_pixels}, [log_response, edge_mask])`.

### `_region_grow(image, params)` — `advanced_image_ops.py:356`

4-connected, queue-based (BFS) region growing from a seed pixel, on grayscale.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (grayscaled internally). |
| `params["seed_x"]` | `int` | `width // 2` | Seed column (zero-based), 0 to `width−1` (validated by `_integer`). |
| `params["seed_y"]` | `int` | `height // 2` | Seed row (zero-based), 0 to `height−1`. **Note:** UI defaults are 4/5; the function default is the image centre. |
| `params["similarity_threshold"]` | `float` | `5` | Maximum absolute intensity difference from the reference for a neighbor to be accepted, 0–255. UI range 0–255. |
| `params["similarity_mode"]` | `str` | `"region_mean"` | `"seed"`: compare against the seed pixel's intensity. `"region_mean"`: compare against the running mean of accepted region pixels (seed value until the first pixel joins). Any other value → `ValueError`. UI options: `region_mean`, `seed`. |

- **Returns:** `(mask_image, {seed: {x, y, intensity}, connectivity: 4, similarity_mode, similarity_threshold, region_pixels, region_mean (null if empty)}, [region_mask])`.
- **Raises:** `ValueError` for out-of-bounds seed, invalid threshold, or invalid mode. Each pixel is visited at most once (`visited` marks on enqueue), so rejected neighbors are never retried even if the region mean later drifts toward them.

---

## Order-statistics filters

### `_order_statistics(image, operation_id, params)` — `advanced_image_ops.py:397`

Per-channel median / minimum / maximum filters over square neighborhoods.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (processed per RGB channel). |
| `operation_id` | `str` | — (required) | `"median"`, `"minimum"`, or `"maximum"` (any other value falls into the maximum branch — callers must pass a valid ID; `process_advanced` guarantees this). |
| `params` | `dict` | — (required) | Reads `kernel_size` (preferred) or its alias `size`, and `ignore_padding` (below). |

`params` details:

| Key | Type | Default | Details |
|---|---|---|---|
| `kernel_size` / `size` | `int` | `3` | Neighborhood size; odd, 3–31 (`_integer` + odd check). `kernel_size` wins if both are present. |
| `ignore_padding` | `bool` | `True` | `True`: only pixels with a complete neighborhood are filtered; the border band keeps original values. `False`: OpenCV defaults (`medianBlur`, or `erode`/`dilate` with an all-ones kernel). |

- **Returns:** `(filtered RGB image, {filter: operation_id, kernel_size, border_policy}, [])`.
- **Raises:** `ValueError` for even/out-of-range kernel size or non-bool `ignore_padding`. Images smaller than the interior region are returned unfiltered when `ignore_padding` is true.

---

## Morphological operations

### `_morphology(image, operation_id, params)` — `advanced_image_ops.py:439`

Binary morphology on the thresholded grayscale image (`gray > threshold`).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image (grayscaled + binarized internally). |
| `operation_id` | `str` | — (required) | `"morph_erosion"`, `"morph_dilation"`, `"morph_gradient"` (dilation − erosion), `"morph_opening"`, or `"morph_closing"`. |
| `params` | `dict` | — (required) | See below. |

`params` details (identical for all five operations; shared UI schema in `LABS`):

| Key | Type | Default | Details |
|---|---|---|---|
| `structuring_element_size` | `int` | `3` | Element width/height; odd, 1–31. UI range 1–31, step 2. |
| `iterations` | `int` | `1` | Repetitions of the operation, 1–10. For gradient, both dilation and erosion use this count. UI range 1–10. |
| `threshold` | `float` | `127` | Binarization threshold (strict `>`), 0–255. UI range 0–255. |
| `shape` | `str` | `"square"` | Structuring-element shape: `"square"` → `cv2.MORPH_RECT`, `"cross"` → `cv2.MORPH_CROSS`, `"ellipse"` → `cv2.MORPH_ELLIPSE`. Other values → `ValueError`. |

- **Returns:** `(result_image, {operation (id without "morph_" prefix), structuring_element (kernel as nested lists), shape, size, iterations, threshold, foreground_pixels}, [binary_input, morphology_result])`.
- **Raises:** `ValueError` for unknown operation, invalid size/iterations/threshold/shape.

---

## Huffman compression

### `_huffman_codes(counts)` — `advanced_image_ops.py:485`

Builds an optimal prefix code for 256 byte symbols from their frequencies.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `counts` | sequence of 256 numbers | — (required) | Frequency of each byte value 0–255 (index = symbol). Zero-count symbols get no code. Ties are broken deterministically by (count, smallest symbol in subtree, insertion serial), so the codebook is reproducible. |

- **Returns:** `(codes, root)` — `codes: dict[int, str]` mapping symbol → bit-string (e.g. `"011"`); `root` is the Huffman tree as nested tuples `("leaf", symbol)` / `("branch", left, right)`, consumed by `_huffman_decode`. A single distinct symbol gets the code `"0"`.
- **Raises:** `ValueError("Cannot encode an empty image")` if all counts are zero.

### `visit(node, prefix)` — `advanced_image_ops.py:503` (nested inside `_huffman_codes`)

Recursive pre-order walk that fills the `codes` dict (closure over `codes`).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `node` | tuple | — (required) | Tree node: `("leaf", symbol)` or `("branch", left, right)`. |
| `prefix` | `str` | — (required) | Bit-string accumulated from the root (`""` at the root; `"0"`/`"1"` appended per branch). |

- **Returns:** `None` (mutates the enclosing `codes` dict). Leaf at the root (single-symbol tree) is assigned `"0"` since the accumulated prefix is empty.

### `_huffman_encode(symbols, codes)` — `advanced_image_ops.py:514`

Encodes a symbol sequence into a packed bitstream (MSB-first; the final partial
byte is right-padded with zero bits).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `symbols` | iterable / `ndarray` of `uint8` | — (required) | Byte values to encode; flattened in row-major order and processed in 65,536-symbol chunks. Every symbol must have an entry in `codes`. |
| `codes` | `dict[int, str]` | — (required) | Symbol → bit-string map, typically from `_huffman_codes`. |

- **Returns:** `(payload: bytes, bit_count: int)` — packed bytes and the exact number of meaningful bits (the rest of the last byte is padding). `bit_count` is recomputed from the code lengths, not inferred from chunking.

### `_huffman_decode(payload, bit_count, codes, root, symbol_count)` — `advanced_image_ops.py:540`

Decodes a bitstream produced by `_huffman_encode`, using a 12-bit lookup table
fast path and tree-walking for codes longer than 12 bits.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `payload` | `bytes` | — (required) | Packed bitstream (whole bytes, MSB-first). Converted to one big integer internally. |
| `bit_count` | `int` | — (required) | Number of meaningful bits in `payload` (padding bits in the final byte are ignored). |
| `codes` | `dict[int, str]` | — (required) | Symbol → bit-string map used to build the lookup table (codes longer than 12 bits are excluded from the table and decoded by tree-walking). |
| `root` | tuple | — (required) | Huffman tree from `_huffman_codes`, used for the slow path. |
| `symbol_count` | `int` | — (required) | Expected number of decoded symbols; a mismatch indicates corruption. |

- **Returns:** `numpy.ndarray` `uint8` of length `symbol_count`, in the original (flattened) order.
- **Raises:** `ValueError("Corrupt Huffman bitstream")` if bits run out mid-symbol; `ValueError("Huffman decoder produced an unexpected symbol count")` on count mismatch. Note: payloads large enough that the single big-int conversion is expensive are a known scalability limit.

### `_histogram_visual(counts)` — `advanced_image_ops.py:581`

Renders a byte-value histogram as a fixed-size chart image.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `counts` | sequence of 256 numbers | — (required) | Frequency per byte value; bar heights are scaled to the maximum count. |

- **Returns:** `PIL.Image` `RGB`, 512×220 px, dark background `(8,18,19)` with green `(0,255,136)` bars and baseline (fixed layout, no parameters).

### `_compress_huffman(image, params)` — `advanced_image_ops.py:597`

Full Huffman encode→decode round-trip over the image's raw RGB bytes (all channels
flattened into one byte stream), returning the reconstructed image and compression
statistics. Compression ratio accounts for payload **and** the JSON header/codebook:
`compressed_size = len(payload) + header_bytes`, where `header_bytes` is the UTF-8
length of the compact JSON header `{width, height, channels: 3, mode, quantization_step, bit_count, codebook}`.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. Pixel count must be `≤ MAX_COMPRESSION_PIXELS` (4 M). |
| `params` | `dict` | — (required) | See below. |

`params` details:

| Key | Type | Default | Details |
|---|---|---|---|
| `mode` | `str` | `"lossless"` | `"lossless"`: bytes coded directly (step forced to 1; reconstruction is exact). `"lossy"`: each byte first quantized to a multiple of `quantization_step` (round-half-to-even via `np.rint`, clipped 0–255). Other values → `ValueError`. UI options: `lossless`, `lossy`. |
| `quantization_step` | `int` | `16` | Lossy quantization step, 1–255. Ignored (forced to 1) in lossless mode. UI range 1–255. Note that **both** are validated even in lossless mode, before the step is overridden. |

- **Returns:** `(reconstructed_image, results, visualizations)` where `results` has keys:
  `mode`, `quantization_step`, `compression_ratio` (raw/compressed), `raw_size_bytes`,
  `compressed_size_bytes`, `encoded_stream_bytes`, `encoded_bits`, `codebook_size_bytes`,
  `mse`, `rmse`, `psnr_db` (`null` when lossless/exact, with `psnr_infinite: true`),
  `histogram` (list of `{value, count, probability, code}` for present symbols),
  `huffman_codes` (string-keyed codebook). Visualizations: input byte histogram and
  the decoded reconstruction, plus (lossy only) the pre-coding quantized image.
- **Raises:** `ValueError` for oversized images, invalid `mode`, or invalid `quantization_step`.

---

## Dispatcher & payload helpers

### `process_advanced(image, operation_id, params)` — `advanced_image_ops.py:681`

Single entry point routing an advanced operation ID to its implementation.

| Parameter | Type | Default | Details |
|---|---|---|---|
| `image` | `PIL.Image` | — (required) | Source image. |
| `operation_id` | `str` | — (required) | One of: `laplacian`, `sobel`, `sobel_gx`, `sobel_gy`, `sobel_gd`, `normalize`, `highpass_spatial` (→ `_spatial`); `frequency_lowpass`; `threshold_segment`; `threshold_iterative`; `edge_segment`; `region_grow`; `median` / `minimum` / `maximum` (→ `_order_statistics`); any ID starting with `morph_` (→ `_morphology`); `compress_huffman`. Note `median` and `highpass_spatial` are reachable here but are **not** in `ADVANCED_OPERATION_IDS` (they are invoked via the `apply_median`/`apply_highpass` wrappers in `main.py`). |
| `params` | `dict` / `None` | — (required) | Operation parameters; `None` is treated as `{}` (all defaults). Any other non-dict → `ValueError`. |

- **Returns:** the target function's `(image, results, visualizations)` triple.
- **Raises:** `ValueError("Parameters must be a JSON object")`, `ValueError("Unknown advanced operation: …")`, or whatever the target raises.

### `visualization_payload(items)` — `advanced_image_ops.py:707`

Converts visualization records into JSON-safe form (base64 PNG, downscaled).

| Parameter | Type | Default | Details |
|---|---|---|---|
| `items` | `list[dict]` | — (required) | Records as produced by `_visualization` / the operation functions: each must have `name`, `label`, and `image` (PIL) keys. |

- **Returns:** `list[dict]` with `{name, label, media_type: "image/png", image_base64}` per item; each image is PNG-encoded via `_encode_png(..., max_dimension=768)` (longest side capped at 768 px), base64-encoded ASCII.
- **Raises:** `KeyError` if an item lacks any of the three required keys.
