# Image Processing Toolbox

<div align="center">

**A browser-based image processing workstation powered by OpenCV, NumPy, Pillow, and FastAPI.**

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Tkinter](https://img.shields.io/badge/Tkinter-Desktop-306998?style=for-the-badge)](https://docs.python.org/3/library/tkinter.html)

</div>

<div align="center">

<img src="./image.png" alt="Image Processing Toolbox interface" width="100%">

</div>

---

## Overview

The Image Processing Toolbox is a complete image-processing workspace with both web and desktop interfaces. Upload an image, choose an operation, adjust its parameters, and process the result in real time.

Processed images are stored as the active image, allowing multiple operations to be applied sequentially.

## Key Features

- Web-based image upload and drag-and-drop support
- Side-by-side original and processed image previews
- Interactive source/result comparison slider
- MSE, RMSE, and PSNR metrics for source/result comparisons
- NLM denoising and Wiener deblurring restoration tools
- 55 configurable image-processing operations
- Sequential processing with active result images
- Dynamic operation parameter controls
- Image metadata and execution statistics
- PNG result download
- Six interface themes (Dark, Light, Midnight, Amber, Dracula, Nord) via header dropdown, persisted in `localStorage`
- Optional desktop interface built with Tkinter

---

## Interface

The interface includes:

- A lab-based operations navigation panel
- Original and processed image workspaces
- A configuration panel for operation parameters
- Execution and status logging
- Image metadata and processing statistics
- Responsive desktop layouts

---

## Technology Stack

| Area | Technology |
|---|---|
| Web frontend | HTML5, CSS3, Vanilla JavaScript |
| API backend | FastAPI |
| Desktop frontend | Tkinter |
| Image processing | OpenCV |
| Numerical operations | NumPy |
| Image encoding | Pillow |
| API server | Uvicorn |

---

## Project Structure

```text
image-processing-toolbox/
├── backend/
│   ├── main.py
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── css/
│   │   └── style.css
│   └── js/
│       ├── app.js
│       └── api.js
├── image.png
├── README.md
└── .gitignore
```

---

## Requirements

- Python 3.9 or newer
- A modern web browser
- OpenCV
- NumPy
- Pillow
- FastAPI
- Uvicorn
- Python Multipart

---

## Installation

Clone or download the project, then install the dependencies from the project root:

```bash
python -m pip install -r backend/requirements.txt
```

---

## Running the Web Application

Start the FastAPI server:

```bash
IMAGE_TOOLBOX_WEB=1 python -m uvicorn backend.main:app \
  --host 0.0.0.0 \
  --port 8000
```

Open:

```text
http://localhost:8000
```

The FastAPI application serves both the API and the frontend.

---

## Running the Desktop Application

Launch the Tkinter interface:

```bash
python backend/main.py
```

---

## Quick Start

1. Start the web or desktop application.
2. Upload or drag an image into the workspace.
3. Select an operation from the lab navigation.
4. Configure the operation parameters.
5. Run the operation.
6. Compare the source and result images.
7. Download the processed image or apply another operation.

---

## Available Operations

### 01 — Color & Tone

| Operation | Adjustable Parameters |
|---|---|
| Grayscale | None |
| Invert | None |
| Sepia | None |
| Brightness | Brightness factor |
| Contrast | Contrast factor |
| Saturation | Saturation factor |
| Gamma | Gamma value |
| CLAHE | Clip limit and tile grid size |
| Histogram Equalization | None |
| Logarithmic Transformation | Log factor (c) |
| Dynamic Range Stretch | None |
| Bit Plane Slicing | Bit plane (0 = LSB … 7 = MSB) |
| Gray Level Slicing | Lower/upper intensity, with/without background |
| Histogram | None (returns the grayscale histogram chart) |

### 02 — Detail & Noise

| Operation | Adjustable Parameters |
|---|---|
| Sharpen | None |
| Unsharp Mask | Radius, percent, threshold |
| Gaussian Blur | Radius |
| Median Blur | Kernel size |
| Bilateral Filter | Diameter, color sigma, space sigma |
| Fast NLM Denoise | Luma and color strength |
| Averaging Smoothing | Kernel size |
| Emboss | None |

### 03 — Edge & Frequency

| Operation | Adjustable Parameters |
|---|---|
| Canny Edge | Lower and upper thresholds |
| Sobel Combined | Kernel size |
| Sobel Horizontal (Gx) | Preserve or process border pixels |
| Sobel Vertical (Gy) | Preserve or process border pixels |
| Sobel Diagonal (Gd) | Preserve or process border pixels |
| Low Pass | Kernel size and sigma |
| High Pass | Kernel size and sigma |
| Laplacian Filter | Kernel size and border handling |
| Image Normalization | Min-max output range |
| DFT Ideal Low-Pass | Cutoff frequency |

### 04 — Geometric Tools

| Operation | Adjustable Parameters |
|---|---|
| Rotate | Clockwise angle |
| Crop | Left, top, right, and bottom bounds |
| 2×2 Collage | None |
| Affine Transformation | Translate X/Y, scale, shear X/Y, rotation angle (counter-clockwise) |

### 05 — Drawing & Text

| Operation | Adjustable Parameters |
|---|---|
| Add Text | Text, position, and font size |
| Draw Black Rectangle | Rectangle bounds |

### 06 — Noise & Enhancement

| Operation | Adjustable Parameters |
|---|---|
| Salt & Pepper Noise | Noise threshold |
| Auto Enhance | None |

### 07 — Object Removal

| Operation | Adjustable Parameters |
|---|---|
| Region Inpainting | Region bounds, radius, and method |

### 08 — Image Restoration

| Operation | Adjustable Parameters |
|---|---|
| Denoise (NLM) | Luma and color strength |
| Deblur (Wiener) | Blur radius and regularization |
| Minimum Filter | Kernel size and border handling |
| Maximum Filter | Kernel size and border handling |

### 09 — Spatial Domain

| Operation | Adjustable Parameters |
|---|---|
| Laplacian Filter | 1×1 or 3×3 kernel; preserve or process borders |
| Image Normalization | Min-max scaling to 0–255 |

### 10 — Frequency Domain

| Operation | Adjustable Parameters |
|---|---|
| DFT Ideal Low-Pass | Circular cutoff frequency |

The frequency operation returns DFT magnitude before and after shifting, the
ideal filter mask, filtered spectrum, normalized IDFT result, optimal padded
dimensions, and filter parameters.

### 11 — Image Segmentation

| Operation | Adjustable Parameters |
|---|---|
| Threshold Segmentation | Global threshold |
| Automatic Iterative Threshold | Initial threshold, tolerance, maximum iterations |
| Edge-Based Segmentation (LoG) | Gaussian sigma and edge threshold |
| 4-Way Region Growing | Zero-based seed `(x, y)`, similarity threshold and criterion |

### 12 — Morphological Processing

| Operation | Adjustable Parameters |
|---|---|
| Erosion, Dilation, Gradient, Opening, Closing | Structuring-element size and shape, iterations, binary threshold |

### 13 — Image Compression

| Operation | Adjustable Parameters |
|---|---|
| Huffman Encode / Decode | Lossless or lossy mode; lossy quantization step |

The compression analysis includes the byte histogram, symbol probabilities,
Huffman codes, encoded/reconstructed images, compression ratio, MSE, RMSE, and
PSNR. Compression ratio includes the encoded stream and codebook/header sizes.

Median, minimum, and maximum order-statistics filters preserve original border
pixels by default while only filtering pixels with a complete neighborhood.

---

## REST API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Check backend availability |
| `GET` | `/api/labs` | List operation categories and parameters |
| `POST` | `/api/upload` | Upload an image |
| `GET` | `/api/image/{image_id}` | Retrieve uploaded image metadata |
| `POST` | `/api/compare` | Compare two stored images and return image-quality metrics |
| `POST` | `/api/process/{lab_id}/{operation_id}` | Apply an operation |

Advanced operations can opt into a JSON analysis response, including the
processed PNG, numerical results, and intermediate PNG visualizations:

```text
POST /api/process/lab10/frequency_lowpass?analysis=true
```

Without `analysis=true`, the existing PNG response and `X-Image-ID` /
`X-Metadata` headers are retained.

### Upload Example

```bash
curl -F "file=@image.jpg" http://localhost:8000/api/upload
```

### Processing Example

```bash
curl -F "image_id=<IMAGE_ID>" \
     -F 'params={"factor":1.25}' \
     http://localhost:8000/api/process/lab1/brightness \
     --output processed.png
```

### Compare Example

```bash
curl -F "source_image_id=<SOURCE_IMAGE_ID>" \
     -F "result_image_id=<RESULT_IMAGE_ID>" \
     http://localhost:8000/api/compare
```

Comparison metrics are returned only when both images have the same dimensions. The response includes MSE, RMSE, and PSNR; PSNR is `null` for identical images and the `identical` flag is `true`.

---

## Supported Image Formats

- PNG
- JPEG / JPG
- BMP
- WebP

---

## OCR

OCR and text-recognition functionality are not included.

---

## License

This project is provided for educational and image-processing demonstration purposes.
