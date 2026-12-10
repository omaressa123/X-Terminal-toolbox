# Initial implementation audit

This audit records the repository state before the requested feature work.

## Inspection scope

- Backend: FastAPI application and its single existing backend test module.
- Frontend: static HTML, CSS, and vanilla JavaScript; operations and their input controls are generated from the backend lab registry.
- Storage: uploaded images are kept in an in-memory Python dictionary; there is no database.
- Existing API: health, labs, upload, image metadata, image comparison, and binary PNG processing routes.
- PDF references found beside the project: the supplied image-processing lecture PDFs, two short theory/code PDFs, and the 4th-edition Digital Image Processing textbook. The relevant lecture material covers spatial filtering, frequency-domain filtering, morphology, segmentation, and Huffman compression. The implementation uses the lecture definitions/examples for these topics.
- Baseline validation: the three existing backend unit tests passed.

## 1. Already implemented

- Existing toolbox operations: grayscale, invert, sepia, brightness, contrast, saturation, gamma, CLAHE, histogram equalization, sharpen, unsharp mask, Gaussian blur, median blur, bilateral filtering, NLM denoising, Wiener deblur, averaging smoothing, emboss, Canny, image rotation/crop/collage, text and rectangle drawing, salt-and-pepper noise, auto enhancement, and inpainting.
- Basic spatial low/high-pass filtering and combined Sobel magnitude.
- Image upload/decode, in-memory image storage, image metadata, result PNG encoding, and source/result MSE, RMSE, and PSNR comparison.
- Frontend upload/drag-drop, backend-driven operation navigation and parameter controls, original/result previews, comparison slider, logs, metrics panel, and result download.

## 2. Partially implemented / needs improvement

- **Sobel:** only the combined magnitude is exposed; horizontal, vertical, and diagonal responses, signed response visualization, and explicit min/max normalization are absent.
- **High-pass filtering:** only spatial Gaussian subtraction is present; there is no direct image normalization or thresholding operation.
- **Median filter:** exists as a Pillow operation, but there are no minimum/maximum filters or an option to ignore padding while preserving border pixels.
- **Frequency processing:** spatial Gaussian low-pass is present, but not the DFT/IDFT workflow, ideal frequency-domain filters, or intermediate spectrum visualizations.
- **Image comparison:** reports source/result error metrics but does not support compression metrics or comparison galleries.

## 3. Not implemented / needs development

- Laplacian filtering and configurable spatial normalization/thresholding.
- Directional Sobel (Gx, Gy, Gd) and combined edge visualizations.
- DFT preparation, optimal-size padding, frequency shifting, ideal low-pass mask, filtering, IDFT, and intermediate visualizations.
- Threshold-based and iterative threshold selection, edge-based segmentation, region-based segmentation, and 4-connected configurable-seed region growing.
- Minimum and maximum order-statistics filters, plus explicit valid-neighborhood processing with unchanged borders.
- Binary conversion, configurable structuring elements, erosion, dilation, gradient, opening, and closing.
- Actual lossless Huffman encode/decode and lossy quantize-plus-Huffman reconstruction, with histograms, probabilities, codes, CR, MSE, RMSE, and PSNR.
- Frontend controls and views for these missing features and their intermediate/result images.

## Baseline behavior and constraints

- Existing operations return `image/png`; their route and response behavior must remain compatible.
- The frontend can generate number, slider, select, text, and checkbox controls from lab metadata.
- PDF examples include iterative thresholding of a 5x5 grayscale matrix, 4-neighbor region growing with seed `(4, 5)` and absolute intensity difference `<= 5`, ideal circular low-pass filtering, preserve-border order-statistics filtering, binary morphology definitions, and a Huffman histogram/probability example.
- The printed iterative-threshold example contains an arithmetic inconsistency: its displayed low-class pixels average 97.5 (not the printed 91), so the implementation follows the displayed matrix and threshold equation, yielding 158.75 rather than the slide's stated 156.
