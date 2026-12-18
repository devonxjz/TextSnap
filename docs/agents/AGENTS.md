# Repository Guidelines

This project is a CPU-based Vietnamese and English OCR web app. Documentation is in Vietnamese; start at [docs/README.md](../README.md).

## Project Index

| Task | Reference |
| --- | --- |
| Start or review implementation | [Image processing steps](../01_tien_xu_ly_anh.md) · [Original spec (archive)](../plan/SPEC.md) |
| Plan work or implement a sprint | [Sprint plan (archive)](../plan/SPRINTS.md) |
| Change module boundaries, upload handling, or deployment | [Architecture and API](../02_kien_truc_va_luong.md) |
| Implement or verify the web UI | [Desktop upload](../images/ui/desktop-upload.png) · [Desktop results](../images/ui/desktop-result.png) · [Mobile](../images/ui/mobile-result.png) |
| Run OCR benchmarks or verify datasets | [Evaluation](../06_danh_gia.md) · [Datasets](../04_dataset.md) |

## Project Structure

Place FastAPI routes and image decoding in `app/`, OCR stages in `app/ocr/`, and browser code in `app/web/`. Keep upload and benchmark code on the same OCR pipeline. Put evaluation scripts in `scripts/` and tests in `tests/`. Use local `weights/` and `data/` directories for model files and datasets and exclude them from version control.

## Development Commands

Run these from the project root.

- `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000` starts the local web app.
- `python -m pytest` runs the test suite. Pass a path such as `tests/test_api.py` to run focused tests.
- `python -m scripts.benchmark_ocr` runs the CPU benchmark; see `--help` for dataset and model options.

For documentation changes, open edited Markdown files and verify relative links against the repository.

## Coding and Testing

Use four-space Python indentation, `snake_case` for functions and variables, and typed public interfaces. Use descriptive browser handler names such as `handleImageSelect`. Keep file validation and HTTP handling separate from OCR logic. Get approval before adding or upgrading dependencies.

Write `test_*.py` tests first for parsing, input validation, branching logic, and meaningful API or security-sensitive changes. For bug fixes, reproduce the failure with an automated check, inspect affected callers, then confirm the check passes. Use small fixtures for routine tests. Record CPU timings and OCR quality separately when changing image processing or model behavior.

For OCR acceptance, run both pinned [Hugging Face test datasets](../04_dataset.md#41-tổng-hợp-các-bộ-dữ-liệu) from local downloads with the final CPU configuration. Run `dataset/` as a separate local test. The current 500 files are byte-for-byte copies of the Hugging Face scene test images, so report the local run as a duplicate of that test set. Keep the labeled Vietnamese and English document evaluation separate from ICDAR. Use validation data for configuration selection.

## Commits and Pull Requests

Use short imperative commit subjects, such as `Validate uploaded image dimensions`. Explain the change and how you verified it, link the related issue when available, and include screenshots for UI changes. Call out changes to input validation or other security-sensitive behavior. Keep credentials and private documents out of commits and logs. Get explicit approval before destructive operations.
