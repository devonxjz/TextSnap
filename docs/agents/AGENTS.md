# Repository Guidelines

This project specifies a CPU-based Vietnamese and English OCR web app.

## Project Index

| Task | Reference |
| --- | --- |
| Start or review implementation | [OCR requirements and acceptance criteria](../overview/SPEC.md) |
| Plan work or implement a sprint | [Sprint index, dependencies, and acceptance checks](../overview/SPRINTS.md) |
| Change module boundaries, upload handling, or deployment | [Application architecture](../overview/ARCHITECTURE.md) |
| Implement or verify the web UI | [Desktop upload](../design/desktop-upload.png) · [Desktop results](../design/desktop-result.png) · [Mobile](../design/mobile.png) |
| Run OCR benchmarks or verify datasets | [Benchmark and dataset requirements](../overview/SPRINTS.md#quy-tắc-kiểm-thử-và-dữ-liệu) |

## Project Structure

The repository currently contains documentation and design assets. As implementation begins, place FastAPI routes and image decoding in `app/`, OCR stages in `app/ocr/`, and browser code in `app/web/`. Keep upload and benchmark code on the same OCR pipeline. Put evaluation scripts in `scripts/` and tests in `tests/`. Use local `weights/` and `data/` directories for model files and datasets and exclude them from version control.

## Development Commands

Run these from the project root once the implementation and its dependencies are in place.

- `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000` starts the local web app.
- `python -m pytest` runs the test suite. Pass a path such as `tests/test_api.py` to run focused tests.
- `python -m scripts.benchmark_ocr` runs the planned CPU benchmark. Use the script's dataset and model options once defined.

For documentation changes, open edited Markdown files and verify relative links against the repository.

## Coding and Testing

Use four-space Python indentation, `snake_case` for functions and variables, and typed public interfaces. Use descriptive browser handler names such as `handleImageSelect`. Keep file validation and HTTP handling separate from OCR logic. Get approval before adding or upgrading dependencies.

Write `test_*.py` tests first for parsing, input validation, branching logic, and meaningful API or security-sensitive changes. For bug fixes, reproduce the failure with an automated check, inspect affected callers, then confirm the check passes. Use small fixtures for routine tests. Record CPU timings and OCR quality separately when changing image processing or model behavior.

For OCR acceptance, run both pinned [Hugging Face test datasets](../overview/SPEC.md#dữ-liệu-test-trên-hugging-face) from local downloads with the final CPU configuration. Run `dataset/` as a separate local test. The current 500 files are byte-for-byte copies of the Hugging Face scene test images, so report the local run as a duplicate of that test set. Keep the labeled Vietnamese and English document evaluation separate from ICDAR. Use validation data for configuration selection.

## Commits and Pull Requests

Use short imperative commit subjects, such as `Validate uploaded image dimensions`. Explain the change and how you verified it, link the related issue when available, and include screenshots for UI changes. Call out changes to input validation or other security-sensitive behavior. Keep credentials and private documents out of commits and logs. Get explicit approval before destructive operations.
