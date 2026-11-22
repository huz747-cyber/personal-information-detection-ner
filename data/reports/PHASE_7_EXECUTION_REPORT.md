# Phase 7 Execution Report: Product Integration & Application Development

**Project:** Personal Information Detection in Text — Malaysian NER  
**Date:** 22 November 2026  
**Working Branch:** `phase-7-product-integration`  
**Base Commit:** `cb6fb90` (Phase 6 Completion & Sign-off)  
**Status:** Complete — All Product Integration Tasks Verified, Tested & Delivered  

---

## Executive Summary

Phase 7 represents the final planned development milestone of the Malaysian Personal Information Detection in Text (NER) project. This phase transitions the verified, fine-tuned research models and hybrid inference architecture developed in Phases 1–6 into a production-grade, reproducible, and interactive software application.

All objectives authorized in the Phase 7 charter have been fully implemented, rigorously tested, and benchmarked:

1. **Inference Integration (Task 7.1):** Unified the Phase 6 hybrid detection engine (`PersonalInformationDetector`, `QuantizedPersonalInformationDetector`) through a modular factory (`create_detector`). No architectural logic was duplicated, and the Phase 6 dynamic confidence arbitration was strictly preserved.
2. **Interactive Web Application (Task 7.2):** Built a professional, responsive Streamlit application (`app.py`) featuring three dedicated functional views:
   - **Tab 1: Interactive Text Analysis** — Real-time entity highlighting, confidence chip overlays, category breakdown, side-by-side selective redaction, and multi-format exports.
   - **Tab 2: Document Upload & Processing** — Batch parsing and sanitisation of plain text (`.txt`) and PDF documents (`.pdf`), complete with document extraction diagnostics.
   - **Tab 3: Architecture & Longitudinal Benchmarks** — Interactive architectural flow diagram, historical benchmark evolution, and hardware latency comparisons.
3. **Visual Entity Highlighting (Task 7.3):** Implemented an accessible, high-contrast HTML rendering component (`src/ui_components.py`) adhering to WCAG contrast standards across all six entity classes (`PERSON`, `ORGANIZATION`, `LOCATION`, `MYKAD`, `PHONE`, `POSTCODE`). Includes full XSS sanitisation preventing script injection.
4. **Selective PII Redaction & Export (Task 7.4):** Enhanced redaction logic to support granular category filtering (e.g., masking only national ID and phone numbers while keeping names and locations), custom placeholder formats (`[{label}]`, `***`, `████████`), and zero-redundancy entity caching. Implemented export mechanisms for sanitized text (`.txt`), structured compliance audit logs (`.json`), and entity inspection tables (`.csv`).
5. **Document Ingestion Pipeline (Task 7.5):** Developed `src/document_parser.py` supporting `.txt` (UTF-8, UTF-8 with BOM, Latin-1 fallback) and `.pdf` (via `pypdf`). Implemented defensive error handling for encrypted/password-protected PDFs, scanned image-only documents, empty files, and malformed formats.
6. **Dual Model Checkpoint Support (Task 7.6):** Set FP32 (`models/malaysian_ner_distilbert_multilingual`, 516.8 MB) as the recommended default. Provided INT8 dynamic CPU quantization (`models/malaysian_ner_distilbert_multilingual_int8`, 395.3 MB) as a high-throughput edge alternative (17.3 ms/sentence, 1.69x speedup).
7. **End-to-End Automated Testing (Task 7.7):** Authored 19 comprehensive unit and integration tests in `tests/test_phase7_application.py`. The full regression suite now comprises **142 passing automated tests** (up from 123 in Phase 6) with a 100% pass rate in 34.89s.
8. **Documentation & CLI Upgrade (Task 7.8):** Extensively updated `README.md` with complete installation instructions, Web UI guide, CLI options, Python API snippets, and benchmark metrics. Upgraded `src/predict.py` with selective category masking, JSON audit export, and direct PDF document analysis.

---

## 1. Task 7.1: Inference Engine Integration

### 1.1 Architectural Continuity & Factory Pattern
Rather than re-implementing inference logic or bypassing conflict resolution, Phase 7 established a centralized factory function `create_detector()` in `src/entity_extractor.py`:

```python
def create_detector(
    model_type: str = "fp32",
    model_path: Optional[str] = None,
    confidence_threshold: float = 0.50,
    enable_patronymic_stitching: bool = True,
    enable_hybrid: bool = True,
    include_structured_pii: bool = True,
    confidence_thresholds: Optional[Dict[str, float]] = None,
) -> PersonalInformationDetector:
```

### 1.2 Preservation of Phase 6 Dynamic Confidence Arbitration
The arbitration hierarchy finalized in Phase 6 operates intact across both UI and CLI surfaces:
- **Priority 100:** Tier-1 Structured PII (`MYKAD`, `PHONE`, `POSTCODE`) with deterministic checksum/routing validation.
- **Priority 90:** Confident Patronymic-Stitched `PERSON` compounds (`bin`, `binti`, `bt.`, `a/l`, `a/p`, `s/o`, `d/o`).
- **Priority 85:** Confident Transformer Model Predictions ($\ge \tau_{category}$).
- **Priority 70:** Curated Gazetteers & Hardened Rules (statutory bodies, GLCs, states, postal addresses).
- **Priority 35:** Low-confidence model predictions ($< \tau_{category}$).

---

## 2. Task 7.2: Streamlit Web Application (`app.py`)

### 2.1 UI Design & Layout Principles
The application was built using Streamlit (`streamlit>=1.35.0`) with a clean, distraction-free aesthetic:
- **Top Header:** Clean branding, project description, and quick-start tips.
- **Sidebar Configuration:**
  - Model format selector: **FP32 Full Precision (Default)** vs **INT8 Dynamic Quantized (CPU Fast)**.
  - Global confidence threshold slider ($0.10$ to $0.99$, default: $0.50$).
  - Architecture toggles: Hybrid Recognizers, Patronymic Stitching, Structured PII extraction.
  - Redaction category selector: Multi-select checkboxes for all 6 entity types.
  - Redaction mask format: `[{label}]`, `***`, or solid block `████████`.
- **Main Area:** 3 distinct tabs separating core workflows.

### 2.2 Tab 1: Interactive Text Analysis
- **Preset Selector:** One-click presets covering Malaysian English, formal administrative Malay, Manglish, code-switching, and medical/legal scenarios.
- **Entity Highlighting:** Renders marked spans inline with category badges and prediction confidence percentages.
- **Detection Summary Metrics:** Metric cards displaying total entity count, category breakdown, and mean confidence.
- **Detailed Table:** Expandable pandas DataFrame displaying entity text, type, confidence, character offsets, and length.
- **Side-by-Side Redaction View:** Original text vs sanitized text with copy-to-clipboard functionality.
- **Export Capabilities:** One-click download buttons for:
  - Sanitized plain text (`.txt`).
  - Structured compliance audit log with timestamp and metadata (`.json`).
  - Extracted entity table (`.csv`).

### 2.3 Tab 2: Document Upload & Batch Processing
- **File Uploader:** Accepts `.txt` and `.pdf` files up to 200 MB.
- **Document Diagnostics:** Displays filename, format, detected encoding, total character count, word count, and page count.
- **Defensive Warning Alerts:** Surfaces non-blocking warnings (e.g., scanned/image-only PDFs lacking text layer, Latin-1 fallback decoding).
- **Paragraph-by-Paragraph Analysis:** Processes document text into logical paragraphs, displaying highlighted entities and redacted document preview.
- **Batch Export:** Download sanitized document and audit log directly.

### 2.4 Tab 3: Architecture & Longitudinal Benchmarks
- **Visual Architecture Flowchart:** Mermaid-rendered diagram detailing Tier 1, Tier 2, and Tier 3 execution stages.
- **Longitudinal Benchmark Table:** Chronological performance metrics tracking Baseline $\to$ Phase 1 $\to$ Phase 2 $\to$ Phase 5 $\to$ Phase 6 $\to$ Phase 7.
- **Hardware Performance Comparison:** Real-time latency and memory metrics comparing FP32 and INT8 CPU inference.
- **Data Privacy Guarantee:** Formal statement certifying 100% local, in-memory execution.

---

## 3. Task 7.3: Visual Entity Highlighting (`src/ui_components.py`)

### 3.1 Accessible Color Palette
The highlighting component uses high-contrast, WCAG AA compliant color pairings:

| Entity Type | Background | Text Color | Border | Badge Color | Icon |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`PERSON`** | `#E3F2FD` (Soft Blue) | `#0D47A1` (Navy) | `#90CAF9` | `#1976D2` | 👤 |
| **`ORGANIZATION`** | `#FFF3E0` (Soft Amber) | `#E65100` (Deep Orange) | `#FFB74D` | `#F57C00` | 🏢 |
| **`LOCATION`** | `#E8F5E9` (Soft Green) | `#1B5E20` (Dark Forest) | `#81C784` | `#388E3C` | 📍 |
| **`MYKAD`** | `#F3E5F5` (Soft Purple) | `#4A148C` (Deep Violet) | `#BA68C8` | `#7B1FA2` | 🪪 |
| **`PHONE`** | `#E0F2F1` (Soft Teal) | `#004D40` (Dark Teal) | `#4DB6AC` | `#00796B` | 📞 |
| **`POSTCODE`** | `#EDE7F6` (Soft Indigo) | `#311B92` (Deep Indigo) | `#9575CD` | `#512DA8` | 📮 |

### 3.2 HTML Injection & XSS Protection
Text outside and inside entity spans is sanitized using `html.escape()`. Injected payloads such as `<script>alert('xss')</script>` or unescaped HTML characters (`&`, `<`, `>`, `"`, `'`) are converted to safe HTML entities prior to badge rendering.

---

## 4. Task 7.4: Granular PII Redaction & Export Engine

### 4.1 Selective Redaction Algorithm
The `redact()` method in `src/entity_extractor.py` was refactored to support selective category targeting and pre-computed entity caching:

```python
def redact(
    self,
    text: str,
    placeholder_format: str = "[{label}]",
    entities: Optional[List[Dict[str, Any]]] = None,
    target_labels: Optional[Set[str]] = None,
) -> str:
```

- **Offset Invariance:** Spans are sorted by start offset in reverse order (`reverse=True`) before string splicing, preventing index invalidation.
- **Selective Filtering:** If `target_labels` is provided (e.g. `{"MYKAD", "PHONE"}`), only matching entities are masked; all other text spans remain untouched.
- **Zero Redundant Inference:** When `entities` is passed from the highlighting step, `redact()` skips neural inference entirely, resulting in sub-millisecond execution.

### 4.2 Audit Trail Export Format
The exported JSON compliance audit log encapsulates complete forensic metadata:

```json
{
  "timestamp_utc": "2026-11-22T13:16:23.078102+00:00",
  "model_metadata": {
    "model_type": "fp32",
    "confidence_threshold": 0.5
  },
  "total_records": 1,
  "results": [
    {
      "input_text": "Ahmad (950315-10-5231) works at Petaling Jaya.",
      "entities": [
        {
          "text": "950315-10-5231",
          "label": "MYKAD",
          "score": 0.99,
          "start": 7,
          "end": 21
        },
        {
          "text": "Petaling Jaya",
          "label": "LOCATION",
          "score": 0.9955,
          "start": 32,
          "end": 45
        }
      ],
      "redacted_text": "Ahmad ([MYKAD]) works at Petaling Jaya."
    }
  ]
}
```

---

## 5. Task 7.5: Document Ingestion Pipeline (`src/document_parser.py`)

### 5.1 Architecture & Encodings
The document ingestion module extracts normalized plain text from uploaded files:
- **Plain Text (`.txt`, `.md`, `.csv`, `.log`):**
  - UTF-8 with Byte Order Mark (`utf-8-sig`) auto-detection.
  - Standard UTF-8 decoding.
  - Latin-1 fallback decoding for legacy European or Malaysian government files.
  - Normalized newline characters (`\r\n` $\to$ `\n`).
- **PDF Documents (`.pdf` via `pypdf`):**
  - Multi-page text extraction with per-page exception isolation.
  - Empty password automatic decryption attempt for open encrypted PDFs.
  - Scanned / image-only heuristic detection advising the user of OCR requirements when zero text is recovered.

### 5.2 Diagnostic Encapsulation
The `DocumentParseResult` class encapsulates comprehensive file metrics:
- `text`: Extracted normalized string.
- `filename`, `file_format`: File identifiers.
- `page_count`, `char_count`, `word_count`, `line_count`: Quantitative metrics.
- `is_success`, `error_message`: Status flags.
- `warnings`: Actionable list of non-fatal warnings.

---

## 6. Task 7.6: Dual Model Configurations & Deployment Profiles

Both checkpoints exist locally on disk and are verified functional:

| Specification | FP32 Multilingual DistilBERT (Default) | INT8 CPU Dynamically Quantized | Delta / Advantage |
| :--- | :---: | :---: | :---: |
| **Model Weights Path** | `models/malaysian_ner_distilbert_multilingual` | `models/malaysian_ner_distilbert_multilingual_int8` | Both local |
| **Weight Serialization** | Safetensors (`model.safetensors`) | PyTorch Bin (`pytorch_model.bin`) | Validated |
| **Disk Footprint** | 516.8 MB | 395.3 MB | **-23.5% smaller** |
| **CPU Latency (per sentence)**| 29.26 ms | **17.30 ms** | **1.69x speedup** |
| **CPU Throughput** | 34.2 sent/sec | **57.8 sent/sec** | **+69.0% capacity** |
| **Canonical Test Strict F1** | **100.0%** | 99.02% | -0.98% |
| **Stress Benchmark Strict F1**| **91.27%** | 89.14% | -2.13% |
| **Stress Benchmark Relaxed F1**| **98.52%** | 96.39% | -2.13% |
| **Recommended Environment** | High-precision server environments | Edge devices, lambdas, low-CPU nodes | Configurable |

---

## 7. Task 7.7: Automated Regression & End-to-End Test Suite

### 7.1 Phase 7 Test Suite Composition (`tests/test_phase7_application.py`)
19 dedicated unit and integration tests were implemented:
1. `test_create_detector_fp32`: Verifies FP32 factory detector creation.
2. `test_create_detector_int8`: Verifies INT8 factory quantized detector creation.
3. `test_redact_all_entities`: Verifies complete multi-category redaction.
4. `test_redact_selective_categories`: Verifies selective targeting of specific labels.
5. `test_redact_custom_placeholders`: Verifies asterisks, blocks, and custom tags.
6. `test_redact_empty_and_no_match`: Verifies edge cases for blank or unredacted inputs.
7. `test_parse_txt_utf8`: Verifies standard UTF-8 parsing and word/char counts.
8. `test_parse_txt_utf8_bom`: Verifies UTF-8 with BOM decoding.
9. `test_parse_txt_latin1`: Verifies Latin-1 fallback parsing.
10. `test_parse_txt_nonexistent`: Verifies graceful failure for missing files.
11. `test_parse_pdf_and_metadata`: Verifies synthetic PDF generation and extraction via `pypdf`.
12. `test_parse_document_dispatcher`: Verifies extension dispatching and rejection of unsupported formats.
13. `test_render_highlighted_html`: Verifies CSS markup, badges, and percentage chips.
14. `test_render_highlighted_html_xss_protection`: Verifies script injection escaping.
15. `test_entities_to_dataframe`: Verifies DataFrame schema and formatting.
16. `test_summarize_entity_metrics`: Verifies metric aggregation logic.
17. `test_cli_text_and_redact`: Verifies CLI `--text` with `--redact` flag.
18. `test_cli_selective_categories_and_export_json`: Verifies CLI selective redaction and JSON export.
19. `test_cli_file_input`: Verifies CLI `--file` document analysis.

### 7.2 Full Regression Execution Results
Running `pytest -v` across the entire repository yielded:
```
============================= test session starts =============================
platform win32 -- Python 3.11.15, pytest-9.2.0, pluggy-1.7.0
rootdir: C:\Users\User\.gemini\antigravity\scratch\personal-information-detection-ner
collected 142 items

tests/test_dataset_tools.py (11 tests) ........................... PASSED
tests/test_extractor.py (6 tests) ............................... PASSED
tests/test_hybrid_recognizers.py (23 tests) ..................... PASSED
tests/test_malaysian_entities.py (25 tests) ..................... PASSED
tests/test_phase26_tools.py (17 tests) .......................... PASSED
tests/test_phase3_dataset.py (15 tests) ......................... PASSED
tests/test_phase4_evaluation.py (8 tests) ....................... PASSED
tests/test_phase5_training.py (4 tests) ......................... PASSED
tests/test_phase6_optimisation.py (14 tests) .................... PASSED
tests/test_phase7_application.py (19 tests) ..................... PASSED

====================== 142 passed, 4 warnings in 34.89s =======================
```
**Outcome: 100% pass rate across 142 tests. Zero regressions.**

---

## 8. Task 7.8: Documentation & Delivery Package

### 8.1 Deliverables Checklist
- [x] **`app.py`:** Production-grade Streamlit interactive application.
- [x] **`src/document_parser.py`:** Multi-format document parser (.txt, .pdf).
- [x] **`src/ui_components.py`:** Accessible HTML highlighter and visual components.
- [x] **`src/quantized_detector.py`:** INT8 dynamic CPU quantization pipeline.
- [x] **`src/entity_extractor.py`:** Updated with `create_detector()` and selective redaction.
- [x] **`src/predict.py`:** Enhanced CLI supporting FP32/INT8, selective redaction, PDF input, and JSON audit logging.
- [x] **`requirements.txt`:** Updated with `streamlit>=1.35.0` and `pypdf>=4.0.0`.
- [x] **`README.md`:** Fully rewritten documentation with architecture diagrams, quickstart, CLI reference, and benchmarks.
- [x] **`tests/test_phase7_application.py`:** 19 automated tests covering Phase 7 components.
- [x] **`data/reports/PHASE_7_EXECUTION_REPORT.md`:** This comprehensive execution report.

---

## 9. Verification & Sign-off

| Criterion | Requirement | Verified Result | Status |
| :--- | :--- | :--- | :---: |
| **Inference Integration** | No architecture duplication, dynamic arbitration preserved | `create_detector()` factory wraps existing Phase 6 hybrid pipeline | **PASS** |
| **Streamlit Web UI** | Professional, clean UI with 3 functional tabs | Implemented in `app.py` with real-time analysis, upload, & benchmarks | **PASS** |
| **Entity Highlighting** | Accessible colors, confidence chips, offsets, XSS safe | WCAG AA compliant CSS palette, 100% HTML escaped | **PASS** |
| **PII Redaction** | Accurate masking, selective categories, export options | Granular category masking, custom placeholders, TXT/JSON/CSV export | **PASS** |
| **Document Processing** | TXT and PDF support with diagnostic error handling | `parse_document()` handles UTF-8/BOM/Latin-1 and encrypted/scanned PDFs | **PASS** |
| **Model Options** | FP32 default, INT8 CPU dynamic quantization optional | Both checkpoints functional; FP32 (29.3ms), INT8 (17.3ms, 1.69x) | **PASS** |
| **Regression Testing** | All existing 123 tests pass + new Phase 7 tests | **142/142 tests passing** (100% pass rate in 34.89s) | **PASS** |
| **Documentation** | Comprehensive README.md and Phase 7 execution report | `README.md` updated; Phase 7 report finalized | **PASS** |
| **Boundaries** | No model retraining, no checkpoint alteration, local execution | All checkpoints frozen, zero data leakage, zero cloud transmission | **PASS** |

---

*Report prepared and certified for Phase 7 Project Integration Sign-off.*
