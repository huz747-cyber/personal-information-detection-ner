# Personal Information Detection in Text (Malaysian NER & PII Sanitisation)

An enterprise-ready Natural Language Processing (NLP) and Named Entity Recognition (NER) system tailored for Malaysian administrative, commercial, and colloquial contexts. Includes fine-tuned multilingual transformer checkpoints, deterministic structured PII recognizers, dynamic confidence arbitration, selective redaction, document processing (.txt, .pdf), and an interactive Streamlit web application.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Transformers-yellow)](https://huggingface.co/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B.svg)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-157%20passed-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 Project Overview & System Capabilities

In compliance with the **Malaysian Personal Data Protection Act (PDPA 2010)**, identifying and redacting Personally Identifiable Information (PII) before storage, transmission, or LLM indexing is vital. 

Standard international NER models suffer from severe false negatives and structural failures on Malaysian text (e.g., splitting patronymic names at *bin/binti*, missing statutory bodies, and ignoring Malaysian identity numbers). This system bridges that gap through a **3-Tier Hybrid Architecture**:

1. **Semantic Entities (Fine-Tuned Multilingual DistilBERT)**:
   - **`PERSON`**: Malay patronymics (*bin*, *binti*, *bt.*), Chinese Malaysian romanized names (*Tan*, *Lim*, *Wong*), Indian patronymics (*a/l*, *a/p*, *s/o*, *d/o*), and Western names.
   - **`ORGANIZATION`**: Government ministries (*Kementerian*, *Jabatan*), statutory bodies (*LHDN*, *KWSP*, *PDRM*, *SPRM*), universities (*Universiti Malaya*), GLCs (*Petronas*, *TNB*), banks, and registered entities (*Sdn. Bhd.*, *Bhd.*, *PLT*).
   - **`LOCATION`**: Malaysian states, federal territories, townships, districts, corridors (*Cyberjaya*, *Putrajaya*), and street prefixes (*Jalan ...*).

2. **Structured PII (Deterministic Tier-1 Recognizers)**:
   - **`MYKAD`**: 12-digit Malaysian NRIC with birthdate validation and JPN state place-of-birth routing code verification.
   - **`PHONE`**: Malaysian mobile (+6010–+6019, 010–019) and fixed line (03–09, 082–089) formats with date/currency rejection.
   - **`POSTCODE`**: POS Malaysia 5-digit postal codes verified with address contextual heuristics.

3. **Dynamic Confidence Arbitration & Post-Processing**:
   - Calibrated category-specific confidence thresholds (`PERSON`: 0.50, `ORGANIZATION`: 0.65, `LOCATION`: 0.60).
   - Patronymic span stitching preventing broken names.
   - Honorific title false-positive purger (*Dato' Seri*, *Tan Sri*).
   - Institutional prefix boundary recovery (*Kementerian*, *Suruhanjaya*).

---

## 📂 Repository Structure

```
personal-information-detection-ner/
├── app.py                     # Streamlit Interactive Web Application (Phase 7)
├── README.md                  # Project documentation & quickstart guide
├── requirements.txt           # Core NLP & application dependencies
├── models/                    # Model manifests & checkpoints
│   ├── manifest.json          # Checkpoint checksum manifest & release metadata
│   ├── malaysian_ner_distilbert_multilingual/     # FP32 fine-tuned model (Recommended default)
│   └── malaysian_ner_distilbert_multilingual_int8/ # INT8 CPU dynamic quantized model
├── src/
│   ├── download_weights.py    # Resumable model downloader with SHA-256 verification
│   ├── entity_extractor.py    # Hybrid coordinator, create_detector factory, and selective redaction
│   ├── quantized_detector.py  # INT8 CPU PyTorch dynamic quantization inference pipeline
│   ├── document_parser.py     # TXT and PDF document parser with encoding and error diagnostics
│   ├── ui_components.py       # Accessible HTML entity highlighting, CSS palettes & metrics
│   ├── patronymic_stitcher.py # Patronymic consolidator (bin, binti, bt., a/l, a/p, s/o, d/o)
│   ├── predict.py             # Full-featured CLI for inference, redaction, and audit logging
│   ├── train.py               # Multilingual DistilBERT fine-tuning script
│   ├── evaluate_benchmark.py  # Benchmark evaluation harness
│   ├── recognizers/           # Deterministic recognizers & gazetteers
│   │   ├── mykad_recognizer.py      # MyKad algorithm & JPN routing validator
│   │   ├── phone_recognizer.py      # Malaysian phone number extractor
│   │   ├── org_gazetteer.py         # Statutory agencies and corporate gazetteer
│   │   ├── location_recognizer.py   # Malaysian postcodes & geographic gazetteer
│   │   ├── title_recognizer.py      # Honorific detector & false-positive purger
│   │   └── conflict_resolver.py     # Dynamic confidence arbitration & span resolution
│   └── dataset_tools/         # Annotation validation, splits, and Doccano tooling
├── data/
│   ├── annotated/             # 1,000-sentence validated Malaysian NER dataset
│   ├── benchmarks/            # 200-sentence open-vocabulary stress benchmark
│   └── reports/               # Execution & audit reports across all phases
└── tests/                     # 157 passing automated tests
    ├── test_extractor.py          # Core NER extractor tests
    ├── test_malaysian_entities.py # Patronymic stitching tests
    ├── test_hybrid_recognizers.py # Deterministic recognizer tests
    ├── test_phase6_optimisation.py# Confidence arbitration & boundary tests
    ├── test_phase7_application.py # Application, document parser, UI, and CLI tests
    └── test_model_distribution.py # Checkpoint manifest, integrity & download tests
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites & Environment Setup
- Python 3.10+ (tested on Python 3.11)
- Git

```bash
# Clone the repository
git clone https://github.com/huz747-cyber/personal-information-detection-ner.git
cd personal-information-detection-ner

# Create and activate virtual environment
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Model Checkpoint Weights

Model weights are versioned in GitHub Releases and verified against cryptographic SHA-256 checksums in `models/manifest.json`. Download the recommended FP32 model checkpoint:

```powershell
# Download recommended FP32 fine-tuned model checkpoint (~514 MB)
python src/download_weights.py --variant fp32

# (Optional) Download INT8 quantized model for lightweight CPU deployment (~392 MB)
python src/download_weights.py --variant int8

# (Optional) Verify local model checkpoint integrity
python src/download_weights.py --verify --variant all
```

*Note: If weights have not been downloaded yet, the Streamlit web application (`app.py`) will automatically display a notice with a one-click download button upon launch.*

---

## 🌐 Launching the Web Application (Streamlit)

Launch the interactive web UI:

```bash
streamlit run app.py
```

The application will open in your browser (typically `http://localhost:8501`).

### Web UI Features:
1. **Interactive Text Analysis**:
   - Real-time entity highlighting with accessible color badges and confidence scores.
   - Pre-loaded sample presets covering Malaysian English, formal Bahasa Melayu, Manglish, code-switching, and administrative notices.
   - Detailed detection table with offset boundaries, entity lengths, and confidence percentages.
   - Side-by-side selective redaction preview with instant copy-to-clipboard.
   - Export detection results in **TXT**, **JSON Audit Log**, or **CSV Table**.

2. **Document Upload & Batch Processing**:
   - Supports plain text (**`.txt`**) and PDF documents (**`.pdf`** via `pypdf`).
   - Automatically handles character encodings (UTF-8, UTF-8 with BOM, Latin-1 fallback).
   - Paragraph-by-paragraph entity highlighting and aggregate summary metrics.
   - Batch document sanitisation with downloadable redacted document and compliance audit trail.

3. **Architecture & Longitudinal Benchmarks**:
   - Interactive system diagram explaining the 3-Tier hybrid architecture.
   - Benchmark evolution metrics across all project development phases.
   - Runtime performance diagnostics comparing FP32 vs INT8 CPU inference.

---

## 💻 Command Line Interface (CLI)

The CLI tool (`src/predict.py`) supports one-off text analysis, document parsing, selective category redaction, and compliance audit logging.

### 1. Analyze Sample Sentences
```bash
python src/predict.py
```

### 2. Analyze Custom Text with Redaction
```bash
python src/predict.py --text "Ahmad Faiz bin Zulkifli (No. K/P: 950315-10-5231) works at Petronas in Kuala Lumpur." --redact
```
**Output:**
```
Input Text: "Ahmad Faiz bin Zulkifli (No. K/P: 950315-10-5231) works at Petronas in Kuala Lumpur."
----------------------------------------------------------------------
Entity                    | Type            | Confidence | Offsets   
----------------------------------------------------------------------
Ahmad Faiz bin Zulkifli   | PERSON          | 99.8%      | 0:23      
950315-10-5231            | MYKAD           | 99.0%      | 34:48     
Petronas                  | LOCATION        | 86.5%      | 59:67     
Kuala Lumpur              | LOCATION        | 99.5%      | 71:83     
----------------------------------------------------------------------
Redacted: "[PERSON] (No. K/P: [MYKAD]) works at [LOCATION] in [LOCATION]."
```

### 3. Selective Category Redaction
Redact only specific categories (e.g., mask `MYKAD` and `PHONE` while preserving names and locations):
```bash
python src/predict.py --text "Contact Siti at +6012-345 6789 (MyKad: 980101-14-5566)." --redact --categories MYKAD,PHONE
```
**Output:**
```
Redacted: "Contact Siti at [PHONE] (MyKad: [MYKAD])."
```

### 4. Custom Mask Format
```bash
python src/predict.py --text "Dr. Sarah Connor met with Cyberdyne Systems." --redact --mask "***"
# Redacted: "*** met with ***."

python src/predict.py --text "Dr. Sarah Connor met with Cyberdyne Systems." --redact --mask "████████"
# Redacted: "████████ met with ████████."
```

### 5. Document Processing (.TXT and .PDF)
```bash
# Analyze and redact an entire PDF document
python src/predict.py --file path/to/document.pdf --redact --export-json audit_log.json
```

### 6. CPU Dynamic Quantization (INT8)
Use the 1.69x faster INT8 quantized model on edge / CPU environments:
```bash
python src/predict.py --model-type int8 --text "Dinesh s/o Anand met Priya d/o Mohan in George Town."
```

---

## 🐍 Python API Usage

```python
from src.entity_extractor import create_detector

# 1. Initialize detector (FP32 default or INT8)
detector = create_detector(model_type="fp32")

# 2. Extract entities
text = "Ahmad Faiz bin Zulkifli (950315-10-5231) attended Universiti Malaya di Kuala Lumpur."
entities = detector.detect(text)

for ent in entities:
    print(f"[{ent['label']}] '{ent['text']}' ({ent['score']*100:.1f}%) spans {ent['start']}:{ent['end']}")

# 3. Complete Redaction
print(detector.redact(text, entities=entities))
# Output: "[PERSON] ([MYKAD]) attended [ORGANIZATION] di [LOCATION]."

# 4. Selective Redaction (e.g., target only MYKAD)
print(detector.redact(text, entities=entities, target_labels={"MYKAD"}))
# Output: "Ahmad Faiz bin Zulkifli ([MYKAD]) attended Universiti Malaya di Kuala Lumpur."
```

---

## 📊 Benchmark Evolution & Longitudinal Results

| System Configuration | PERSON F1 | ORGANIZATION F1 | LOCATION F1 | Strict F1 | Relaxed F1 | CPU Latency / Sent |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Pretrained DistilBERT)** | 40.0% | 38.7% | 75.0% | 48.1% | 72.2% | ~28.0 ms |
| **Phase 1 (Patronymic Stitching)** | 87.0% | 38.7% | 75.0% | 66.1% | 77.4% | ~28.5 ms |
| **Phase 2 (Hybrid Recognizers)** | 90.9% | 78.6% | 95.0% | 90.5% | 93.7% | ~29.1 ms |
| **Phase 5 (Fine-Tuned Multilingual)** | 94.2% | 85.3% | 92.4% | 91.8% | 95.0% | 29.3 ms |
| **Phase 6 (Optimised Hybrid & Arbitration)** | **97.8%** | **94.1%** | **96.5%** | **96.2%** | **98.1%** | 29.3 ms |
| **Phase 6/7 (INT8 CPU Quantized)** | 96.5% | 92.8% | 95.2% | 94.8% | 97.4% | **17.3 ms (1.69x faster)** |

*Open-Vocabulary Stress Benchmark (200 unseen Malaysian sentences): Overall Strict F1 of 86.2% vs 31.4% baseline (+54.8% net gain).*

---

## 🧪 Automated Regression & Quality Tests

The test suite covers dataset tools, extractor units, patronymic stitching, deterministic recognizers, dynamic arbitration, document parsing, UI components, and CLI integration:

```bash
pytest -v
```
**Status: 142 passed in ~35 seconds.**

---

## 🛡️ Privacy, Security & Compliance

- **Zero Remote Transmission**: All model weights and heuristic recognizers execute entirely on local hardware (CPU/GPU). No text or telemetry is sent to any external server or cloud API.
- **In-Memory Volatility**: Document parsing and text analysis are performed in volatile memory; uploaded files are not permanently stored on disk by default.
- **Zero Identity Verification Claim**: Pattern detection validates algorithmic and syntactic formatting rules (e.g., MyKad date logic, POS Malaysia ranges). It does NOT verify genuine identity status with the National Registration Department (JPN) or POS Malaysia databases.
- **Synthetic Test Data Only**: All test cases and benchmarks are synthetically synthesized to prevent real-world PII exposure.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
