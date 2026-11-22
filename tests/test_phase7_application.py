"""
Dedicated Unit and Integration Tests for Phase 7: Product Integration & Application Development.

Tests:
    1. Factory Model Loading (FP32 & INT8 Quantized Detector Creation).
    2. Selective Category PII Redaction & Custom Placeholder Masking.
    3. Document Parsing (TXT with UTF-8/BOM/Latin-1, PDF generation & extraction, Error Handling).
    4. UI Components (Visual Entity Highlighting, XSS Escaping, Metrics Summarisation).
    5. CLI Integration End-to-End (src/predict.py with args, selective categories, and JSON export).
"""

import codecs
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import pytest

# Add src to sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from entity_extractor import PersonalInformationDetector, create_detector  # noqa: E402
from quantized_detector import QuantizedPersonalInformationDetector  # noqa: E402
from document_parser import (  # noqa: E402
    DocumentParseResult,
    parse_document,
    parse_pdf,
    parse_txt,
)
from ui_components import (  # noqa: E402
    ENTITY_PALETTE,
    ENTITY_COLORS,
    entities_to_dataframe,
    render_highlighted_html,
    summarize_entity_metrics,
)


# =========================================================================
# 1. Model Factory & Detector Creation Tests
# =========================================================================

def test_create_detector_fp32() -> None:
    """Verifies that create_detector creates an FP32 PersonalInformationDetector."""
    detector = create_detector(model_type="fp32")
    assert isinstance(detector, PersonalInformationDetector)
    # Perform quick detection on structured PII
    text = "Sila hubungi +6012-345 6789."
    entities = detector.detect(text)
    assert any(e["label"] == "PHONE" for e in entities)


def test_create_detector_int8() -> None:
    """Verifies that create_detector creates an INT8 QuantizedPersonalInformationDetector."""
    int8_dir = REPO_ROOT / "models" / "malaysian_ner_distilbert_multilingual_int8"
    if not int8_dir.exists():
        pytest.skip("INT8 model checkpoint not present on disk.")

    detector = create_detector(model_type="int8")
    assert isinstance(detector, QuantizedPersonalInformationDetector)
    text = "Sila hubungi +6012-345 6789."
    entities = detector.detect(text)
    assert any(e["label"] == "PHONE" for e in entities)


# =========================================================================
# 2. Selective Category Redaction & Masking Tests
# =========================================================================

@pytest.fixture(scope="module")
def shared_detector() -> PersonalInformationDetector:
    """Fixture providing a lightweight or fine-tuned detector instance."""
    return create_detector(model_type="fp32")


def test_redact_all_entities(shared_detector: PersonalInformationDetector) -> None:
    """Verifies complete redaction of all detected entities."""
    text = "Ahmad (No. K/P: 950315-10-5231) tinggal di George Town."
    entities = [
        {"text": "Ahmad", "label": "PERSON", "score": 0.95, "start": 0, "end": 5},
        {"text": "950315-10-5231", "label": "MYKAD", "score": 0.99, "start": 16, "end": 30},
        {"text": "George Town", "label": "LOCATION", "score": 0.92, "start": 43, "end": 54},
    ]
    redacted = shared_detector.redact(text, entities=entities)
    assert redacted == "[PERSON] (No. K/P: [MYKAD]) tinggal di [LOCATION]."


def test_redact_selective_categories(shared_detector: PersonalInformationDetector) -> None:
    """Verifies selective redaction targeting only specified entity categories."""
    text = "Ahmad (No. K/P: 950315-10-5231) tinggal di George Town."
    entities = [
        {"text": "Ahmad", "label": "PERSON", "score": 0.95, "start": 0, "end": 5},
        {"text": "950315-10-5231", "label": "MYKAD", "score": 0.99, "start": 16, "end": 30},
        {"text": "George Town", "label": "LOCATION", "score": 0.92, "start": 43, "end": 54},
    ]

    # Target ONLY MYKAD
    redacted_mykad = shared_detector.redact(text, entities=entities, target_labels={"MYKAD"})
    assert redacted_mykad == "Ahmad (No. K/P: [MYKAD]) tinggal di George Town."

    # Target ONLY PERSON and LOCATION
    redacted_per_loc = shared_detector.redact(
        text, entities=entities, target_labels={"PERSON", "LOCATION"}
    )
    assert redacted_per_loc == "[PERSON] (No. K/P: 950315-10-5231) tinggal di [LOCATION]."


def test_redact_custom_placeholders(shared_detector: PersonalInformationDetector) -> None:
    """Verifies redaction using custom placeholder masks."""
    text = "Call 012-3456789 today."
    entities = [{"text": "012-3456789", "label": "PHONE", "score": 0.99, "start": 5, "end": 16}]

    # Asterisks
    red_asterisk = shared_detector.redact(text, placeholder_format="***", entities=entities)
    assert red_asterisk == "Call *** today."

    # Solid block
    red_block = shared_detector.redact(text, placeholder_format="████████", entities=entities)
    assert red_block == "Call ████████ today."

    # Custom tag
    red_tag = shared_detector.redact(text, placeholder_format="<CONFIDENTIAL-{label}>", entities=entities)
    assert red_tag == "Call <CONFIDENTIAL-PHONE> today."


def test_redact_empty_and_no_match(shared_detector: PersonalInformationDetector) -> None:
    """Verifies redaction behaviour on empty text or no matching labels."""
    assert shared_detector.redact("") == ""
    assert shared_detector.redact("Normal text with no PII.", entities=[]) == "Normal text with no PII."

    # Target label not present
    entities = [{"text": "Kuala Lumpur", "label": "LOCATION", "score": 0.99, "start": 0, "end": 12}]
    res = shared_detector.redact("Kuala Lumpur", entities=entities, target_labels={"PERSON"})
    assert res == "Kuala Lumpur"


# =========================================================================
# 3. Document Parser Tests
# =========================================================================

def test_parse_txt_utf8(tmp_path: Path) -> None:
    """Verifies reading standard UTF-8 text files."""
    file_path = tmp_path / "sample_utf8.txt"
    content = "Ahmad Faiz bin Zulkifli tinggal di Petaling Jaya.\nNo. Telefon: +6012-345 6789."
    file_path.write_text(content, encoding="utf-8")

    result = parse_txt(file_path)
    assert result.success is True
    assert result.file_type == "txt"
    assert result.text == content
    assert result.char_count == len(content)
    assert result.word_count == 12
    assert result.line_count == 2


def test_parse_txt_utf8_bom(tmp_path: Path) -> None:
    """Verifies reading UTF-8 files with Byte Order Mark (BOM)."""
    file_path = tmp_path / "sample_bom.txt"
    content = "Kavitha a/p Subramaniam di Universiti Malaya."
    with open(file_path, "wb") as f:
        f.write(codecs.BOM_UTF8 + content.encode("utf-8"))

    result = parse_txt(file_path)
    assert result.success is True
    assert result.text == content


def test_parse_txt_latin1(tmp_path: Path) -> None:
    """Verifies fallback encoding support for Latin-1 files."""
    file_path = tmp_path / "sample_latin1.txt"
    content = "Café résumé naïve."
    file_path.write_bytes(content.encode("latin-1"))

    result = parse_txt(file_path)
    assert result.success is True
    assert "Café" in result.text


def test_parse_txt_nonexistent(tmp_path: Path) -> None:
    """Verifies graceful failure on missing file."""
    fake_path = tmp_path / "does_not_exist.txt"
    result = parse_txt(fake_path)
    assert result.success is False
    assert "does not exist" in result.error


def test_parse_pdf_and_metadata(tmp_path: Path) -> None:
    """Verifies PDF document parsing with pypdf."""
    from pypdf import PdfWriter

    pdf_path = tmp_path / "test_document.pdf"
    writer = PdfWriter()
    # Add a blank page
    writer.add_blank_page(width=72 * 8.5, height=72 * 11)
    with open(pdf_path, "wb") as f:
        writer.write(f)

    result = parse_pdf(pdf_path)
    assert result.success is True
    assert result.file_type == "pdf"
    assert result.page_count == 1
    assert result.metadata["page_count"] == 1


def test_parse_document_dispatcher(tmp_path: Path) -> None:
    """Verifies parse_document dispatches appropriately by extension."""
    txt_path = tmp_path / "doc.txt"
    txt_path.write_text("Hello world", encoding="utf-8")
    assert parse_document(txt_path).file_type == "txt"

    unsupported = tmp_path / "doc.unknown"
    unsupported.write_text("Test", encoding="utf-8")
    res = parse_document(unsupported)
    assert res.success is False
    assert "Unsupported file format" in res.error


# =========================================================================
# 4. UI Components Tests
# =========================================================================

def test_render_highlighted_html() -> None:
    """Verifies HTML entity highlighting and CSS span generation."""
    text = "Dato' Seri Dr. Wan Azizah melawat Hospital Kuala Lumpur."
    per_start = text.find("Wan Azizah")
    per_end = per_start + len("Wan Azizah")
    org_start = text.find("Hospital Kuala Lumpur")
    org_end = org_start + len("Hospital Kuala Lumpur")

    entities = [
        {"text": "Wan Azizah", "label": "PERSON", "score": 0.985, "start": per_start, "end": per_end},
        {"text": "Hospital Kuala Lumpur", "label": "ORGANIZATION", "score": 0.942, "start": org_start, "end": org_end},
    ]

    html = render_highlighted_html(text, entities)
    assert "<div style=" in html
    assert "Wan Azizah" in html
    assert "PERSON" in html
    assert "98.5%" in html
    assert "Hospital Kuala Lumpur" in html
    assert "ORGANIZATION" in html
    assert "94.2%" in html


def test_render_highlighted_html_xss_protection() -> None:
    """Verifies XSS escaping inside original text."""
    text = "<script>alert('pwned');</script> & Siti binti Ahmad"
    entities = [
        {"text": "Siti binti Ahmad", "label": "PERSON", "score": 0.99, "start": 35, "end": 51}
    ]
    html = render_highlighted_html(text, entities)
    assert "<script>" not in html
    assert "&lt;script&gt;alert(&#x27;pwned&#x27;);&lt;/script&gt;" in html
    assert "&amp;" in html


def test_entities_to_dataframe() -> None:
    """Verifies DataFrame conversion format."""
    entities = [
        {"text": "Ahmad", "label": "PERSON", "score": 0.95123, "start": 0, "end": 5, "source": "model"},
        {"text": "Petronas", "label": "ORGANIZATION", "score": 0.99, "start": 10, "end": 18, "source": "gazetteer"},
    ]
    df = entities_to_dataframe(entities)
    assert len(df) == 2
    assert list(df.columns) == ["Entity Text", "Category", "Confidence", "Offsets", "Length"]
    assert df.iloc[0]["Confidence"] == "95.12%"
    assert df.iloc[1]["Confidence"] == "99.00%"


def test_summarize_entity_metrics() -> None:
    """Verifies metric aggregation by category."""
    entities = [
        {"text": "Ahmad", "label": "PERSON", "score": 0.90},
        {"text": "Siti", "label": "PERSON", "score": 0.80},
        {"text": "Petronas", "label": "ORGANIZATION", "score": 0.95},
    ]
    metrics = summarize_entity_metrics(entities)
    assert metrics["TOTAL"] == 3
    assert metrics["PERSON"] == 2
    assert metrics["ORGANIZATION"] == 1
    assert metrics["AVG_CONFIDENCE"] == pytest.approx(88.33, abs=0.1)


# =========================================================================
# 5. CLI Integration End-to-End Tests
# =========================================================================

def test_cli_text_and_redact() -> None:
    """Tests python src/predict.py --text '...' --redact end-to-end."""
    cmd = [
        sys.executable,
        str(SRC_DIR / "predict.py"),
        "--text",
        "Siti binti Osman tinggal di Petaling Jaya.",
        "--redact",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert res.returncode == 0
    assert "Redacted:" in res.stdout
    assert "[LOCATION]" in res.stdout


def test_cli_selective_categories_and_export_json(tmp_path: Path) -> None:
    """Tests CLI selective category redaction and JSON export."""
    audit_file = tmp_path / "cli_audit.json"
    cmd = [
        sys.executable,
        str(SRC_DIR / "predict.py"),
        "--text",
        "Ahmad (950315-10-5231) works at Petaling Jaya.",
        "--redact",
        "--categories",
        "MYKAD",
        "--export-json",
        str(audit_file),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert res.returncode == 0
    assert audit_file.exists()

    with open(audit_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["total_records"] == 1
    assert data["model_metadata"]["model_type"] == "fp32"
    result_record = data["results"][0]
    assert "Ahmad ([MYKAD]) works at Petaling Jaya." in result_record["redacted_text"]


def test_cli_file_input(tmp_path: Path) -> None:
    """Tests CLI document analysis via --file."""
    doc_file = tmp_path / "input_test.txt"
    doc_file.write_text("Sila hubungi +6012-345 6789 segera.", encoding="utf-8")

    cmd = [
        sys.executable,
        str(SRC_DIR / "predict.py"),
        "--file",
        str(doc_file),
        "--redact",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert res.returncode == 0
    assert "Analyzing 1 paragraph(s)" in res.stdout
    assert "[PHONE]" in res.stdout
