"""
Unit and Integration Tests for Model Distribution, Checkpoint Integrity, and Download Manager.
"""

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure src is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from download_weights import (  # noqa: E402
    ChecksumMismatchError,
    ManifestNotFoundError,
    compute_sha256,
    download_file,
    download_variant,
    format_bytes,
    load_manifest,
    verify_checkpoint,
)
from entity_extractor import (  # noqa: E402
    ModelCheckpointNotFoundError,
    PersonalInformationDetector,
    check_model_weights_available,
    create_detector,
)


EXPECTED_FP32_SHA256 = "5c34d6c337f5c8ec40273d31608135eda0deee26f1e977f8c83e8a69e660518e"
EXPECTED_FP32_SIZE = 538970204
EXPECTED_INT8_SHA256 = "72a76b379759d647f2e1cd76ab976a12021e790ade2f32b449f223b8d0b59983"
EXPECTED_INT8_SIZE = 411610083


class TestManifestIntegrity:
    """Verifies manifest schema and checksum alignment."""

    def test_manifest_loads_and_schema_valid(self) -> None:
        manifest = load_manifest(repo_root=REPO_ROOT)
        assert manifest.get("schema_version") == "1.0"
        assert manifest.get("model_version") == "v1.0.0"
        assert "variants" in manifest
        assert "fp32" in manifest["variants"]
        assert "int8" in manifest["variants"]

    def test_manifest_fp32_specs(self) -> None:
        manifest = load_manifest(repo_root=REPO_ROOT)
        fp32 = manifest["variants"]["fp32"]
        assert fp32["name"] == "malaysian_ner_distilbert_multilingual"
        assert fp32["primary_weights"] == "model.safetensors"

        files = {f["filename"]: f for f in fp32["files"]}
        assert "model.safetensors" in files
        assert files["model.safetensors"]["size_bytes"] == EXPECTED_FP32_SIZE
        assert files["model.safetensors"]["sha256"].lower() == EXPECTED_FP32_SHA256

    def test_manifest_int8_specs(self) -> None:
        manifest = load_manifest(repo_root=REPO_ROOT)
        int8 = manifest["variants"]["int8"]
        assert int8["name"] == "malaysian_ner_distilbert_multilingual_int8"
        assert int8["primary_weights"] == "pytorch_model.bin"

        files = {f["filename"]: f for f in int8["files"]}
        assert "pytorch_model.bin" in files
        assert files["pytorch_model.bin"]["size_bytes"] == EXPECTED_INT8_SIZE
        assert files["pytorch_model.bin"]["sha256"].lower() == EXPECTED_INT8_SHA256


class TestCheckpointVerification:
    """Tests verify_checkpoint functionality with valid, missing, and corrupted files."""

    def test_verify_real_checkpoints(self) -> None:
        # Existing repo checkpoints must verify 100%
        valid_fp32, errors_fp32 = verify_checkpoint("fp32", repo_root=REPO_ROOT)
        assert valid_fp32 is True, f"FP32 verification failed: {errors_fp32}"
        assert len(errors_fp32) == 0

        valid_int8, errors_int8 = verify_checkpoint("int8", repo_root=REPO_ROOT)
        assert valid_int8 is True, f"INT8 verification failed: {errors_int8}"
        assert len(errors_int8) == 0

    def test_verify_missing_file_in_temp_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            # Write minimal manifest
            models_dir = tmp_root / "models"
            models_dir.mkdir(parents=True)
            manifest = {
                "variants": {
                    "fp32": {
                        "files": [
                            {
                                "filename": "model.safetensors",
                                "relative_path": "models/test/model.safetensors",
                                "size_bytes": 100,
                                "sha256": "abc",
                            }
                        ]
                    }
                }
            }
            valid, errors = verify_checkpoint("fp32", manifest=manifest, repo_root=tmp_root)
            assert valid is False
            assert any("Missing file" in e for e in errors)

    def test_verify_checksum_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            target = tmp_root / "models" / "test" / "model.safetensors"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"corrupt data content")

            manifest = {
                "variants": {
                    "fp32": {
                        "files": [
                            {
                                "filename": "model.safetensors",
                                "relative_path": "models/test/model.safetensors",
                                "size_bytes": len(b"corrupt data content"),
                                "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
                            }
                        ]
                    }
                }
            }
            valid, errors = verify_checkpoint("fp32", manifest=manifest, repo_root=tmp_root)
            assert valid is False
            assert any("SHA-256 mismatch" in e for e in errors)


class TestDownloaderOperations:
    """Tests file download, local copying, checksum enforcement, and atomic placement."""

    def test_compute_sha256(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"Malaysian PII NER Project 2026")
            tpath = Path(tf.name)
        try:
            expected = hashlib.sha256(b"Malaysian PII NER Project 2026").hexdigest()
            assert compute_sha256(tpath) == expected
        finally:
            if tpath.exists():
                tpath.unlink()

    def test_format_bytes(self) -> None:
        assert format_bytes(500) == "500 B"
        assert format_bytes(2048) == "2.0 KB"
        assert format_bytes(538970204) == "514.0 MB"
        assert format_bytes(1073741824 * 2) == "2.00 GB"

    def test_download_from_local_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            source_file = tmp_path / "source.bin"
            dest_file = tmp_path / "dest" / "target.bin"

            content = b"Simulated Model Weights Binary 12345"
            source_file.write_bytes(content)
            sha = hashlib.sha256(content).hexdigest()

            download_file(
                url="http://mock.example.com/file",
                dest_path=dest_file,
                expected_sha256=sha,
                expected_size=len(content),
                local_source=source_file,
                quiet=True,
            )

            assert dest_file.exists()
            assert dest_file.read_bytes() == content

    def test_download_rejects_corrupted_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            source_file = tmp_path / "corrupt_source.bin"
            dest_file = tmp_path / "dest" / "target.bin"

            content = b"Corrupted content"
            source_file.write_bytes(content)

            with pytest.raises(ChecksumMismatchError):
                download_file(
                    url="http://mock.example.com/file",
                    dest_path=dest_file,
                    expected_sha256="ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
                    expected_size=len(content),
                    local_source=source_file,
                    quiet=True,
                )

            # Assert destination was not written and temp file cleaned up
            assert not dest_file.exists()
            assert not (dest_file.with_suffix(dest_file.suffix + ".tmp")).exists()

    def test_mocked_http_download(self) -> None:
        content = b"Mocked HTTP weight stream for test"
        sha = hashlib.sha256(content).hexdigest()

        class MockResponse:
            def __init__(self) -> None:
                self.bio = io.BytesIO(content)
                self.headers = {"Content-Length": str(len(content))}

            def read(self, amt: int = -1) -> bytes:
                return self.bio.read(amt)

            def getcode(self) -> int:
                return 200

        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "output.safetensors"
            with patch("urllib.request.urlopen", return_value=MockResponse()):
                download_file(
                    url="https://mock.example.com/output.safetensors",
                    dest_path=dest,
                    expected_sha256=sha,
                    expected_size=len(content),
                    quiet=True,
                )
            assert dest.exists()
            assert dest.read_bytes() == content


class TestModelLoaderSafety:
    """Verifies that missing checkpoints raise ModelCheckpointNotFoundError and never fall back silently."""

    def test_check_model_weights_available_real_with_checksum(self) -> None:
        fp32_avail, err_fp32 = check_model_weights_available("fp32", verify_checksum=True)
        assert fp32_avail is True
        assert err_fp32 is None

        int8_avail, err_int8 = check_model_weights_available("int8", verify_checksum=True)
        assert int8_avail is True
        assert err_int8 is None

    def test_missing_model_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_path = Path(tmpdir) / "nonexistent_dir"
            avail, err = check_model_weights_available("fp32", model_dir=empty_path)
            assert avail is False
            assert "model directory not found" in err
            assert "python src/download_weights.py --variant fp32" in err

            with pytest.raises(ModelCheckpointNotFoundError) as exc_info:
                PersonalInformationDetector(model_name=str(empty_path))
            assert "model directory not found" in str(exc_info.value)

    def test_missing_model_safetensors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            partial_dir = Path(tmpdir) / "malaysian_ner_distilbert_multilingual"
            partial_dir.mkdir()
            (partial_dir / "config.json").write_text("{\"id2label\": {\"0\": \"O\"}}")
            (partial_dir / "tokenizer_config.json").write_text("{}")
            (partial_dir / "tokenizer.json").write_text("{}")

            avail, err = check_model_weights_available("fp32", model_dir=partial_dir)
            assert avail is False
            assert "Fine-tuned FP32 weights not found" in err

            with pytest.raises(ModelCheckpointNotFoundError) as exc_info:
                PersonalInformationDetector(model_name=str(partial_dir))
            assert "Fine-tuned FP32 weights not found" in str(exc_info.value)

    def test_invalid_checksum_rejected_by_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            corrupt_dir = Path(tmpdir) / "malaysian_ner_distilbert_multilingual"
            corrupt_dir.mkdir()
            (corrupt_dir / "config.json").write_text("{\"id2label\": {\"0\": \"O\"}}")
            (corrupt_dir / "tokenizer_config.json").write_text("{}")
            (corrupt_dir / "tokenizer.json").write_text("{}")
            (corrupt_dir / "model.safetensors").write_bytes(b"invalid_corrupt_weights")

            avail, err = check_model_weights_available("fp32", model_dir=corrupt_dir, verify_checksum=True)
            assert avail is False
            assert "SHA-256 checksum mismatch" in err

    def test_rejects_untuned_base_multilingual_substitution(self) -> None:
        with pytest.raises(ModelCheckpointNotFoundError) as exc_info:
            create_detector(model_type="fp32", model_path="distilbert-base-multilingual-cased")
        assert "Cannot substitute untuned 'distilbert-base-multilingual-cased'" in str(exc_info.value)

    def test_create_detector_raises_on_missing_fp32(self) -> None:
        with patch("entity_extractor.check_model_weights_available", return_value=(False, "Weights missing")):
            with pytest.raises(ModelCheckpointNotFoundError) as exc_info:
                create_detector(model_type="fp32")
            assert "Weights missing" in str(exc_info.value)

    def test_create_detector_raises_on_missing_int8(self) -> None:
        with patch("entity_extractor.check_model_weights_available", return_value=(False, "INT8 missing")):
            with pytest.raises(ModelCheckpointNotFoundError) as exc_info:
                create_detector(model_type="int8")
            assert "INT8 missing" in str(exc_info.value)

    def test_successful_detector_initialization_and_redaction(self) -> None:
        detector = create_detector(model_type="fp32")
        assert len(detector.tokenizer) > 100000
        sample = "Ahmad Faiz bin Zulkifli (950315-10-5231) bekerja di Kuala Lumpur."
        entities = detector.detect(sample)
        labels = {e["label"] for e in entities}
        assert "PERSON" in labels
        assert "MYKAD" in labels
        assert "LOCATION" in labels
        redacted = detector.redact(sample, entities=entities)
        assert "[PERSON]" in redacted
        assert "[MYKAD]" in redacted
        assert "[LOCATION]" in redacted

    def test_streamlit_startup_valid_and_missing_checkpoint(self) -> None:
        from streamlit.testing.v1 import AppTest

        # 1. Valid checkpoint startup
        at_valid = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30)
        at_valid.run()
        assert not at_valid.exception, f"Unexpected exception during valid startup: {at_valid.exception}"

        # 2. Simulated missing checkpoint startup
        with patch(
            "src.entity_extractor.check_model_weights_available",
            return_value=(False, "Fine-tuned FP32 weights not found at 'models/malaysian_ner_distilbert_multilingual/model.safetensors'."),
        ):
            at_missing = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30)
            at_missing.run()
            assert not at_missing.exception, f"Unexpected exception during missing checkpoint startup: {at_missing.exception}"
            assert len(at_missing.error) > 0
            assert "Fine-Tuned Model Checkpoint Missing" in at_missing.error[0].value
