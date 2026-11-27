"""
Quantized Inference Engine for Personal Information Detection (Phase 7).

Provides PyTorch INT8 dynamically quantized token classification and inference
pipeline for resource-constrained or high-throughput CPU deployments.

Author: AI/ML Club
License: MIT
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import torch
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

try:
    from entity_extractor import PersonalInformationDetector, ModelCheckpointNotFoundError
except ImportError:
    from src.entity_extractor import PersonalInformationDetector, ModelCheckpointNotFoundError

DEFAULT_FP32_PATH = Path("models/malaysian_ner_distilbert_multilingual")
DEFAULT_INT8_PATH = Path("models/malaysian_ner_distilbert_multilingual_int8")


class QuantizedNERPipeline:
    """Wrapper providing a HuggingFace pipeline-compatible interface for the INT8 model."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_INT8_PATH,
        base_model_dir: Path = DEFAULT_FP32_PATH,
    ) -> None:
        weights_path = model_dir / "pytorch_model.bin"
        if not weights_path.exists():
            raise ModelCheckpointNotFoundError(
                f"Quantized INT8 weights not found at '{weights_path}'.\n"
                f"To restore INT8 weights, execute:\n"
                f"    python src/download_weights.py --variant int8"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.config = AutoConfig.from_pretrained(model_dir)

        # If full FP32 weights exist, initialize from them; otherwise initialize from config
        fp32_safetensors = base_model_dir / "model.safetensors"
        fp32_bin = base_model_dir / "pytorch_model.bin"
        if (fp32_safetensors.exists() or fp32_bin.exists()):
            base_model = AutoModelForTokenClassification.from_pretrained(base_model_dir)
        else:
            base_model = AutoModelForTokenClassification.from_config(self.config)

        self.model = torch.quantization.quantize_dynamic(
            base_model, {torch.nn.Linear}, dtype=torch.qint8
        )
        self.model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        self.model.eval()

        self.id2label = self.config.id2label

    def __call__(self, text: str) -> List[Dict[str, Any]]:
        if not text or not text.strip():
            return []

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=True,
            max_length=512,
        )
        offset_mapping = inputs.pop("offset_mapping")[0].tolist()

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0]
            probs = torch.softmax(logits, dim=-1)
            predictions = torch.argmax(probs, dim=-1).tolist()
            confidences = torch.max(probs, dim=-1).values.tolist()

        entities: List[Dict[str, Any]] = []
        for pred_idx, score, (start, end) in zip(predictions, confidences, offset_mapping):
            if start == end:
                continue
            raw_label = self.id2label[pred_idx]
            if raw_label == "O":
                continue

            entity_group = raw_label[2:] if raw_label.startswith(("B-", "I-")) else raw_label
            entities.append({
                "entity_group": entity_group,
                "score": score,
                "word": text[start:end],
                "start": start,
                "end": end,
            })

        return entities


class QuantizedPersonalInformationDetector(PersonalInformationDetector):
    """PersonalInformationDetector subclass powered by the INT8 quantized model."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_INT8_PATH,
        base_model_dir: Path = DEFAULT_FP32_PATH,
        confidence_threshold: float = 0.50,
        enable_patronymic_stitching: bool = True,
        enable_hybrid: bool = True,
        include_structured_pii: bool = True,
        confidence_thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__(
            model_name=str(base_model_dir),
            confidence_threshold=confidence_threshold,
            enable_patronymic_stitching=enable_patronymic_stitching,
            enable_hybrid=enable_hybrid,
            include_structured_pii=include_structured_pii,
            confidence_thresholds=confidence_thresholds,
        )
        # Override standard pipeline with the INT8 quantized pipeline
        self.pipeline = QuantizedNERPipeline(model_dir=model_dir, base_model_dir=base_model_dir)
