"""
Inference script for Personal Information Detection using Pretrained/Fine-Tuned Multilingual DistilBERT.

Usage Examples:
    # 1. Run the built-in sample tests:
    python src/predict.py

    # 2. Run inference on custom text via CLI:
    python src/predict.py --text "Dr. Sarah Connor met with Cyberdyne Systems in Los Angeles."

    # 3. Redact sensitive entities from text:
    python src/predict.py --text "Jane Doe moved to Chicago to join Microsoft." --redact

    # 4. Selective redaction by entity categories:
    python src/predict.py --text "Ahmad (950315-10-5231) works at Petaling Jaya." --redact --categories PERSON,MYKAD

    # 5. Export JSON audit log:
    python src/predict.py --text "Siti call +6012-345 6789" --export-json audit.json

    # 6. Analyze a TXT or PDF document:
    python src/predict.py --file document.pdf --redact

    # 7. Use INT8 dynamically quantized model:
    python src/predict.py --model-type int8 --text "Dinesh s/o Anand met Priya in George Town."

    # 8. Interactive mode:
    python src/predict.py --interactive
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Set

# Allow direct script execution from repository root or src folder
try:
    from entity_extractor import (
        PersonalInformationDetector,
        create_detector,
        ModelCheckpointNotFoundError,
    )
except ImportError:
    from src.entity_extractor import (
        PersonalInformationDetector,
        create_detector,
        ModelCheckpointNotFoundError,
    )

try:
    from document_parser import parse_document
except ImportError:
    from src.document_parser import parse_document


# Representative test sentences covering Western and Malaysian contexts (synthetic identities)
SAMPLE_SENTENCES: List[str] = [
    "Dr. Aris Thorne visited the World Health Organization headquarters in Geneva.",
    "Elena Rostova accepted a software engineering role at Google in Zurich.",
    "Kavitha a/p Subramaniam attended the technical symposium at Universiti Malaya in Kuala Lumpur.",
    "Ahmad Faiz bin Zulkifli (No. K/P: 950315-10-5231) submitted the compliance report to LHDN in Putrajaya.",
    "Nurul Huda bt. Razali partnered with Ravi a/l Chandran on the Cyberjaya smart city initiative.",
    "Siti Hajar binti Osman can be contacted at +6012-345 6789 or at Jalan Sultan Ismail, 50250 Kuala Lumpur.",
    "Dato' Seri Dr. Wan Azizah binti Wan Ismail visited Hospital Kuala Lumpur.",
    "Alice and Bob met at Central Park in New York to discuss their startup, Acme AI Corp.",
    "Dinesh s/o Anand met Priya d/o Mohan in George Town, Penang.",
    "Yesterday, Johnathan Myers flew from Tokyo to London for the United Nations summit.",
]


def run_benchmark_tests(
    detector: PersonalInformationDetector,
    placeholder_format: str = "[{label}]",
    target_labels: Optional[Set[str]] = None,
) -> None:
    """Executes prediction across curated sample sentences to verify detection."""
    print("\n" + "=" * 70)
    print("RUNNING PROTOTYPE PREDICTION ON SAMPLE SENTENCES")
    print("=" * 70 + "\n")

    for i, sentence in enumerate(SAMPLE_SENTENCES, 1):
        print(f"[Test Case #{i}]")
        entities = detector.detect(sentence)
        report = detector.format_report(sentence, entities)
        print(report)

        # Also demonstrate redaction
        redacted = detector.redact(
            sentence,
            placeholder_format=placeholder_format,
            entities=entities,
            target_labels=target_labels,
        )
        print(f"Redacted version: \"{redacted}\"\n")


def run_interactive_mode(
    detector: PersonalInformationDetector,
    placeholder_format: str = "[{label}]",
    target_labels: Optional[Set[str]] = None,
) -> None:
    """Runs a read-eval-print loop for users to test their own sentences."""
    print("\n" + "=" * 70)
    print("INTERACTIVE NER DETECTION MODE (type 'exit' or 'quit' to stop)")
    print("=" * 70 + "\n")

    while True:
        try:
            user_input = input("Enter text to analyze > ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit", "q"}:
                print("Exiting interactive mode.")
                break

            entities = detector.detect(user_input)
            print()
            print(detector.format_report(user_input, entities))
            redacted = detector.redact(
                user_input,
                placeholder_format=placeholder_format,
                entities=entities,
                target_labels=target_labels,
            )
            print(f"Redacted text: \"{redacted}\"\n")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting interactive mode.")
            break


def export_audit_json(
    output_path: str,
    records: List[Dict[str, Any]],
    model_info: Dict[str, Any],
) -> None:
    """Exports structured audit log JSON with timestamp, detections, and metadata."""
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_metadata": model_info,
        "total_records": len(records),
        "results": records,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[Audit Log] Successfully exported detection results to '{output_path}'.")


def main() -> None:
    """Entrypoint parsing CLI arguments and executing inference."""
    parser = argparse.ArgumentParser(
        description="Detect Personal Information (PERSON, ORGANIZATION, LOCATION, MYKAD, PHONE, POSTCODE) using DistilBERT NER."
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Input text string to analyze for sensitive entities.",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to a text (.txt) or PDF (.pdf) file containing text to analyze.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Confidence score threshold for entity detection (default: 0.50).",
    )
    parser.add_argument(
        "--redact",
        action="store_true",
        help="If set, outputs the text with detected entities redacted.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch an interactive terminal session.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="auto",
        help="Hugging Face model repository ID or local checkpoint path (default: 'auto' -> Phase 6 fine-tuned model).",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["fp32", "int8"],
        default="fp32",
        help="Model quantization format: 'fp32' (default) or 'int8' (CPU dynamic quantization).",
    )
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help="Comma-separated entity categories for selective redaction (e.g. 'PERSON,MYKAD').",
    )
    parser.add_argument(
        "--mask",
        type=str,
        default="[{label}]",
        help="Placeholder mask format for redaction (e.g. '[{label}]', '***', '████████').",
    )
    parser.add_argument(
        "--export-json",
        type=str,
        default=None,
        help="File path to export detection and redaction audit log in JSON format.",
    )
    parser.add_argument(
        "--no-stitching",
        action="store_true",
        help="Disable Malaysian patronymic span stitching (runs baseline model output).",
    )
    parser.add_argument(
        "--no-hybrid",
        action="store_true",
        help="Disable Tier 1 deterministic recognizers and gazetteers (runs neural model only).",
    )
    parser.add_argument(
        "--no-structured-pii",
        action="store_true",
        help="Exclude structured PII categories (MYKAD, PHONE, POSTCODE) from detection.",
    )

    args = parser.parse_args()

    # Parse target categories if provided
    target_labels: Optional[Set[str]] = None
    if args.categories:
        target_labels = {c.strip().upper() for c in args.categories.split(",") if c.strip()}

    # Resolve model path
    model_path = None if args.model == "auto" else args.model

    # Initialize the detector via factory
    try:
        detector = create_detector(
            model_type=args.model_type,
            model_path=model_path,
            confidence_threshold=args.threshold,
            enable_patronymic_stitching=not args.no_stitching,
            enable_hybrid=not args.no_hybrid,
            include_structured_pii=not args.no_structured_pii,
        )
    except ModelCheckpointNotFoundError as err:
        print(f"\n[ERROR] Model Checkpoint Unavailable:\n{err}\n", file=sys.stderr)
        sys.exit(1)

    # 1. Interactive session
    if args.interactive:
        run_interactive_mode(
            detector,
            placeholder_format=args.mask,
            target_labels=target_labels,
        )
        return

    # 2. File input (.txt or .pdf)
    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"Error: File '{args.file}' does not exist.", file=sys.stderr)
            sys.exit(1)

        parse_result = parse_document(file_path)
        if not parse_result.success:
            print(f"Error parsing document '{args.file}': {parse_result.error}", file=sys.stderr)
            sys.exit(1)

        text = parse_result.text
        if not text.strip():
            print(f"Warning: Document '{args.file}' contains no readable text.", file=sys.stderr)
            sys.exit(0)

        # Split into paragraphs or sentences for report display
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [text.strip()]

        print(f"\nAnalyzing {len(paragraphs)} paragraph(s) from '{args.file}' ({parse_result.metadata}):\n")
        audit_records = []

        for p_idx, para in enumerate(paragraphs, 1):
            entities = detector.detect(para)
            print(f"--- Paragraph #{p_idx} ---")
            print(detector.format_report(para, entities))
            redacted = detector.redact(
                para,
                placeholder_format=args.mask,
                entities=entities,
                target_labels=target_labels,
            )
            if args.redact:
                print(f"Redacted: \"{redacted}\"")
            print()

            if args.export_json:
                audit_records.append({
                    "paragraph_index": p_idx,
                    "input_text": para,
                    "entities": entities,
                    "redacted_text": redacted,
                })

        if args.export_json:
            export_audit_json(
                args.export_json,
                audit_records,
                {
                    "model_type": args.model_type,
                    "source_file": str(file_path),
                    "file_metadata": parse_result.metadata,
                    "confidence_threshold": args.threshold,
                },
            )
        return

    # 3. Direct text argument
    if args.text:
        entities = detector.detect(args.text)
        print()
        print(detector.format_report(args.text, entities))
        redacted = detector.redact(
            args.text,
            placeholder_format=args.mask,
            entities=entities,
            target_labels=target_labels,
        )
        if args.redact:
            print(f"Redacted: \"{redacted}\"")
        print()

        if args.export_json:
            export_audit_json(
                args.export_json,
                [{
                    "input_text": args.text,
                    "entities": entities,
                    "redacted_text": redacted,
                }],
                {
                    "model_type": args.model_type,
                    "confidence_threshold": args.threshold,
                },
            )
        return

    # 4. Default: run built-in test sentences
    run_benchmark_tests(
        detector,
        placeholder_format=args.mask,
        target_labels=target_labels,
    )


if __name__ == "__main__":
    main()
