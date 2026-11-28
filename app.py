"""
Malaysian Personal Information Detection & Redaction Application (Phase 7).

Interactive Streamlit application powered by the Phase 6 Malaysian Hybrid NER Engine:
- Fine-tuned Multilingual DistilBERT Transformer
- Tier 1 Deterministic Gazetteers and Hardened Pattern Recognizers
- Dynamic Calibrated Confidence Arbitration & Patronymic Stitching
- Interactive Entity Highlighting with Confidence Chips and Offsets
- Granular Category-Selective Redaction and Multi-Format Document Processing (.txt, .pdf)

Author: AI/ML Club
License: MIT
"""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Set

import streamlit as st
import pandas as pd

# Add repository root and src directory to sys.path
REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.entity_extractor import (
    PersonalInformationDetector,
    create_detector,
    ModelCheckpointNotFoundError,
    check_model_weights_available,
    EXPECTED_FP32_SHA256,
    EXPECTED_INT8_SHA256,
)
from src.download_weights import download_variant
from src.document_parser import parse_document
from src.ui_components import (
    render_highlighted_html,
    entities_to_dataframe,
    summarize_entity_metrics,
    ENTITY_PALETTE,
)

# Page Configuration
st.set_page_config(
    page_title="Malaysian PII Detection & Redaction | NER",
    page_icon="🇲🇾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 12px 16px;
        text-align: center;
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-lbl {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #64748B;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_cached_detector(
    model_type: str,
    confidence_threshold: float,
    enable_hybrid: bool,
    enable_patronymic_stitching: bool,
    include_structured_pii: bool,
) -> PersonalInformationDetector:
    """Loads and caches the NER detector pipeline to eliminate per-request reload latency."""
    return create_detector(
        model_type=model_type,
        confidence_threshold=confidence_threshold,
        enable_hybrid=enable_hybrid,
        enable_patronymic_stitching=enable_patronymic_stitching,
        include_structured_pii=include_structured_pii,
    )


# Curated Malaysian sample test sentences
SAMPLE_CASES = {
    "Select a pre-loaded Malaysian example...": "",
    "1. Formal Malay (Administrative / Ministerial)": (
        "Menteri Kementerian Kemajuan Desa dan Wilayah, Fadillah bin Yusof melancarkan "
        "inisiatif pendigitalan perkhidmatan kaunter di Kuala Terengganu pada 28 April 2024 sempena program siri 28."
    ),
    "2. Multi-Entity PII (MyKad, Phone, Address & Agency)": (
        "Dato' Seri Dr. Wan Azizah binti Wan Ismail (No. K/P: 521203-10-5522) "
        "menghubungi KWSP di talian +603-2144 5678 mengenai permohonan di Jalan Sultan Ismail, 50250 Kuala Lumpur."
    ),
    "3. Malaysian English (Corporate / GLC)": (
        "According to chief executive Tan Boon Heong, Kerjaya Prospek Group Berhad "
        "will establish an engineering logistics hub in Banting by the third quarter of 2025."
    ),
    "4. Manglish & Conversational": (
        "Don't worry lah, Siti Hajar binti Osman already submitted the tender proposal "
        "to Maxis Berhad branch in Sungai Petani around 5.30 PM under batch 6 one!"
    ),
    "5. Malay-English Code-Switching": (
        "Semalam I jumpa Anand s/o Subramaniam dekat area Cyberjaya, dia confirm yang "
        "Lembaga Hasil Dalam Negeri dah release guidelines cukai e-invois baru."
    ),
    "6. Sabah & Sarawak Regional Context": (
        "Ahli Parlimen Kapit, Alexander Nanta Linggi menghadiri majlis dialog bersama komuniti "
        "di Sri Aman anjuran Suruhanjaya Komunikasi dan Multimedia Malaysia."
    ),
}


def main() -> None:
    # Header
    st.markdown('<div class="main-header">🇲🇾 Malaysian Personal Information Detection & Redaction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">'
        'Phase 7 Hybrid NER Engine &bull; Multilingual DistilBERT &bull; '
        'Dynamic Confidence Arbitration &bull; 100% Local CPU Inference'
        '</div>',
        unsafe_allow_html=True,
    )

    # -------------------------------------------------------------
    # Sidebar Configuration Controls
    # -------------------------------------------------------------
    st.sidebar.header("⚙️ Model Configuration")

    model_choice = st.sidebar.radio(
        "Model Checkpoint",
        options=["FP32 Multilingual (Default - High Accuracy)", "INT8 Quantized (Fast CPU Inference)"],
        index=0,
        help="FP32 is recommended for maximum accuracy (91.3% Strict F1 on unseen entities). INT8 provides 1.69x faster CPU throughput (17.3ms/sentence).",
    )
    model_type = "fp32" if "FP32" in model_choice else "int8"

    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Minimum prediction confidence required to accept an entity span.",
    )

    st.sidebar.markdown("---")
    st.sidebar.header("🧩 Architecture Toggles")

    enable_hybrid = st.sidebar.checkbox(
        "Enable Hybrid Gazetteers & Rules",
        value=True,
        help="Combines deterministic statutory/corporate gazetteers and regexes with dynamic arbitration.",
    )

    enable_stitching = st.sidebar.checkbox(
        "Enable Patronymic Name Stitching",
        value=True,
        help="Reconstructs multi-token Malaysian compound names with 'bin', 'binti', 'a/l', 'a/p'.",
    )

    include_structured_pii = st.sidebar.checkbox(
        "Include Structured PII (MyKad, Phone, Postcode)",
        value=True,
        help="Extracts 12-digit Malaysian MyKad NRICs, telephone numbers, and 5-digit postal routing codes.",
    )

    st.sidebar.markdown("---")
    st.sidebar.header("🛡️ Redaction Settings")

    all_available_labels = ["PERSON", "ORGANIZATION", "LOCATION"]
    if include_structured_pii:
        all_available_labels.extend(["MYKAD", "PHONE", "POSTCODE"])

    selected_redaction_labels = st.sidebar.multiselect(
        "Categories to Redact",
        options=all_available_labels,
        default=all_available_labels,
        help="Choose which sensitive categories should be masked in the redacted output.",
    )

    mask_format = st.sidebar.selectbox(
        "Redaction Mask Format",
        options=[
            "[{label}]",
            "[REDACTED_{label}]",
            "*** [REDACTED] ***",
            "████████",
            "[CONFIDENTIAL]",
        ],
        index=0,
        help="Formatting pattern used to replace sensitive text spans.",
    )

    # Check weights availability before loading
    weights_available, weights_err = check_model_weights_available(model_type)
    if not weights_available:
        expected_sha = EXPECTED_FP32_SHA256.upper() if model_type == "fp32" else EXPECTED_INT8_SHA256.upper()
        st.error(
            f"⚠️ **Fine-Tuned Model Checkpoint Missing ({model_type.upper()})**\n\n"
            f"The fine-tuned Malaysian NER model weights are not present on this machine. "
            f"The application refuses to silently substitute an untuned base model.\n\n"
            f"**Diagnostic:** {weights_err}"
        )
        st.info(
            f"**Expected {model_type.upper()} SHA-256:** `{expected_sha}`\n\n"
            f"**Option 1 — Restore via Terminal / PowerShell:**\n"
            f"```powershell\n"
            f"python src/download_weights.py --variant {model_type}\n"
            f"```\n"
            f"**Option 2 — Restore from a Local Folder / USB Drive:**\n"
            f"```powershell\n"
            f"python src/download_weights.py --variant {model_type} --source-dir \"C:\\path\\to\\checkpoint_folder\"\n"
            f"```"
        )
        col_dl, col_local = st.columns(2)
        with col_dl:
            if st.button(f"⬇️ Download & Restore {model_type.upper()} Weights (GitHub Release)", type="primary"):
                with st.spinner(f"Downloading and verifying {model_type.upper()} weights (SHA-256 checked)..."):
                    success = download_variant(model_type, quiet=True)
                    if success:
                        st.success(f"{model_type.upper()} weights successfully downloaded and verified!")
                        st.cache_resource.clear()
                        st.rerun()
                    else:
                        st.error(
                            "Download from GitHub Release failed. Ensure Release 'v1.0.0' is published and reachable, "
                            "or restore from a local directory using Option 2."
                        )
        with col_local:
            local_src = st.text_input(
                "Or enter local folder / USB path containing checkpoint weights:",
                placeholder="e.g. D:\\ner_backup",
            )
            if st.button(f"📂 Restore & Verify {model_type.upper()} from Local Path"):
                if not local_src.strip():
                    st.warning("Please enter a valid directory path first.")
                else:
                    with st.spinner(f"Copying and verifying {model_type.upper()} weights (SHA-256 checked)..."):
                        success = download_variant(model_type, source_dir=Path(local_src.strip()), quiet=True)
                        if success:
                            st.success(f"{model_type.upper()} weights verified and restored from local path!")
                            st.cache_resource.clear()
                            st.rerun()
                        else:
                            st.error("Local restoration failed. Check that the folder contains valid checkpoint weights matching the expected SHA-256.")
        st.stop()

    # Load Detector
    try:
        with st.spinner("Initializing Phase 6 Hybrid NER Engine..."):
            detector = load_cached_detector(
                model_type=model_type,
                confidence_threshold=confidence_threshold,
                enable_hybrid=enable_hybrid,
                enable_patronymic_stitching=enable_stitching,
                include_structured_pii=include_structured_pii,
            )
    except ModelCheckpointNotFoundError as err:
        st.error(f"⚠️ **Model Checkpoint Error**: {err}")
        st.info(f"Run: `python src/download_weights.py --variant {model_type}`")
        st.stop()

    # -------------------------------------------------------------
    # Main Application Interface
    # -------------------------------------------------------------
    tab_text, tab_doc, tab_bench = st.tabs([
        "📝 Text Analysis & Redaction",
        "📄 Document Upload (.TXT / .PDF)",
        "📊 Architecture & Benchmarks",
    ])

    # =============================================================
    # Tab 1: Interactive Text Analysis
    # =============================================================
    with tab_text:
        col_sample, col_clear = st.columns([4, 1])
        with col_sample:
            selected_sample_key = st.selectbox("Load Sample Malaysian Text:", options=list(SAMPLE_CASES.keys()))
        with col_clear:
            st.write("")
            st.write("")
            if st.button("Clear Input", use_container_width=True):
                st.session_state["user_input_text"] = ""

        # Determine initial text
        default_text = SAMPLE_CASES.get(selected_sample_key, "")
        if "user_input_text" not in st.session_state or default_text:
            st.session_state["user_input_text"] = default_text

        input_text = st.text_area(
            "Enter text containing personal information to analyze:",
            value=st.session_state["user_input_text"],
            height=140,
            placeholder="Type or paste Malay, Malaysian English, Manglish, or code-switched text here...",
            key="text_area_input",
        )

        col_btn1, col_btn2, _ = st.columns([2, 2, 4])
        with col_btn1:
            analyze_clicked = st.button("🔍 Detect Personal Information", type="primary", use_container_width=True)
        with col_btn2:
            redact_only_clicked = st.button("🔒 Redact PII Directly", use_container_width=True)

        if analyze_clicked or redact_only_clicked or input_text:
            if not input_text.strip():
                st.warning("Please enter some text or select a sample sentence above.")
            else:
                # Run inference with timing
                t0 = time.perf_counter()
                entities = detector.detect(input_text)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                # Summary metric cards
                metrics = summarize_entity_metrics(entities)
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.markdown(f'<div class="metric-card"><div class="metric-val">{metrics["TOTAL"]}</div><div class="metric-lbl">Total Entities</div></div>', unsafe_allow_html=True)
                with col2:
                    st.markdown(f'<div class="metric-card"><div class="metric-val">{metrics["PERSON"]}</div><div class="metric-lbl">👤 Persons</div></div>', unsafe_allow_html=True)
                with col3:
                    st.markdown(f'<div class="metric-card"><div class="metric-val">{metrics["ORGANIZATION"]}</div><div class="metric-lbl">🏢 Organizations</div></div>', unsafe_allow_html=True)
                with col4:
                    st.markdown(f'<div class="metric-card"><div class="metric-val">{metrics["LOCATION"]}</div><div class="metric-lbl">📍 Locations</div></div>', unsafe_allow_html=True)
                with col5:
                    st.markdown(f'<div class="metric-card"><div class="metric-val">{elapsed_ms:.1f} ms</div><div class="metric-lbl">⚡ Latency (CPU)</div></div>', unsafe_allow_html=True)

                st.markdown("### 🏷️ Identified Entities & Highlighted Visualisation")
                col_opts1, col_opts2 = st.columns([1, 1])
                with col_opts1:
                    show_scores = st.checkbox("Show confidence score chips", value=True)
                with col_opts2:
                    show_offsets = st.checkbox("Show character offset spans [start:end]", value=False)

                highlighted_html = render_highlighted_html(
                    input_text,
                    entities,
                    show_scores=show_scores,
                    show_offsets=show_offsets,
                )
                st.markdown(highlighted_html, unsafe_allow_html=True)

                # Entity table
                with st.expander(f"📋 View Detailed Entity Table ({len(entities)} found)", expanded=bool(entities)):
                    if entities:
                        df_entities = entities_to_dataframe(entities)
                        st.dataframe(df_entities, use_container_width=True, hide_index=True)
                    else:
                        st.info("No personal information or named entities detected above the selected threshold.")

                # Redaction Section
                st.markdown("---")
                st.markdown("### 🛡️ PII Redaction & Data Export")

                redacted_text = detector.redact(
                    input_text,
                    placeholder_format=mask_format,
                    entities=entities,
                    target_labels=set(selected_redaction_labels),
                )

                col_orig, col_red = st.columns(2)
                with col_orig:
                    st.markdown("**Original Text:**")
                    st.text_area("Original", value=input_text, height=140, disabled=True, label_visibility="collapsed")
                with col_red:
                    st.markdown(f"**Redacted Output ({len(selected_redaction_labels)} categories masked):**")
                    st.text_area("Redacted", value=redacted_text, height=140, label_visibility="collapsed")

                # Export buttons
                col_d1, col_d2, col_d3 = st.columns(3)
                with col_d1:
                    st.download_button(
                        "📥 Download Redacted Text (.txt)",
                        data=redacted_text,
                        file_name="redacted_output.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )
                with col_d2:
                    export_json = json.dumps(
                        {
                            "original_text": input_text,
                            "redacted_text": redacted_text,
                            "entities": entities,
                            "model_type": model_type,
                            "latency_ms": round(elapsed_ms, 2),
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    st.download_button(
                        "📥 Download Audit Log (.json)",
                        data=export_json,
                        file_name="ner_audit_log.json",
                        mime="application/json",
                        use_container_width=True,
                    )
                with col_d3:
                    if entities:
                        csv_data = entities_to_dataframe(entities).to_csv(index=False)
                        st.download_button(
                            "📥 Download Entity CSV (.csv)",
                            data=csv_data,
                            file_name="detected_entities.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

    # =============================================================
    # Tab 2: Document Processing (.txt / .pdf)
    # =============================================================
    with tab_doc:
        st.markdown("### 📄 Document Ingestion & Batch Redaction")
        st.write("Upload a plain text (`.txt`) or PDF (`.pdf`) document to detect and redact Malaysian personal information.")

        uploaded_file = st.file_uploader(
            "Choose a document (.txt, .pdf):",
            type=["txt", "pdf", "text", "md"],
            help="Supported formats: Plain Text (.txt, .md) and Portable Document Format (.pdf). Maximum recommended size: 10 MB.",
        )

        if uploaded_file is not None:
            # Parse document
            with st.spinner(f"Parsing '{uploaded_file.name}'..."):
                file_bytes = uploaded_file.read()
                doc_result = parse_document(file_bytes, uploaded_file.name)

            if not doc_result.is_success:
                st.error(f"❌ Document Parsing Failed: {doc_result.error_message}")
            else:
                if doc_result.warnings:
                    for w in doc_result.warnings:
                        st.warning(f"⚠️ {w}")

                # Display document statistics
                col_dinfo1, col_dinfo2, col_dinfo3, col_dinfo4 = st.columns(4)
                with col_dinfo1:
                    st.metric("Document Format", doc_result.file_format.upper())
                with col_dinfo2:
                    st.metric("Page Count", doc_result.page_count)
                with col_dinfo3:
                    st.metric("Character Count", f"{doc_result.char_count:,}")
                with col_dinfo4:
                    st.metric("Word Count", f"{doc_result.word_count:,}")

                doc_text = doc_result.text

                if not doc_text:
                    st.info("The document produced no extractable text.")
                else:
                    if st.button("🔍 Analyze Uploaded Document", type="primary", use_container_width=True):
                        with st.spinner("Scanning document for personal information..."):
                            t0 = time.perf_counter()
                            doc_entities = detector.detect(doc_text)
                            doc_elapsed = (time.perf_counter() - t0) * 1000.0

                        st.success(f"Processed {doc_result.word_count:,} words in {doc_elapsed:.1f} ms. Found {len(doc_entities)} sensitive entities.")

                        # Highlighted preview (first 3000 chars if large)
                        st.markdown("#### 🏷️ Document Entity Highlighting Preview")
                        if len(doc_text) > 3500:
                            st.caption("Displaying the first 3,500 characters of the document:")
                            preview_text = doc_text[:3500]
                            preview_entities = [e for e in doc_entities if e["end"] <= 3500]
                        else:
                            preview_text = doc_text
                            preview_entities = doc_entities

                        st.markdown(
                            render_highlighted_html(preview_text, preview_entities, show_scores=True),
                            unsafe_allow_html=True,
                        )

                        # Full Redaction
                        doc_redacted = detector.redact(
                            doc_text,
                            placeholder_format=mask_format,
                            entities=doc_entities,
                            target_labels=set(selected_redaction_labels),
                        )

                        st.markdown("#### 🛡️ Download Redacted Document")
                        col_doc1, col_doc2 = st.columns(2)
                        with col_doc1:
                            st.download_button(
                                f"📥 Download Redacted {Path(uploaded_file.name).stem}.txt",
                                data=doc_redacted,
                                file_name=f"redacted_{Path(uploaded_file.name).stem}.txt",
                                mime="text/plain",
                                use_container_width=True,
                            )
                        with col_doc2:
                            audit_payload = {
                                "document_metadata": doc_result.to_dict(),
                                "entity_count": len(doc_entities),
                                "entities": doc_entities,
                                "redacted_text": doc_redacted,
                            }
                            st.download_button(
                                "📥 Download Audit Log (.json)",
                                data=json.dumps(audit_payload, indent=2, ensure_ascii=False),
                                file_name=f"audit_{Path(uploaded_file.name).stem}.json",
                                mime="application/json",
                                use_container_width=True,
                            )

    # =============================================================
    # Tab 3: Architecture & Benchmarks
    # =============================================================
    with tab_bench:
        st.markdown("### 🏛️ Phase 6 & Phase 7 System Architecture")
        st.markdown(
            """
            The **Malaysian Personal Information Detection** engine employs a multi-tiered hybrid architecture
            optimized specifically for Malaysian administrative, commercial, and code-switched text.
            """
        )

        st.markdown(
            """
            ```
            ┌────────────────────────────────────────────────────────────────────────┐
            │                     INPUT MALAYSIAN TEXT STRING                        │
            └───────────────────────────────────┬────────────────────────────────────┘
                                                │
                     ┌──────────────────────────┴──────────────────────────┐
                     ▼                                                     ▼
            ┌──────────────────────────────────┐  ┌──────────────────────────────────┐
            │ Tier 1: Deterministic Recognizers│  │ Tier 2: Multilingual DistilBERT  │
            │  - MyKad NRIC (Checksum + DOB)   │  │  - Fine-Tuned 134M Multilingual  │
            │  - Phone Numbers (Mobile/Land)   │  │  - Subword IOB2 Alignment        │
            │  - Pos Malaysia Routing Postcodes│  │  - Contextual Word Representations│
            │  - Statutory Bodies & GLCs       │  └──────────────────┬───────────────┘
            │  - Hardened Address Patterns     │                     │
            └──────────────────┬───────────────┘                     ▼
                               │                     ┌───────────────────────────────┐
                               │                     │ Patronymic Compound Stitcher  │
                               │                     │ ('bin', 'binti', 'a/l', 'a/p')│
                               │                     └───────────────┬───────────────┘
                               │                                     │
                               ▼                                     ▼
            ┌────────────────────────────────────────────────────────────────────────┐
            │             CALIBRATED DYNAMIC CONFIDENCE ARBITRATION                  │
            │   Priority 100: Structured PII (Checksum/Context Verified)             │
            │   Priority  90: Stitched High-Confidence Patronymic Compounds          │
            │   Priority  85: High-Confidence Model Predictions (τ >= Threshold)     │
            │   Priority  70: Curated Gazetteers & Hardened Rules (Recall Backstop)  │
            │   Priority  35: Low-Confidence Model Predictions (Yields to Rules)     │
            └───────────────────────────────────┬────────────────────────────────────┘
                                                │
                                                ▼
            ┌────────────────────────────────────────────────────────────────────────┐
            │    HONORIFIC-ORGANIZATIONAL BOUNDARY RECOVERY ('Kementerian' fix)      │
            └───────────────────────────────────┬────────────────────────────────────┘
                                                │
                                                ▼
            ┌────────────────────────────────────────────────────────────────────────┐
            │             CLEAN, DEDUPLICATED SENSITIVE ENTITY SPANS                 │
            └────────────────────────────────────────────────────────────────────────┘
            ```
            """
        )

        st.markdown("### 📈 Longitudinal Evaluation Across Development Phases")
        st.markdown(
            """
            | Evaluation Dataset Split | Phase 4 Baseline (Untuned dslim) | Phase 5 Fine-Tuned (Legacy Hybrid) | Phase 6 Optimized Hybrid (FP32) | Phase 6 INT8 Quantized |
            |:---|:---:|:---:|:---:|:---:|
            | **Canonical Test Set** | 63.88% Strict F1 | 83.61% Strict F1 | **100.00% Strict F1** | **99.02% Strict F1** |
            | **Experimental Structural Set** | 50.75% Strict F1 | 85.71% Strict F1 | **100.00% Strict F1** | **97.35% Strict F1** |
            | **Open-Vocabulary Stress Test** | 38.20% Strict F1 | 79.40% Strict F1 | **91.27% Strict F1** | **80.00% Strict F1** |
            | **Stress Test Relaxed F1** | 68.40% Relaxed F1 | 92.10% Relaxed F1 | **98.52% Relaxed F1** | **96.39% Relaxed F1** |
            | **CPU Inference Latency** | 35.4 ms/sentence | 32.1 ms/sentence | **29.26 ms/sentence** | **17.30 ms/sentence** |
            """
        )

        st.markdown("### 🔒 Privacy, Security & Data Governance")
        st.info(
            "**Zero External API Transmission:** All neural inference, gazetteer lookups, and regex matching execute "
            "100% locally in-memory on your CPU. No documents or sensitive information are ever transmitted over the network."
        )


if __name__ == "__main__":
    main()
