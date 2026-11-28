# Malaysian-Aware Multilingual DistilBERT NER (INT8 Quantized Checkpoint)

**Model Architecture:** `distilbert-base-multilingual-cased`  
**Precision:** INT8 Dynamically Quantized (`torch.qint8` on `torch.nn.Linear`)  
**Base FP32 Checkpoint:** `models\malaysian_ner_distilbert_multilingual`  
**License:** Apache License 2.0  
**Target Architecture:** CPU Inference (<15ms per sentence)  

## Rollback Policy
To revert to full FP32 precision, set `model_name="models\malaysian_ner_distilbert_multilingual"` in `PersonalInformationDetector`.
