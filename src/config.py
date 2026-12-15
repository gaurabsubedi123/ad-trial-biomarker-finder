"""Shared paths for the pipeline scripts.

Usage: from config import OUT_DATASET, OUT_CLASSICAL, DATA_RAW, GOLD_FILE
"""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Copy the two Excel files here.
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")

OUT_DATASET = os.path.join(BASE_DIR, "outputs", "dataset")
OUT_CLASSICAL = os.path.join(BASE_DIR, "outputs", "classical_ml")
OUT_ENHANCED = os.path.join(BASE_DIR, "outputs", "classical_ml_enhanced")
OUT_BIOWORDVEC = os.path.join(BASE_DIR, "outputs", "classical_ml_biowordvec")
OUT_BERT = os.path.join(BASE_DIR, "outputs", "bert_models")
OUT_ZEROSHOT = os.path.join(BASE_DIR, "outputs", "zeroshot_llm")
OUT_FINAL = os.path.join(BASE_DIR, "outputs", "final_results")

MODELS_CLASSICAL = os.path.join(BASE_DIR, "models", "classical_ml")
MODELS_CLASSICAL_ENHANCED = os.path.join(BASE_DIR, "models", "classical_ml_enhanced")
MODELS_CLASSICAL_BIOWORDVEC = os.path.join(
    BASE_DIR, "models", "classical_ml_biowordvec"
)
MODELS_BERT = os.path.join(BASE_DIR, "models", "bert")

# Used by the demo for CV scores and model lists.
MODELS_META = os.path.join(BASE_DIR, "models", "metadata.json")

# Soft-vote ensemble. Bio+ClinicalBERT left out (weakest by CV F1).
BERT_ENSEMBLE_MEMBERS = ["BioBERT", "PubMedBERT", "BioLinkBERT"]

# 80/20 group-aware split, written once by step 01 and reused by all later steps.
SPLIT_TRAIN_IDX = os.path.join(OUT_DATASET, "train_idx.npy")
SPLIT_TEST_IDX = os.path.join(OUT_DATASET, "test_idx.npy")

# Filenames must match the files in data/raw/ exactly. CTO_FILE is kept for
# reference only; 01_prepare_dataset.py loads GOLD_FILE and nothing reads CTO_FILE.
CTO_FILE = "2026-02-11 Combined CTO and BMO 2026 Data - FINALL (2).xlsx"
GOLD_FILE = (
    "2025-04-25 Biomarker Annotations (clean and current) - for CS 3-25-2026.xlsx"
)
