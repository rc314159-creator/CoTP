#!/bin/bash

# Example script for end-to-end CoTP data selection pipeline

set -e  # Exit on error

# Configuration
INPUT_COT_DATA="data/input/raw_cot_data.jsonl"
CORE_CANDIDATES="data/input/core_candidates.jsonl"

ANNOTATED_DIR="data/annotated"
CORE_SET_PATH="data/core_set.jsonl"
OUTPUT_COTP="data/selected/cotp_data.jsonl"

# Model paths (modify as needed)
ANNOTATION_MODEL="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
ENTROPY_MODEL="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

# Step 1: Annotate reasoning patterns
echo "Step 1: Annotating reasoning patterns..."
python source_code/annotation/annotate_cot_patterns.py \
  --input_path ${INPUT_COT_DATA} \
  --output_path ${ANNOTATED_DIR}/patterns.jsonl \
  --model_path ${ANNOTATION_MODEL} \
  --batch_size 64 \
  --max_new_tokens 2048 \
  --temperature 0.0 \
  --gpu_memory_utilization 0.90 \
  --tensor_parallel_size 1

echo "✓ Pattern annotation complete"

# Step 2: Compute token entropy
echo "Step 2: Computing token entropy..."
python source_code/annotation/compute_cot_entropy.py \
  --input_path ${ANNOTATED_DIR}/patterns.jsonl \
  --output_path ${ANNOTATED_DIR}/with_entropy.jsonl \
  --model_path ${ENTROPY_MODEL} \
  --batch_size 32 \
  --gpu_memory_utilization 0.85

echo "✓ Entropy computation complete"

# Step 3: Build core set with TF-IDF weights
echo "Step 3: Building core set with pattern importance weights..."
python source_code/data_selection/compute_pattern_tfidf_importance.py \
  --input_path ${CORE_CANDIDATES} \
  --output_path ${CORE_SET_PATH}

echo "✓ Core set ready"

# Step 4: Select high-value CoTP data
echo "Step 4: Selecting high-value CoTP data using Hungarian algorithm..."
python source_code/data_selection/data_selection.py \
  --core_path ${CORE_SET_PATH} \
  --source_path ${ANNOTATED_DIR}/with_entropy.jsonl \
  --output_path ${OUTPUT_COTP} \
  --lambda_weight 0.8 \
  --ngram_n 2 \
  --pattern_weight_epsilon 1e-6 \
  --entropy_scale 1000.0 \
  --entropy_width 6

echo "✓ Data selection complete"
echo ""
echo "========================================="
echo "CoTP data selection pipeline finished!"
echo "Output: ${OUTPUT_COTP}"
echo "========================================="
