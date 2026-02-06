# Pattern Annotation Scripts

This directory contains scripts for annotating reasoning patterns and computing token entropy in Chain-of-Thought (CoT) sequences.

## Scripts

### 1. annotate_cot_patterns.py

Annotates atomic reasoning patterns in CoT sequences using a strong reasoning model.

**Key Features:**
- Batch processing with vLLM for efficiency
- Supports DeepSeek-R1 and other HuggingFace models
- Extracts pattern chains and pattern metadata
- Robust JSON parsing from model outputs

**Usage:**

```bash
python annotate_cot_patterns.py \
  --input_path ../../../data/input/cot_data.jsonl \
  --output_path ../../../data/annotated/patterns.jsonl \
  --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --batch_size 64 \
  --max_new_tokens 2048 \
  --temperature 0.0 \
  --gpu_memory_utilization 0.90 \
  --tensor_parallel_size 1
```

**Parameters:**
- `--input_path`: Input JSONL file with CoT sequences
- `--output_path`: Output JSONL file with annotated patterns
- `--model_path`: HuggingFace model path or local path
- `--batch_size`: Batch size for generation (default: 64)
- `--max_new_tokens`: Maximum tokens to generate (default: 2048)
- `--temperature`: Sampling temperature (default: 0.0 for deterministic)
- `--gpu_memory_utilization`: GPU memory fraction to use (default: 0.90)
- `--tensor_parallel_size`: Number of GPUs for tensor parallelism (default: 1)

**Input Format:**
```json
{
  "identity": "unique_id",
  "question": "Your problem",
  "question_type": "math",
  "answer": "Final answer",
  "cot": "Step-by-step reasoning..."
}
```

**Output Format:**
```json
{
  "identity": "unique_id",
  "question": "...",
  "question_type": "...",
  "answer": "...",
  "cot": "...",
  "pattern": {
    "pattern_list": [
      {
        "id": 1,
        "name": "Pattern Name (in Chinese)",
        "description": "Pattern description",
        "features": "Key features",
        "role_in_this_case": "Role in this problem"
      }
    ],
    "how_CoT_utilizes_patterns_in_this_case": {
      "process_description": "How patterns are used",
      "pattern_chain": [1, 2, 3, 4]
    }
  }
}
```

### 2. compute_cot_entropy.py

Computes token-level entropy for CoT sequences using a reference model.

**Key Features:**
- Measures information gain/uncertainty for each token
- Batch processing with vLLM
- Efficient entropy computation

**Usage:**

```bash
python compute_cot_entropy.py \
  --input_path ../../../data/annotated/patterns.jsonl \
  --output_path ../../../data/annotated/with_entropy.jsonl \
  --model_path your_reference_model \
  --batch_size 32 \
  --gpu_memory_utilization 0.85
```

**Parameters:**
- `--input_path`: Input JSONL file (from annotate_cot_patterns.py)
- `--output_path`: Output JSONL file with entropy information
- `--model_path`: Reference model for entropy computation
- `--batch_size`: Batch size (default: 32)
- `--gpu_memory_utilization`: GPU memory fraction (default: 0.85)

**Output Format:**
Adds `output_token_entropies` field to each record:
```json
{
  ...,
  "output_token_entropies": [
    {"token": "Let", "entropy_nats": 0.123},
    {"token": "'s", "entropy_nats": 0.456},
    {"token": " think", "entropy_nats": 0.789}
  ]
}
```

## Implementation Details

### Pattern Extraction Prompt

The annotation prompt guides the model to:
1. Identify keywords and high-frequency phrases
2. Analyze logical structure and argumentation
3. Extract problem-solving techniques
4. Map reasoning step progression

Patterns are **atomic** and **general-purpose**, not problem-specific.

### Entropy Computation

Token entropy is computed as:
```
H(t) = -Σ p(v) log p(v)
```
where p(v) is the probability distribution over vocabulary at position t.

High entropy → high uncertainty/reasoning activity  
Low entropy → deterministic/routine generation

## Notes

- Pattern names are output in **Chinese** as specified in the paper
- For English translation mapping, see Appendix Table 10 in the paper
- Character n-grams work better for Chinese patterns than English
- Recommended models: DeepSeek-R1, Qwen-72B, or similar strong reasoners
