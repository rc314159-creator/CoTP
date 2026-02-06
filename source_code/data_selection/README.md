# Data Selection with Hungarian Algorithm

This directory contains the core data selection algorithm that implements the CoTP framework.

## Overview

The data selection module uses a **dual-granularity weighted DTW algorithm** combined with the **Hungarian assignment algorithm** to select high-value CoT data from a large source pool based on similarity to a carefully constructed core set.

## Scripts

### 1. data_selection.py

Main selection algorithm implementing the CoTP framework.

**Algorithm Flow:**

```
Core Set (n samples) + Source Pool (m samples, m ≥ n)
    ↓
Compute n×m Distance Matrix
    - Pattern Chain Distance (weighted DTW with TF-IDF)
    - Entropy Chain Distance (weighted DTW with uniform weights)  
    - Combined: D = λ×D_pattern + (1-λ)×D_entropy
    ↓
Hungarian Algorithm (scipy.optimize.linear_sum_assignment)
    - Finds minimum-cost perfect matching
    - Each core sample matched to exactly one source sample
    ↓
Output: Selected CoTP Data (n samples)
```

**Usage:**

```bash
python data_selection.py \
  --core_path ../../data/examples/core_set_example.jsonl \
  --source_path ../../data/annotated/source_pool.jsonl \
  --output_path ../../data/selected/cotp_data.jsonl \
  --lambda_weight 0.8 \
  --ngram_n 2 \
  --pattern_weight_epsilon 1e-6 \
  --entropy_scale 1000.0 \
  --entropy_width 6
```

**Key Parameters:**

- `--core_path`: Path to core set JSONL (with pattern weights)
- `--source_path`: Path to source data pool JSONL  
- `--output_path`: Output path for selected data
- `--lambda_weight`: Balance parameter λ ∈ [0,1] (default: 0.5)
  - λ=0.8 recommended for pattern-focused selection
  - λ=0.5 balanced
  - λ=0.2 entropy-focused
- `--ngram_n`: Character n-gram size for pattern similarity (default: 2)
  - n=1 or 2 works best (see paper ablation)
  - Chinese patterns use character-level n-grams
- `--pattern_weight_epsilon`: Floor for missing pattern weights (default: 1e-6)
- `--entropy_scale`: Scaling factor for entropy tokenization (default: 1000.0)
- `--entropy_width`: Zero-pad width for entropy tokens (default: 6)

**Required Input Format:**

Core Set:
```json
{
  "identity": "core_001",
  "question": "...",
  "answer": "...",
  "cot": "...",
  "pattern": {...},
  "pattern_with_weight": {
    "Pattern Name": 0.85,
    "Another Pattern": 0.12
  },
  "output_token_entropies": [...]
}
```

Source Pool:
```json
{
  "identity": "source_12345",
  "question": "...",
  "answer": "...",
  "cot": "...",
  "pattern": {...},
  "output_token_entropies": [...]
}
```

**Output Format:**

Selected data with same format as source, preserving all fields.

### 2. compute_pattern_tfidf_importance.py

Computes TF-IDF based importance weights for reasoning patterns in the core set.

**Usage:**

```bash
python compute_pattern_tfidf_importance.py \
  --input_path ../../data/annotated/core_candidates.jsonl \
  --output_path ../../data/examples/core_set_example.jsonl
```

**TF-IDF Computation:**

```
ω(ρ_k | q_i) = TF(ρ_k, q_i) × IDF(ρ_k, Q)

TF(ρ_k, q_i) = count(ρ_k in q_i's patterns) / total patterns in q_i

IDF(ρ_k, Q) = log(|Q| / |{q : ρ_k appears in q}|)
```

Where:
- ρ_k: A reasoning pattern
- q_i: A question in the core set
- Q: The full core set

**Purpose:**
- Identifies distinctive, high-importance patterns
- Weights patterns by their discriminative power
- Used in weighted DTW for core-source matching

## Distance Functions

### Pattern Chain Distance

Uses character n-gram cosine distance:

```python
def pattern_distance(core_rec, src_rec, ngram_n=2):
    core_chain = extract_pattern_chain(core_rec)
    src_chain = extract_pattern_chain(src_rec)
    weights = [core_rec["pattern_with_weight"][p] for p in core_chain]
    
    return weighted_dtw(
        sequence1=src_chain,
        sequence2=core_chain,
        weights=weights,
        distance_fn=char_ngram_cosine_distance
    )
```

**Why character n-grams for Chinese?**
- Each Chinese character carries semantic meaning
- Character-level similarity captures pattern essence
- n=1 or 2 balances precision and context

### Entropy Chain Distance

Converts entropy floats to tokens for DTW:

```python
def entropy_distance(core_rec, src_rec, scale=1000.0):
    core_entropies = extract_entropy_list(core_rec)
    src_entropies = extract_entropy_list(src_rec)
    
    # Convert to tokens: 0.123 -> "E000123"
    core_tokens = entropy_to_tokens(core_entropies, scale)
    src_tokens = entropy_to_tokens(src_entropies, scale)
    
    return weighted_dtw(
        sequence1=src_tokens,
        sequence2=core_tokens,
        weights=[1.0] * len(core_tokens),  # uniform
        distance_fn=char_ngram_cosine_distance
    )
```

### Combined Distance

```python
D_combined = λ × D_pattern + (1-λ) × D_entropy
```

## Implementation Details

### Weighted DTW Algorithm

The weighted DTW extends standard DTW by:
1. Allowing per-column weights on sequence2 (core set)
2. Accumulating weighted cost along the path
3. Normalizing by total weight to get average distance

**Time Complexity:** O(n×m×T²) where T is average sequence length
**Space Complexity:** O(T²)

### Hungarian Algorithm

Uses scipy's `linear_sum_assignment`:
- Finds minimum-cost perfect bipartite matching
- Guarantees optimal solution in O(n³) time
- Handles n×m matrices where m ≥ n

## Example Workflow

```bash
# Step 1: Annotate patterns (from annotation/)
python ../annotation/annotate_cot_patterns.py ...

# Step 2: Compute entropy (from annotation/)
python ../annotation/compute_cot_entropy.py ...

# Step 3: Build core set with TF-IDF weights
python compute_pattern_tfidf_importance.py \
  --input_path ../../data/annotated/core_candidates.jsonl \
  --output_path ../../data/core_set.jsonl

# Step 4: Select data from pool
python data_selection.py \
  --core_path ../../data/core_set.jsonl \
  --source_path ../../data/annotated/source_pool.jsonl \
  --output_path ../../data/selected/cotp_10B.jsonl \
  --lambda_weight 0.8 \
  --ngram_n 2
```

## Ablation Results

From paper Table 3:

| Configuration | AIME 2025 | BeyondAIME | AVG |
|--------------|-----------|------------|-----|
| CoTP (n=1,2, λ=0.8) | **28.02** | **10.20** | **37.53** |
| w/o entropy (λ=1.0) | 21.46 | 6.30 | 29.93 |
| n-gram n=2 only | 18.33 | 6.50 | 29.12 |
| w/o importance | 19.69 | 6.60 | 29.66 |

**Key Findings:**
- Entropy is critical (+7.60% on average)
- n=1 or 2 works best (n=1,2 mixed)
- Pattern importance weights matter (+7.87%)
- λ=0.8 balances pattern focus with entropy diversity

## Notes

- Ensure core set has `pattern_with_weight` field
- Source pool must have same schema as core set
- For large source pools (>100k), consider chunking
- Distance computation can be parallelized (future work)
