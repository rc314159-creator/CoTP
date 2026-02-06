# CoTP Source Code

Core implementation of the CoTP framework.

## Directory Structure

```
source_code/
├── annotation/              # Pattern and entropy annotation
│   ├── annotate_cot_patterns.py    # Annotate reasoning patterns
│   └── compute_cot_entropy.py      # Compute token entropy
├── data_selection/          # Data selection with Hungarian algorithm
│   ├── data_selection.py           # Main selection algorithm
│   └── compute_pattern_tfidf_importance.py  # TF-IDF weights
├── cot_generation/          # CoT generation utilities
│   └── generate_cot.py             # Generate CoT sequences
├── pretrain/                # Mid-training scripts
│   ├── pretrain_gpt.py             # GPT-style pre-training
│   └── pretrain_gpt.sh             # Training script
├── sft/                     # Supervised fine-tuning
│   └── settings.json               # SFT configuration
└── rl/                      # Reinforcement learning (GSPO)
    ├── gspo_config.py              # GSPO configuration
    ├── grpo_trainer.py             # GRPO trainer
    ├── megatron_gspo_loss.py       # Megatron GSPO loss
    ├── general_runner.py           # General RL runner
    └── run_gspo.sh                 # GSPO training script
```

## Key Components

### 1. Pattern Annotation (`annotation/`)

- **annotate_cot_patterns.py**: Extracts atomic reasoning patterns from CoT sequences
  - Uses strong reasoning models (e.g., DeepSeek-R1)
  - Supports batch processing with vLLM
  - Outputs structured pattern chains

- **compute_cot_entropy.py**: Computes token-level entropy
  - Measures uncertainty/information gain
  - Used for fine-grained reasoning analysis

### 2. Data Selection (`data_selection/`)

- **data_selection.py**: Core selection algorithm
  - Implements weighted DTW for pattern/entropy distance
  - Hungarian algorithm for optimal assignment
  - Dual-granularity matching (pattern chain + token entropy)

- **compute_pattern_tfidf_importance.py**: Pattern importance weighting
  - TF-IDF based importance scores
  - Identifies high-value patterns

### 3. Training Pipeline

- **pretrain/**: Mid-training with CoTP data
- **sft/**: Supervised fine-tuning configuration
- **rl/**: GSPO reinforcement learning

## Usage Examples

See main README.md for detailed usage examples.

## Implementation Details

### Weighted DTW Algorithm

The weighted DTW algorithm combines:
1. **Pattern chain distance**: Character n-gram cosine distance with TF-IDF weights
2. **Entropy chain distance**: Token entropy alignment with uniform weights

Distance formula:
```
D_combined = λ × D_pattern + (1-λ) × D_entropy
```

where λ ∈ [0,1] balances the two components (λ=0.8 works well).

### Hungarian Assignment

Given n core samples and m source samples (m ≥ n):
1. Compute n×m cost matrix using weighted DTW
2. Apply Hungarian algorithm for minimum-cost assignment
3. Select matched source samples

Time complexity: O(n × m × T²) where T is average sequence length.
