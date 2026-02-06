# CoTP Data Directory

This directory contains example datasets for the CoTP framework.

## Directory Structure

```
data/
├── examples/          # Example datasets
│   ├── core_set_example.jsonl      # Example core set with high-value patterns
│   ├── mid-train_data_example.jsonl # Example mid-training data
│   ├── sft_data_example.jsonl       # Example SFT data
│   └── rl_data_example.jsonl        # Example RL data
├── input/             # Place your input CoT data here
├── annotated/         # Annotated data with patterns
├── selected/          # Selected CoTP data
└── processed/         # Processed data for training
```

## Data Format

### Core Set Format

Each line in `core_set_example.jsonl` contains:

```json
{
  "identity": "unique_id",
  "question": "Your problem",
  "question_type": "math",
  "answer": "Final answer",
  "cot": "Chain of thought reasoning...",
  "pattern": {
    "pattern_list": [...],
    "how_CoT_utilizes_patterns_in_this_case": {...}
  },
  "pattern_with_weight": {
    "Pattern Name": 0.85
  },
  "output_token_entropies": [...]
}
```

### Mid-Training Data Format

Standard format for mid-training with CoTP selected data.

### SFT Data Format

Format for supervised fine-tuning stage.

### RL Data Format

Format for reinforcement learning stage.

## Usage

1. Place your raw CoT data in `data/input/`
2. Run annotation scripts to generate `data/annotated/`
3. Run selection to get `data/selected/cotp_data.jsonl`
4. Process for training into `data/processed/`

## Download Full Dataset

The full CoTP dataset will be released soon. Stay tuned!

**Size**: ~10B tokens  
**Format**: JSONL  
**License**: Apache 2.0
