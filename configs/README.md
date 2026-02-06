# CoTP Project Configuration Examples

This directory contains example configuration files for different stages of the CoTP framework.

## Configuration Files

### data_selection_config.yaml

Configuration for the data selection stage:

```yaml
core_set:
  path: "data/core_set.jsonl"
  size: 1000
  
source_pool:
  path: "data/annotated/source_pool.jsonl"
  size: 100000

selection:
  lambda_weight: 0.8  # Balance pattern vs entropy
  ngram_n: 2          # Character n-gram size
  pattern_weight_epsilon: 1.0e-6
  entropy_scale: 1000.0
  entropy_width: 6

output:
  path: "data/selected/cotp_data.jsonl"
```

### mid_training_config.yaml

Configuration for mid-training stage:

```yaml
model:
  name: "85A6B_MoE"
  checkpoint: "path/to/pretrained/checkpoint"
  
data:
  cotp_data: "data/selected/cotp_data.jsonl"
  general_data: "data/KnowEdu.jsonl"
  blend_ratio: [1, 2]  # CoTP:General = 1:2
  total_tokens: "30B"
  
training:
  batch_size: 256
  learning_rate: 1.0e-4
  scheduler: "WSD"
  max_length: 16384
  epochs: 1
  
optimization:
  optimizer: "Adam"
  weight_decay: 0.01
  warmup_steps: 1000
  gradient_clipping: 1.0
```

### sft_config.yaml

Configuration for supervised fine-tuning:

```yaml
model:
  checkpoint: "path/to/mid-trained/checkpoint"

data:
  train_path: "data/examples/sft_data_example.jsonl"
  eval_path: "data/examples/sft_eval.jsonl"
  max_length: 16384
  
training:
  batch_size: 256
  epochs: 3
  learning_rate: 5.0e-6
  scheduler: "cosine"
  warmup_ratio: 0.03
  
format:
  question_template: "{question}\n"
  answer_template: "{cot_answer}"
  answer_wrapper: "\\boxed{}"
```

### gspo_config.yaml

Configuration for GSPO reinforcement learning:

```yaml
model:
  checkpoint: "path/to/sft/checkpoint"

training:
  total_steps: 300
  batch_size: 512
  rollout_batch_size: 256
  epochs_per_step: 1
  learning_rate: 1.0e-6
  lr_schedule: "constant"
  
generation:
  max_length: 32768
  num_samples: 16
  temperature: 1.0
  top_p: 1.0
  
gspo:
  clip_range: [0.0003, 0.0004]
  value_loss_coef: 0.5
  entropy_coef: 0.01
  
reward:
  type: "math_verifier"
  check_boxed: true
```

## Usage

These are example configurations. Modify them based on your setup:

```bash
# Use with Python scripts
python source_code/pretrain/pretrain_gpt.py \
  --config configs/mid_training_config.yaml

# Use with Shell scripts
bash source_code/rl/run_gspo.sh \
  --config configs/gspo_config.yaml
```

## Notes

- Adjust paths to match your directory structure
- Scale batch sizes based on available GPU memory
- Monitor training curves and adjust hyperparameters
- See paper Appendix C for full experimental details
