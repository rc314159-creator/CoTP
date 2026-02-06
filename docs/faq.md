# Frequently Asked Questions (FAQ)

## General Questions

### Q: What is CoTP?

**A:** CoTP (Chains of Thought Patterns) is a framework for selecting high-value reasoning data to expand the reasoning potential of foundation models. It uses dual-granularity weighted DTW and Hungarian algorithm to match source data with a core reference set enriched with valuable reasoning patterns.

### Q: What makes CoTP different from other data selection methods?

**A:** CoTP is unique in three ways:
1. **Theoretical foundation**: First to define "reasoning potential" as inverse of expected attempts
2. **Dual-granularity**: Combines reasoning pattern chains AND token entropy for selection
3. **Atomic patterns**: Extracts general-purpose, reusable reasoning patterns, not problem-specific steps

### Q: What are the main benefits?

**A:** 
- 9.58% improvement on AIME 2024/2025 with only 10B tokens
- 7.81% boost in downstream RL performance
- Maintains general performance while improving reasoning
- Scalable to 60B+ tokens with continued improvement

## Data Requirements

### Q: What kind of data do I need?

**A:** You need:
1. **CoT sequences**: Chain-of-thought reasoning for math/logic problems
2. **Correct answers**: To filter high-quality data
3. **Diversity**: Problems spanning different difficulty levels and types
4. **Volume**: For source pool, 10k-100k+ samples recommended

### Q: How do I build a good core set?

**A:** Follow these steps:
1. Sample diverse, high-quality problems (1k-2k recommended)
2. Generate multiple CoT solutions per problem (4-8 per problem)
3. Manually verify correctness and quality
4. Annotate with pattern chains
5. Compute TF-IDF importance weights
6. Keep solutions with distinctive, high-importance patterns

### Q: Can I use CoTP with non-mathematical domains?

**A:** Yes! While our paper focuses on mathematical reasoning, the framework is domain-agnostic. You'll need:
- Domain-appropriate CoT data
- A strong model for pattern annotation
- Adjusted pattern definitions for your domain

## Technical Questions

### Q: Why use character n-grams for Chinese patterns?

**A:** Each Chinese character carries semantic meaning, making character-level similarity effective. n=1 or 2 balances precision and context. For other languages, you may need to adjust the granularity.

### Q: What is the optimal lambda_weight?

**A:** λ=0.8 works well (80% pattern, 20% entropy). This gives:
- Strong pattern matching (high-value reasoning paradigms)
- Some entropy diversity (avoid over-fitting to patterns)

Adjust based on your goals:
- Higher λ → more pattern-focused
- Lower λ → more entropy-driven diversity

### Q: How long does data selection take?

**A:** Time depends on sizes:
- **Core set**: n samples
- **Source pool**: m samples
- **Time complexity**: O(n × m × T²) where T = avg sequence length

Example: n=1000, m=100k, T=500 → ~few hours on CPU, ~30min with optimization

### Q: Can I parallelize the selection?

**A:** Yes! You can:
1. Chunk the source pool and process in parallel
2. Compute distance matrix rows in parallel
3. Use GPU for entropy computation
4. Current code uses CPU for DTW; GPU version is future work

## Model Training

### Q: What models can I use?

**A:** CoTP is model-agnostic. The paper uses:
- **Base model**: 85A6B MoE (Mixture of Experts)
- **Annotation model**: DeepSeek-R1 or similar
- **Entropy model**: Same or smaller model

You can adapt to:
- LLaMA, Qwen, GLM, etc.
- Different sizes (7B, 14B, 70B+)
- Different architectures (dense, MoE)

### Q: Do I need to do mid-training, SFT, and RL?

**A:** It depends:
- **Mid-training**: Essential for expanding reasoning potential
- **SFT**: Recommended to enable long-CoT generation
- **RL**: Optional, but maximizes performance (leverages expanded potential)

You can skip SFT if your model already generates long CoTs well.

### Q: How much compute do I need?

**A:** Rough estimates for 7B-14B models:
- **Annotation**: 4-8 × A100 GPUs, few hours for 100k samples
- **Mid-training**: 16-32 × A100 GPUs, 1-2 days for 30B tokens
- **SFT**: 8-16 × A100 GPUs, few hours
- **RL**: 16-32 × A100 GPUs, 1-2 days

Scale up for larger models (70B+).

### Q: Can I use DeepSpeed or FSDP?

**A:** Yes! The training scripts support:
- DeepSpeed ZeRO (all stages)
- PyTorch FSDP
- Megatron-LM (for very large models)

See training configs for examples.

## Results & Evaluation

### Q: How do I evaluate reasoning potential?

**A:** Use pass@k metrics with multiple sampling attempts:
1. Sample k responses per problem
2. Check if any response is correct
3. Pass@k = fraction of problems with ≥1 correct response

Higher pass@k → higher reasoning potential.

### Q: Why does my model not improve on general tasks?

**A:** CoTP is designed to:
- Maintain general performance (not improve it)
- Focus on expanding reasoning for challenging tasks

If general performance drops, check:
- Data blend ratio (try more general data)
- Mid-training length (may be overfitting to reasoning)
- SFT data quality

### Q: How do I know if pattern selection is working?

**A:** Check these indicators:
1. **Pattern diversity**: Selected data has diverse pattern chains
2. **Distance metrics**: Average distance to core set is low
3. **Downstream performance**: Improvements on reasoning benchmarks
4. **Ablation**: Compare with random selection or no selection

## Troubleshooting

### Q: Pattern annotation fails or outputs invalid JSON

**A:** Try:
1. Check model compatibility (prefer DeepSeek-R1, Qwen-72B+)
2. Increase max_new_tokens (patterns need ~1k-2k tokens)
3. Use temperature=0 for deterministic outputs
4. Check the JSON extraction regex in the code
5. Manually inspect a few outputs to debug

### Q: Data selection is too slow

**A:** Optimizations:
1. Use smaller core set (500-1000 samples sufficient)
2. Pre-filter source pool (remove duplicates, low-quality)
3. Chunk source pool and process in batches
4. Consider approximate methods (future work)

### Q: Selected data doesn't improve performance

**A:** Debug checklist:
- [ ] Core set quality (manually verified?)
- [ ] Pattern annotation quality (spot check)
- [ ] Entropy computation correct (check output format)
- [ ] Lambda_weight appropriate (try 0.8)
- [ ] Training configuration (learning rate, batch size)
- [ ] Evaluation setup (correct benchmarks, pass@k)

### Q: Out of memory during annotation/entropy computation

**A:** Solutions:
1. Reduce batch_size
2. Reduce gpu_memory_utilization (try 0.7-0.8)
3. Use smaller model if possible
4. Use tensor_parallel_size > 1 for multi-GPU
5. Process in chunks if needed

## Advanced Usage

### Q: Can I combine CoTP with other data selection methods?

**A:** Yes! CoTP can complement:
- Difficulty-based selection (use as core set criteria)
- Diversity sampling (combine with CoTP scores)
- Active learning (use CoTP to select high-value labels)

### Q: How do I extend CoTP to new reasoning patterns?

**A:** Steps:
1. Design new pattern taxonomy for your domain
2. Update annotation prompt with new pattern categories
3. Retrain annotation model (optional) or use few-shot
4. Re-annotate core set and source pool
5. Re-run selection pipeline

### Q: Can I use CoTP for continual learning?

**A:** Yes, potential workflow:
1. Start with initial core set
2. Train model with CoTP-selected data
3. Generate new CoT data with trained model
4. Annotate and select new high-value data
5. Continue mid-training (incrementally)
6. Iterate

## Getting Help

### Q: Where can I get more help?

**A:** Resources:
1. **Paper**: Read full paper for detailed methodology
2. **Code**: Check source code comments and READMEs
3. **Issues**: Open GitHub issue for bugs/questions
4. **Email**: Contact authors (see main README)
5. **Community**: Join discussions (coming soon)

### Q: How can I contribute?

**A:** We welcome:
- Bug reports and fixes
- Documentation improvements
- New features and extensions
- Performance optimizations
- Domain-specific adaptations

See CONTRIBUTING.md for guidelines.

---

**Didn't find your question?** Open an issue on GitHub or contact us!
