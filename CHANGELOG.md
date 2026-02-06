# Changelog

All notable changes to CoTP will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial public release
- Core data selection algorithm with weighted DTW
- Pattern annotation scripts
- Entropy computation utilities
- Example datasets
- Comprehensive documentation

### Coming Soon
- Full dataset release (10B tokens)
- Model checkpoints
- Training recipes
- Evaluation scripts
- Web visualization interface

## [1.0.0] - 2026-02-XX

### Added
- **Core Algorithm**
  - Dual-granularity weighted DTW implementation
  - Hungarian assignment algorithm for optimal matching
  - Pattern chain extraction and similarity computation
  - Token entropy calculation and alignment

- **Data Pipeline**
  - Pattern annotation with vLLM integration
  - TF-IDF importance weighting
  - Batch processing support
  - JSONL I/O utilities

- **Documentation**
  - Main README with quick start
  - Algorithm details and theoretical background
  - FAQ and troubleshooting guide
  - Contributing guidelines
  - Example configurations

- **Examples**
  - Core set example (1k samples)
  - Mid-training data example
  - SFT data example
  - RL data example

### Features
- Supports multiple model architectures (MoE, dense)
- Compatible with DeepSeek-R1, Qwen, and other HF models
- Configurable lambda weighting for pattern/entropy balance
- Efficient batch processing with vLLM
- Robust JSON parsing for pattern extraction

### Performance
- 9.58% improvement on AIME 2024 & 2025
- 7.81% boost in RL upper bound
- Scalable to 60B+ tokens
- Maintains general task performance

## Paper History

### ICLR 2026 (Accepted)
- **Title**: Expanding Reasoning Potential in Foundation Model by Learning Diverse Chains of Thought Patterns
- **Authors**: Xuemiao Zhang, Can Ren, Chengying Tu, Rongxiang Weng, Shuo Wang, Hongfei Yan, Jingang Wang, Xunliang Cai
- **Affiliations**: Peking University, Meituan
- **arXiv**: [2509.21124](https://arxiv.org/html/2509.21124v2)

### Key Contributions
1. First theoretical definition of reasoning potential
2. Abstraction of atomic reasoning patterns
3. Dual-granularity data selection framework
4. CoTP dataset construction methodology

---

## Future Roadmap

### Version 1.1 (Target: Q2 2026)
- [ ] Full dataset release (10B tokens)
- [ ] Pre-trained model checkpoints
- [ ] Complete training scripts
- [ ] Evaluation benchmark suite
- [ ] Performance profiling tools

### Version 1.2 (Target: Q3 2026)
- [ ] GPU-accelerated DTW implementation
- [ ] Multi-domain support (code, logic, etc.)
- [ ] Interactive web interface
- [ ] Distributed selection for large-scale data
- [ ] Integration with popular frameworks

### Version 2.0 (Target: Q4 2026)
- [ ] Automatic pattern discovery
- [ ] Continual learning support
- [ ] Multi-modal reasoning patterns
- [ ] Advanced selection algorithms
- [ ] Comprehensive benchmarking suite

---

## Citation

If you use CoTP in your research, please cite:

```bibtex
@inproceedings{zhang2026cotp,
  title={Expanding Reasoning Potential in Foundation Model by Learning Diverse Chains of Thought Patterns},
  author={Zhang, Xuemiao and Ren, Can and Tu, Chengying and Weng, Rongxiang and Wang, Shuo and Yan, Hongfei and Wang, Jingang and Cai, Xunliang},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026}
}
```

---

**Note**: Dates are tentative and subject to change based on community feedback and development progress.
