# Contributing to CoTP

Thank you for your interest in contributing to CoTP! This document provides guidelines for contributing to the project.

## Ways to Contribute

### 1. Report Bugs

Found a bug? Please open an issue with:
- Clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Python version, GPU, etc.)
- Error messages/logs

### 2. Suggest Features

Have an idea? Open an issue with:
- Use case description
- Proposed solution/implementation
- Potential impact
- Any relevant examples or references

### 3. Submit Code

#### Pull Request Process

1. **Fork the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/CoTP.git
   cd CoTP
   ```

2. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make your changes**
   - Follow the code style (see below)
   - Add tests if applicable
   - Update documentation

4. **Test your changes**
   ```bash
   # Run existing tests
   pytest tests/
   
   # Test your specific feature
   python your_script.py --test_mode
   ```

5. **Commit with clear messages**
   ```bash
   git commit -m "Add feature: brief description"
   ```

6. **Push and create PR**
   ```bash
   git push origin feature/your-feature-name
   ```
   Then open a Pull Request on GitHub.

#### Code Style

- Follow PEP 8 for Python code
- Use type hints where appropriate
- Add docstrings for functions/classes
- Keep functions focused and modular
- Comment complex logic

Example:
```python
def compute_distance(
    seq1: List[str],
    seq2: List[str],
    weights: Optional[List[float]] = None
) -> float:
    """
    Compute weighted DTW distance between two sequences.
    
    Args:
        seq1: First sequence
        seq2: Second sequence
        weights: Optional weights for seq2 elements
        
    Returns:
        Normalized DTW distance
    """
    # Implementation here
    pass
```

### 4. Improve Documentation

Documentation improvements are always welcome:
- Fix typos or unclear explanations
- Add examples or tutorials
- Improve API documentation
- Translate to other languages

### 5. Share Results

Used CoTP in your research? Share:
- Performance results on new benchmarks
- Adaptations to new domains
- Insights or best practices
- Case studies

## Development Setup

### Environment

```bash
# Clone repo
git clone https://github.com/YOUR_USERNAME/CoTP.git
cd CoTP

# Create environment
conda create -n cotp-dev python=3.10
conda activate cotp-dev

# Install in development mode
pip install -e .
pip install -r requirements-dev.txt
```

### Running Tests

```bash
# Unit tests
pytest tests/unit/

# Integration tests
pytest tests/integration/

# Specific test
pytest tests/test_data_selection.py -v
```

### Code Quality

```bash
# Format code
black source_code/
isort source_code/

# Type checking
mypy source_code/

# Linting
flake8 source_code/
pylint source_code/
```

## Areas Needing Contributions

### High Priority

1. **Performance Optimization**
   - GPU acceleration for DTW
   - Parallel distance computation
   - Memory-efficient implementations

2. **Testing**
   - Unit tests for core algorithms
   - Integration tests for pipeline
   - Benchmark scripts

3. **Documentation**
   - More examples and tutorials
   - Domain-specific guides
   - Video walkthroughs

### Medium Priority

4. **New Features**
   - Support for more model architectures
   - Additional distance metrics
   - Incremental selection algorithms

5. **Tooling**
   - Web UI for visualization
   - Data inspection tools
   - Training monitoring dashboards

### Low Priority

6. **Integrations**
   - HuggingFace Datasets integration
   - Weights & Biases logging
   - MLflow tracking

## Review Process

1. Maintainers will review your PR within 1-2 weeks
2. Feedback will be provided via PR comments
3. Address feedback and update PR
4. Once approved, maintainer will merge

## Code of Conduct

### Our Standards

- Be respectful and inclusive
- Welcome diverse perspectives
- Focus on constructive feedback
- Prioritize community benefit

### Unacceptable Behavior

- Harassment or discrimination
- Trolling or inflammatory comments
- Personal attacks
- Sharing private information

### Enforcement

Violations will result in:
1. Warning
2. Temporary ban
3. Permanent ban (severe cases)

Report violations to: zhangxuemiao@pku.edu.cn

## License

By contributing, you agree that your contributions will be licensed under the Apache License 2.0.

## Questions?

- Open a discussion on GitHub
- Email: zhangxuemiao@pku.edu.cn
- Check the FAQ: docs/faq.md

## Acknowledgments

Contributors will be acknowledged in:
- README.md
- Release notes
- Paper acknowledgments (for significant contributions)

Thank you for helping improve CoTP! 🎉
