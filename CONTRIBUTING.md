# Contributing to AI Studio Cam

Thank you for your interest in contributing to AI Studio Cam! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/ai-studio-cam.git`
3. Create a virtual environment: `python -m venv venv && source venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Install dev dependencies: `pip install -e ".[dev]"`

## Development Setup

### Using pixi (recommended)
```bash
pixi install
pixi run python main.py
```

### Using pip
```bash
pip install -r requirements.txt
pip install -e ".[dev]"
python main.py
```

## Code Style

- Follow PEP 8 guidelines
- Use type hints where appropriate
- Line length: 100 characters
- Use black for formatting: `black .`
- Use flake8 for linting: `flake8 .`

## Testing

Run tests with pytest:
```bash
pytest
```

Run with coverage:
```bash
pytest --cov=core --cov=training
```

All new features should include tests.

## Pull Request Process

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes
3. Add tests for new functionality
4. Ensure all tests pass: `pytest`
5. Update documentation if needed
6. Submit a pull request

## Commit Message Format

Use conventional commits:
- `feat:` new feature
- `fix:` bug fix
- `docs:` documentation changes
- `refactor:` code refactoring
- `test:` adding or updating tests
- `chore:` maintenance tasks

## Reporting Issues

When reporting issues, please include:
- Python version
- Operating system
- Camera type (if applicable)
- Steps to reproduce
- Expected behavior
- Actual behavior

## Code of Conduct

Be respectful and constructive in all interactions.
