# Changelog

All notable changes to AI Studio Cam will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0rc1] - 2026-12-28

### Added
- New `ai_studio_cam` package with an `aisc --version` command
- `scripts/check.py`, which runs linting, format check, type check and tests
- Locked dependencies in `uv.lock`
- `aisc models` to download models and verify their checksums
- `aisc doctor` to check every component and suggest fixes
- `aisc cameras` and `aisc run`, with YOLOX detection and automatic camera recovery
- Visual memory with `aisc run --memory`: event-driven snapshots, pixelated faces, last-seen
  times, retention limits and recovery after a crash
- `aisc search`, which answers questions in English and Japanese by object, time and meaning
- `aisc serve`: a web interface in English and Japanese for the live view, memories and settings,
  and a local API that refuses requests from other websites
- Optional voice questions in English and Japanese, recognised on this computer. Voice can pause
  the camera but never delete anything
- `scripts/bench.py` and `docs/BENCHMARKS.md`, which measure the running app against fixed targets
- A measured comparison of search models, the accuracy of both detectors and their known weak spots
  in `docs/EVALUATION.md`
- `docs/PRIVACY_DESIGN.md`, `docs/THREAT_MODEL.md` and `docs/AI_SYSTEM_CARD.md`
- A new README in English and Japanese with a demo, `docs/ARCHITECTURE.md`, records of the main
  decisions, and `docs/THIRD_PARTY.md`

### Fixed
- ONNX Runtime no longer sends usage events to Microsoft, which its official builds do by default.
  On Ubuntu it contacted a server a few seconds after a model was opened
- A partly damaged database no longer stops the app from starting. The file and the pictures are
  kept, and the app says what is wrong
- An object in a picture that you saved yourself always counts as seen
- Starting the app right after closing it no longer says that it is already running
- Detection no longer slows down to a fifth of its speed while a memory is being encoded
- Searching 10,000 memories takes less than half as long, because the database has more indexes
- `AISC_PROVIDER=cuda` reports missing NVIDIA libraries instead of silently using the processor

### Changed
- Version 2.0 is a complete rebuild for Python 3.12 and 3.13, using uv
- Hatchling replaces the broken build configuration

### Removed
- The 0.1 application, its CNN training code and its bundled model weights
- Docker, pixi and `requirements.txt` installation

## Changes after 0.1.0, before the rebuild

### Added
- Comprehensive test suite with pytest for all core modules
- MIT License file
- CONTRIBUTING.md with contribution guidelines
- pyproject.toml for modern Python packaging
- .env.example for environment variable configuration
- GitHub Actions CI/CD workflow
- Dockerfile and docker-compose.yml for containerized deployment
- .dockerignore for optimized Docker builds
- Architecture documentation (ARCHITECTURE.md)
- CHANGELOG.md for tracking changes

### Changed
- Fixed src directory reference in main.py (removed non-existent path)
- Improved project structure documentation

### Security
- Added .env.example to prevent accidental secret commits
- Added bandit security linter to CI pipeline
- Added safety dependency check to CI pipeline

## [0.1.0] - 2024-08

### Added
- Real-time camera feed with OpenCV
- Dual model support: YOLO and Custom CNN
- CLIP-based visual embeddings with FAISS search
- Voice interface with Whisper speech recognition
- Text-to-speech with pyttsx3
- Persistent memory storage with local JSON + FAISS index
- Lightning-based CNN training pipeline with Optuna hyperparameter tuning
- Linux virtual camera launcher script
- pixi workspace configuration
- Runtime keyboard controls for model switching, confidence adjustment, memory management
- Voice commands for object recall, time-based recall, and semantic search
