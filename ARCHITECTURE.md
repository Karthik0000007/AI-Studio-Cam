# AI Studio Cam Architecture

## Overview

AI Studio Cam is a real-time AI-powered memory system that captures video from a camera, detects objects using computer vision models, and stores visual memories with semantic search capabilities.

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Main Application                       │
│                           (main.py)                          │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │   Camera     │  │    Voice     │  │      Memory         │ │
│  │   Handler    │  │  Processor   │  │      Manager        │ │
│  │             │  │             │  │                     │ │
│  │ - Capture   │  │ - Listen    │  │ - Save snapshots   │ │
│  │ - Detect    │  │ - Speak     │  │ - Generate embeddings│ │
│  │ - Annotate  │  │ - Process   │  │ - FAISS search     │ │
│  └──────┬──────┘  └──────┬──────┘  └──────────┬──────────┘ │
│         │                │                    │             │
│         ▼                ▼                    ▼             │
│  ┌─────────────────────────────────────────────────────────┐│
│  │                    External Libraries                     ││
│  │  - OpenCV (camera)  - Whisper (STT)  - pyttsx3 (TTS)   ││
│  │  - Ultralytics (YOLO)  - OpenCLIP (embeddings)          ││
│  │  - FAISS (vector search)  - PyTorch (CNN)               ││
│  └─────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘
```

## Core Modules

### Camera Handler (`core/camera_handler.py`)

Manages camera operations and object detection.

**Responsibilities:**
- Camera initialization with fallback support for multiple backends
- Frame capture with error handling
- Object detection using YOLO or custom CNN
- Frame annotation with detection results

**Key Classes:**
- `CameraHandler`: Main camera management class
- `CNNObjectDetector`: CNN-based object detection wrapper

### Memory Manager (`core/memory_manager.py`)

Manages visual memory, embeddings, and local storage.

**Responsibilities:**
- CLIP-based image embedding generation
- FAISS vector index management
- Snapshot storage with metadata
- Object-based and time-based querying
- Semantic similarity search

**Key Methods:**
- `save_snapshot()`: Save frame with embedding
- `query_by_object()`: Find snapshots containing specific objects
- `query_recent()`: Get recent snapshots
- `search_similar_scene()`: Semantic search using CLIP text embeddings
- `find_last_seen_object()`: Find when an object was last detected

### Voice Processor (`core/voice_processor.py`)

Handles voice input, transcription, and text-to-speech.

**Responsibilities:**
- Audio capture via sounddevice
- Speech-to-text via Whisper
- Text-to-speech via pyttsx3
- Query parsing and response generation

**Key Methods:**
- `listen()`: Capture and transcribe voice input
- `speak()`: Convert text to speech
- `process_query()`: Process voice commands and generate responses

## Training Pipeline

### CNN Training (`training/train_cnn_model_coco_lightning.py`)

Lightning-based training pipeline with Optuna hyperparameter optimization.

**Features:**
- Multi-label classification on COCO dataset
- Weighted sampling for class imbalance
- Hyperparameter tuning with Optuna
- Automatic checkpointing
- Early stopping

**Model Architecture:**
- Custom CNN with residual blocks
- Adaptive average pooling
- Configurable dropout

## Data Flow

```
Camera Frame
     │
     ▼
┌────────────┐
│  Capture    │
│  Frame      │
└─────┬──────┘
      │
      ▼
┌────────────┐     ┌────────────┐
│   Detect    │────▶│   Annotate  │
│   Objects   │     │   Frame    │
└─────┬──────┘     └─────┬──────┘
      │                   │
      ▼                   ▼
┌────────────┐     ┌────────────┐
│  Generate   │     │  Display   │
│  Embedding  │     │  Frame     │
└─────┬──────┘     └────────────┘
      │
      ▼
┌────────────┐
│  Store in   │
│  FAISS +    │
│  Metadata   │
└────────────┘
```

## Storage

### Local Storage
- `memory/snapshots/`: JPEG images of captured frames
- `memory/metadata.json`: JSON metadata for each snapshot
- `memory/embeddings.faiss`: FAISS vector index

### Model Storage
- `models/yolov8n.pt`: Pre-trained YOLO model
- `checkpoints/`: Lightning CNN checkpoints

## Configuration

### Environment Variables
- `AI_STUDIO_CAM_CAMERA_INDEX`: Camera device index or path
- `AI_STUDIO_CAM_WIDTH`: Capture width (default: 1280)
- `AI_STUDIO_CAM_HEIGHT`: Capture height (default: 720)
- `AI_STUDIO_CAM_SCAN_ALL_DEVICES`: Scan all /dev/video* devices
- `MONGODB_URI`: Optional MongoDB connection string
- `LOG_LEVEL`: Logging level (default: INFO)

## Security Considerations

- No hardcoded secrets
- Environment variables for sensitive configuration
- .gitignore excludes model files and memory data
- Docker image runs as non-root (can be configured)

## Performance Considerations

- YOLO: ~45-70ms per frame
- Custom CNN: ~30-50ms per frame
- CLIP embedding: ~100ms per frame
- FAISS search: <1ms for typical datasets

## Deployment Options

1. **Local Python**: `pip install -r requirements.txt && python main.py`
2. **pixi**: `pixi install && pixi run python main.py`
3. **Docker**: `docker-compose up`
4. **Development**: `pip install -e ".[dev]"`

## Dependencies

| Category | Library | Purpose |
|----------|---------|---------|
| CV | OpenCV | Camera capture, image processing |
| ML | PyTorch | Deep Learning framework |
| Detection | Ultralytics YOLO | Object detection |
| Embeddings | OpenCLIP | Image/text embeddings |
| Search | FAISS | Vector similarity search |
| Audio | Whisper, pyttsx3 | Speech recognition/synthesis |
| Data | Lightning, Optuna | Training pipeline |
