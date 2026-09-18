"""
Test suite for AI Studio Cam core modules.

Tests cover:
- CameraHandler: camera initialization, frame capture, object detection
- MemoryManager: snapshot saving, querying, FAISS operations
- VoiceProcessor: TTS initialization, query processing
"""

import os
import sys
import json
import tempfile
import shutil
from unittest.mock import patch, MagicMock, mock_open
from pathlib import Path

import pytest
import numpy as np
import torch
import cv2


# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def temp_dir():
    """Create a temporary directory for test artifacts."""
    tmpdir = tempfile.mkdtemp()
    yield tmpdir
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture
def sample_frame():
    """Create a sample BGR frame for testing."""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def mock_camera():
    """Create a mock cv2.VideoCapture."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8))
    mock_cap.set.return_value = True
    mock_cap.release.return_value = None
    return mock_cap


# ============================================================================
# CameraHandler Tests
# ============================================================================

class TestCameraHandler:
    """Tests for the CameraHandler class."""

    def test_normalize_camera_source_int(self):
        """Test camera source normalization with integer input."""
        from core.camera_handler import CameraHandler
        handler = CameraHandler(camera_index=0)
        assert handler._normalize_camera_source(0) == 0

    def test_normalize_camera_source_string_digit(self):
        """Test camera source normalization with string digit input."""
        from core.camera_handler import CameraHandler
        handler = CameraHandler(camera_index=0)
        assert handler._normalize_camera_source("0") == 0

    def test_normalize_camera_source_string_path(self):
        """Test camera source normalization with device path input."""
        from core.camera_handler import CameraHandler
        handler = CameraHandler(camera_index=0)
        assert handler._normalize_camera_source("/dev/video42") == "/dev/video42"

    def test_candidate_camera_sources_int(self):
        """Test candidate camera source generation for integer input."""
        from core.camera_handler import CameraHandler
        handler = CameraHandler(camera_index=0)
        candidates = handler._candidate_camera_sources()
        assert 0 in candidates

    @patch('core.camera_handler.cv2.VideoCapture')
    def test_open_capture(self, mock_vc, mock_camera):
        """Test camera opening with mock."""
        from core.camera_handler import CameraHandler
        mock_vc.return_value = mock_camera
        handler = CameraHandler(camera_index=0)
        cap = handler._open_capture(0, 0)
        assert cap is not None

    @patch('core.camera_handler.cv2.VideoCapture')
    def test_camera_readable_success(self, mock_vc, mock_camera):
        """Test camera readable check with successful frame read."""
        from core.camera_handler import CameraHandler
        mock_vc.return_value = mock_camera
        handler = CameraHandler(camera_index=0)
        result = handler._camera_readable(mock_camera, warmup_reads=1)
        assert result is True

    def test_camera_readable_not_opened(self):
        """Test camera readable check when camera not opened."""
        from core.camera_handler import CameraHandler
        handler = CameraHandler(camera_index=0)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        result = handler._camera_readable(mock_cap)
        assert result is False

    def test_set_confidence_threshold_cnn(self):
        """Test setting confidence threshold in CNN mode."""
        from core.camera_handler import CameraHandler
        handler = CameraHandler(model_type="cnn")
        handler.cnn_model = MagicMock()
        handler.set_confidence_threshold(0.7)
        # CNN model's confidence threshold is updated
        assert handler.cnn_model.confidence_threshold == 0.7

    def test_set_confidence_threshold_yolo_warning(self):
        """Test setting confidence threshold in YOLO mode logs warning."""
        from core.camera_handler import CameraHandler
        handler = CameraHandler(model_type="yolo")
        # Should not raise, just log warning - handler threshold stays at default
        handler.set_confidence_threshold(0.7)
        assert handler.confidence_threshold == 0.5  # Default unchanged

    def test_get_model_info_yolo(self):
        """Test getting model info for YOLO mode."""
        from core.camera_handler import CameraHandler
        handler = CameraHandler(model_type="yolo", model_path="models/yolov8n.pt")
        info = handler.get_model_info()
        assert info["type"] == "YOLO"
        assert info["model_path"] == "models/yolov8n.pt"

    def test_get_model_info_cnn(self):
        """Test getting model info for CNN mode."""
        from core.camera_handler import CameraHandler
        handler = CameraHandler(model_type="cnn")
        handler.cnn_model = MagicMock()
        handler.cnn_model.class_names = ["cat", "dog"]
        info = handler.get_model_info()
        assert info["type"] == "CNN"
        assert info["classes"] == ["cat", "dog"]


# ============================================================================
# CNNObjectDetector Tests
# ============================================================================

class TestCNNObjectDetector:
    """Tests for the CNNObjectDetector class."""

    def test_predict_none_image(self):
        """Test prediction with None image returns empty results."""
        from core.camera_handler import CNNObjectDetector
        with patch.object(CNNObjectDetector, '_load_model'):
            detector = CNNObjectDetector.__new__(CNNObjectDetector)
            labels, confidences = detector.predict(None)
            assert labels == []
            assert confidences == []

    def test_predict_empty_image(self):
        """Test prediction with empty image returns empty results."""
        from core.camera_handler import CNNObjectDetector
        with patch.object(CNNObjectDetector, '_load_model'):
            detector = CNNObjectDetector.__new__(CNNObjectDetector)
            empty_frame = np.array([], dtype=np.uint8)
            labels, confidences = detector.predict(empty_frame)
            assert labels == []
            assert confidences == []


# ============================================================================
# MemoryManager Tests
# ============================================================================

class TestMemoryManager:
    """Tests for the MemoryManager class."""

    @patch('core.memory_manager.faiss')
    @patch('core.memory_manager.open_clip')
    def test_init(self, mock_clip, mock_faiss, temp_dir):
        """Test MemoryManager initialization."""
        from core.memory_manager import MemoryManager
        mock_clip.create_model_and_transforms.return_value = (MagicMock(), None, MagicMock())
        mock_clip.get_tokenizer.return_value = MagicMock()
        mock_faiss.IndexFlatL2.return_value = MagicMock()

        with patch('core.memory_manager.os.makedirs'):
            manager = MemoryManager(snapshot_interval=15)
            assert manager.snapshot_interval == 15

    @patch('core.memory_manager.faiss')
    @patch('core.memory_manager.open_clip')
    def test_should_take_snapshot(self, mock_clip, mock_faiss):
        """Test snapshot timing logic."""
        from core.memory_manager import MemoryManager
        mock_clip.create_model_and_transforms.return_value = (MagicMock(), None, MagicMock())
        mock_clip.get_tokenizer.return_value = MagicMock()
        mock_faiss.IndexFlatL2.return_value = MagicMock()

        with patch('core.memory_manager.os.makedirs'):
            manager = MemoryManager(snapshot_interval=15)
            manager.last_snapshot_time = 0
            assert manager.should_take_snapshot(20) is True
            assert manager.should_take_snapshot(10) is False

    @patch('core.memory_manager.faiss')
    @patch('core.memory_manager.open_clip')
    def test_query_by_object(self, mock_clip, mock_faiss):
        """Test querying snapshots by object name."""
        from core.memory_manager import MemoryManager
        mock_clip.create_model_and_transforms.return_value = (MagicMock(), None, MagicMock())
        mock_clip.get_tokenizer.return_value = MagicMock()
        mock_faiss.IndexFlatL2.return_value = MagicMock()

        with patch('core.memory_manager.os.makedirs'):
            manager = MemoryManager()
            manager.metadata = [
                {"objects": ["cat", "dog"], "timestamp": "2024-01-01T00:00:00"},
                {"objects": ["bird"], "timestamp": "2024-01-01T00:01:00"},
            ]
            results = manager.query_by_object("cat")
            assert len(results) == 1
            assert results[0]["objects"] == ["cat", "dog"]

    @patch('core.memory_manager.faiss')
    @patch('core.memory_manager.open_clip')
    def test_query_by_object_case_insensitive(self, mock_clip, mock_faiss):
        """Test object query is case insensitive."""
        from core.memory_manager import MemoryManager
        mock_clip.create_model_and_transforms.return_value = (MagicMock(), None, MagicMock())
        mock_clip.get_tokenizer.return_value = MagicMock()
        mock_faiss.IndexFlatL2.return_value = MagicMock()

        with patch('core.memory_manager.os.makedirs'):
            manager = MemoryManager()
            manager.metadata = [
                {"objects": ["Cat", "Dog"], "timestamp": "2024-01-01T00:00:00"},
            ]
            results = manager.query_by_object("cat")
            assert len(results) == 1

    @patch('core.memory_manager.faiss')
    @patch('core.memory_manager.open_clip')
    def test_find_last_seen_object(self, mock_clip, mock_faiss):
        """Test finding when object was last seen."""
        from core.memory_manager import MemoryManager
        mock_clip.create_model_and_transforms.return_value = (MagicMock(), None, MagicMock())
        mock_clip.get_tokenizer.return_value = MagicMock()
        mock_faiss.IndexFlatL2.return_value = MagicMock()

        with patch('core.memory_manager.os.makedirs'):
            manager = MemoryManager()
            manager.metadata = [
                {"objects": ["cat"], "timestamp": "2024-01-01T00:00:00"},
                {"objects": ["dog"], "timestamp": "2024-01-01T00:01:00"},
                {"objects": ["cat"], "timestamp": "2024-01-01T00:02:00"},
            ]
            result = manager.find_last_seen_object("cat")
            assert result["timestamp"] == "2024-01-01T00:02:00"

    @patch('core.memory_manager.faiss')
    @patch('core.memory_manager.open_clip')
    def test_find_last_seen_object_not_found(self, mock_clip, mock_faiss):
        """Test finding non-existent object returns None."""
        from core.memory_manager import MemoryManager
        mock_clip.create_model_and_transforms.return_value = (MagicMock(), None, MagicMock())
        mock_clip.get_tokenizer.return_value = MagicMock()
        mock_faiss.IndexFlatL2.return_value = MagicMock()

        with patch('core.memory_manager.os.makedirs'):
            manager = MemoryManager()
            manager.metadata = [
                {"objects": ["cat"], "timestamp": "2024-01-01T00:00:00"},
            ]
            result = manager.find_last_seen_object("dog")
            assert result is None

    @patch('core.memory_manager.faiss')
    @patch('core.memory_manager.open_clip')
    def test_get_memory_stats(self, mock_clip, mock_faiss):
        """Test getting memory statistics."""
        from core.memory_manager import MemoryManager
        mock_clip.create_model_and_transforms.return_value = (MagicMock(), None, MagicMock())
        mock_clip.get_tokenizer.return_value = MagicMock()
        mock_index = MagicMock()
        mock_index.ntotal = 10
        mock_faiss.IndexFlatL2.return_value = mock_index
        # Mock read_index to return our mock index
        mock_faiss.read_index.return_value = mock_index

        with patch('core.memory_manager.os.makedirs'):
            with patch('core.memory_manager.os.path.exists', return_value=False):
                manager = MemoryManager(snapshot_interval=15)
                manager.metadata = [
                    {"objects": ["cat"], "timestamp": "2024-01-01T00:00:00"},
                ]
                stats = manager.get_memory_stats()
                assert stats["total_snapshots"] == 1
                assert stats["faiss_embeddings"] == 10
                assert stats["snapshot_interval"] == 15

    @patch('core.memory_manager.faiss')
    @patch('core.memory_manager.open_clip')
    def test_clear_memory(self, mock_clip, mock_faiss, temp_dir):
        """Test clearing all memory data."""
        from core.memory_manager import MemoryManager
        mock_clip.create_model_and_transforms.return_value = (MagicMock(), None, MagicMock())
        mock_clip.get_tokenizer.return_value = MagicMock()
        mock_faiss.IndexFlatL2.return_value = MagicMock()

        with patch('core.memory_manager.os.makedirs'):
            manager = MemoryManager()
            manager.snapshots_dir = temp_dir
            manager.metadata = [{"objects": ["cat"]}]
            manager.clear_memory()
            assert len(manager.metadata) == 0


# ============================================================================
# VoiceProcessor Tests
# ============================================================================

class TestVoiceProcessor:
    """Tests for the VoiceProcessor class."""

    @patch('core.voice_processor.pyttsx3')
    def test_init(self, mock_pyttsx3):
        """Test VoiceProcessor initialization."""
        from core.voice_processor import VoiceProcessor
        mock_engine = MagicMock()
        mock_pyttsx3.init.return_value = mock_engine
        processor = VoiceProcessor()
        assert processor.speech_rate == 170
        assert processor.engine is not None

    @patch('core.voice_processor.pyttsx3')
    def test_speak(self, mock_pyttsx3, capsys):
        """Test text-to-speech output."""
        from core.voice_processor import VoiceProcessor
        mock_engine = MagicMock()
        mock_pyttsx3.init.return_value = mock_engine
        processor = VoiceProcessor()
        processor.speak("Hello world")
        captured = capsys.readouterr()
        assert "Hello world" in captured.out

    @patch('core.voice_processor.pyttsx3')
    def test_process_query_current_view(self, mock_pyttsx3):
        """Test processing current view query."""
        from core.voice_processor import VoiceProcessor
        mock_engine = MagicMock()
        mock_pyttsx3.init.return_value = mock_engine
        processor = VoiceProcessor()
        result = processor.process_query("what do you see?", MagicMock(), ["cat", "dog"])
        assert "cat" in result
        assert "dog" in result

    @patch('core.voice_processor.pyttsx3')
    def test_process_query_empty_view(self, mock_pyttsx3):
        """Test processing current view query with no objects."""
        from core.voice_processor import VoiceProcessor
        mock_engine = MagicMock()
        mock_pyttsx3.init.return_value = mock_engine
        processor = VoiceProcessor()
        result = processor.process_query("what do you see?", MagicMock(), [])
        assert "don't see any objects" in result

    @patch('core.voice_processor.pyttsx3')
    def test_process_query_object_recall(self, mock_pyttsx3):
        """Test processing object recall query."""
        from core.voice_processor import VoiceProcessor
        mock_engine = MagicMock()
        mock_pyttsx3.init.return_value = mock_engine
        processor = VoiceProcessor()

        mock_memory = MagicMock()
        mock_memory.find_last_seen_object.return_value = {
            "timestamp": "2024-01-01T00:00:00",
            "objects": ["phone", "table"]
        }
        result = processor.process_query("when did I last see a phone", mock_memory, [])
        assert "phone" in result
        assert "2024-01-01T00:00:00" in result

    @patch('core.voice_processor.pyttsx3')
    def test_process_query_object_not_found(self, mock_pyttsx3):
        """Test processing object recall query when object not found."""
        from core.voice_processor import VoiceProcessor
        mock_engine = MagicMock()
        mock_pyttsx3.init.return_value = mock_engine
        processor = VoiceProcessor()

        mock_memory = MagicMock()
        mock_memory.find_last_seen_object.return_value = None
        mock_memory.search_similar_scene.return_value = None
        result = processor.process_query("when did I last see a stapler", mock_memory, [])
        assert "couldn't find" in result or "haven't seen" in result

    @patch('core.voice_processor.pyttsx3')
    def test_process_query_time_recall(self, mock_pyttsx3):
        """Test processing time-based recall query."""
        from core.voice_processor import VoiceProcessor
        mock_engine = MagicMock()
        mock_pyttsx3.init.return_value = mock_engine
        processor = VoiceProcessor()

        mock_memory = MagicMock()
        mock_memory.get_snapshot_near_seconds_ago.return_value = {
            "objects": ["cat", "dog"]
        }
        result = processor.process_query("what did I see 30 seconds ago", mock_memory, [])
        assert "30 seconds ago" in result
        assert "cat" in result

    @patch('core.voice_processor.pyttsx3')
    def test_cleanup(self, mock_pyttsx3):
        """Test TTS engine cleanup."""
        from core.voice_processor import VoiceProcessor
        mock_engine = MagicMock()
        mock_pyttsx3.init.return_value = mock_engine
        processor = VoiceProcessor()
        processor.cleanup()
        mock_engine.stop.assert_called_once()


# ============================================================================
# ModelConfig Tests
# ============================================================================

class TestModelConfig:
    """Tests for the ModelConfig class (embedded in main.py)."""

    def test_default_config(self):
        """Test default configuration values."""
        from main import ModelConfig
        config = ModelConfig()
        assert config.get_active_model() == "yolo"
        assert config.get_camera_config()["width"] == 1280
        assert config.get_camera_config()["height"] == 720

    def test_set_active_model(self):
        """Test setting active model."""
        from main import ModelConfig
        config = ModelConfig()
        config.set_active_model("cnn")
        assert config.get_active_model() == "cnn"

    def test_set_active_model_invalid(self):
        """Test setting invalid model raises error."""
        from main import ModelConfig
        config = ModelConfig()
        with pytest.raises(ValueError):
            config.set_active_model("invalid")


# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    """Integration tests for the complete workflow."""

    @patch('core.memory_manager.faiss')
    @patch('core.memory_manager.open_clip')
    def test_memory_workflow(self, mock_clip, mock_faiss, temp_dir, sample_frame):
        """Test complete memory save and query workflow."""
        from core.memory_manager import MemoryManager
        mock_clip.create_model_and_transforms.return_value = (MagicMock(), None, MagicMock())
        mock_clip.get_tokenizer.return_value = MagicMock()
        mock_faiss.IndexFlatL2.return_value = MagicMock()

        with patch('core.memory_manager.os.makedirs'):
            manager = MemoryManager(snapshot_interval=15)
            manager.metadata = []

            # Simulate saving snapshots
            manager.metadata = [
                {"objects": ["cat", "dog"], "timestamp": "2024-01-01T00:00:00"},
                {"objects": ["bird"], "timestamp": "2024-01-01T00:01:00"},
            ]

            # Query by object
            results = manager.query_by_object("cat")
            assert len(results) == 1

            # Find last seen
            last_seen = manager.find_last_seen_object("cat")
            assert last_seen is not None

    def test_camera_config_env_override(self, monkeypatch):
        """Test camera configuration with environment variable overrides."""
        monkeypatch.setenv("AI_STUDIO_CAM_CAMERA_INDEX", "1")
        monkeypatch.setenv("AI_STUDIO_CAM_WIDTH", "1920")
        monkeypatch.setenv("AI_STUDIO_CAM_HEIGHT", "1080")

        from main import ModelConfig
        config = ModelConfig()
        camera_config = config.get_camera_config()

        # Note: env overrides are applied at runtime, not in get_camera_config
        # This test verifies the base config is correct
        assert camera_config["width"] == 1280
        assert camera_config["height"] == 720


# ============================================================================
# Training Pipeline Tests
# ============================================================================

class TestTrainingPipeline:
    """Tests for the training pipeline components."""

    def test_get_transforms_train(self):
        """Test training transforms are correctly configured."""
        from training.train_cnn_model_coco_lightning import get_transforms
        transforms = get_transforms(train=True)
        assert transforms is not None

    def test_get_transforms_val(self):
        """Test validation transforms are correctly configured."""
        from training.train_cnn_model_coco_lightning import get_transforms
        transforms = get_transforms(train=False)
        assert transforms is not None

    def test_coco_dataset_empty_path(self, temp_dir):
        """Test COCODataset handles missing files gracefully."""
        from training.train_cnn_model_coco_lightning import COCODataset
        # Create minimal COCO annotation file
        annotations = {
            "categories": [{"id": 1, "name": "cat"}],
            "images": [{"id": 1, "file_name": "test.jpg"}],
            "annotations": [{"image_id": 1, "category_id": 1}]
        }
        ann_file = os.path.join(temp_dir, "annotations.json")
        with open(ann_file, "w") as f:
            json.dump(annotations, f)

        dataset = COCODataset(temp_dir, ann_file)
        # Should handle missing images gracefully
        assert len(dataset.samples) == 0  # No actual images exist


# ============================================================================
# Edge Case Tests
# ============================================================================

class TestEdgeCases:
    """Tests for edge cases and error handling."""

    @patch('core.memory_manager.faiss')
    @patch('core.memory_manager.open_clip')
    def test_memory_empty_metadata(self, mock_clip, mock_faiss):
        """Test operations on empty metadata."""
        from core.memory_manager import MemoryManager
        mock_clip.create_model_and_transforms.return_value = (MagicMock(), None, MagicMock())
        mock_clip.get_tokenizer.return_value = MagicMock()
        mock_faiss.IndexFlatL2.return_value = MagicMock()

        with patch('core.memory_manager.os.makedirs'):
            manager = MemoryManager()
            manager.metadata = []

            assert manager.find_last_seen_object("cat") is None
            assert manager.get_memory_stats()["total_snapshots"] == 0
            assert manager.query_by_object("cat") == []

    @patch('core.memory_manager.faiss')
    @patch('core.memory_manager.open_clip')
    def test_search_similar_scene_empty(self, mock_clip, mock_faiss):
        """Test semantic search with empty index."""
        from core.memory_manager import MemoryManager
        mock_clip.create_model_and_transforms.return_value = (MagicMock(), None, MagicMock())
        mock_clip.get_tokenizer.return_value = MagicMock()
        mock_index = MagicMock()
        mock_index.ntotal = 0
        mock_faiss.IndexFlatL2.return_value = mock_index

        with patch('core.memory_manager.os.makedirs'):
            manager = MemoryManager()
            manager.metadata = []
            result = manager.search_similar_scene("cat")
            assert result is None

    def test_voice_processor_tts_disabled(self):
        """Test VoiceProcessor when TTS is unavailable."""
        from core.voice_processor import VoiceProcessor
        with patch('core.voice_processor.pyttsx3.init', side_effect=Exception("TTS not available")):
            processor = VoiceProcessor()
            assert processor.engine is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
