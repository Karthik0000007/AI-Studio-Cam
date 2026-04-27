"""
Camera Handler Module
Manages camera operations, object detection, and frame processing.
Supports both YOLO and custom CNN models with unified interface.
"""

import cv2
import torch
import os
import glob
import time
import sys
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from typing import List, Dict, Optional, Tuple
import numpy as np
import logging
# Set environment variable to allow unsafe loading for ultralytics models
os.environ['TORCH_SERIALIZATION_SAFE_GLOBALS'] = 'False'

logger = logging.getLogger(__name__)

# Import CustomCNN Lightning module from the COCO training pipeline
try:
    from training.train_cnn_model_coco_lightning import CustomCNN
except Exception as e:
    logger.error(f"CNN model import error: {e}")
    raise

class CNNObjectDetector:
    """CNN-based object detector for custom classification"""
    def __init__(self, confidence_threshold=0.5):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.class_names = []
        self.transform = None
        self._load_model()
    
    def _find_latest_model(self):
        core_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(core_dir)
        checkpoints_dir = os.path.join(project_root, 'checkpoints')

        candidates = []
        candidates.extend(glob.glob(os.path.join(checkpoints_dir, 'best-*.ckpt')))
        last_ckpt = os.path.join(checkpoints_dir, 'last.ckpt')
        if os.path.exists(last_ckpt):
            candidates.append(last_ckpt)
        candidates.extend(glob.glob(os.path.join(checkpoints_dir, 'epoch=*.ckpt')))
        candidates.extend(glob.glob(os.path.join(checkpoints_dir, 'interrupt-*.ckpt')))

        if not candidates:
            raise FileNotFoundError("No Lightning CNN checkpoints found in 'checkpoints/'. Please train a model first.")
        return max(candidates, key=os.path.getctime)
    
    def _load_model(self):
        if CustomCNN is None:
            raise RuntimeError("CustomCNN class could not be imported.")

        model_path = self._find_latest_model()

        model = CustomCNN.load_from_checkpoint(model_path, map_location=self.device)
        self.model = model.to(self.device)
        self.model.eval()
        # Expect class names saved in the Lightning module
        self.class_names = getattr(self.model, 'class_names', None)
        if not self.class_names:
            num_classes = getattr(self.model.hparams, 'num_classes', None) or getattr(self.model, 'fc').out_features
            self.class_names = [str(i) for i in range(num_classes)]

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        logger.info(f"CNN Model loaded: {model_path}")
        logger.info(f"Classes: {self.class_names}")
    
    def predict(self, image):
        if image is None or image.size == 0:
            return [], []

        try:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                logits = self.model(input_tensor)
                probs = torch.sigmoid(logits).squeeze(0)
                probs_cpu = probs.detach().cpu()
                indices = (probs_cpu >= self.confidence_threshold).nonzero(as_tuple=False).flatten().tolist()

                labels = [self.class_names[i] for i in indices]
                confidences = [float(probs_cpu[i].item()) for i in indices]

                # If none exceed threshold, still return the top-1 for transparency
                if not labels and self.class_names:
                    top_idx = int(torch.argmax(probs).item())
                    return [self.class_names[top_idx]], [float(probs_cpu[top_idx].item())]

                return labels, confidences

        except Exception as e:
            logger.error(f"CNN prediction error: {e}")
            return [], []

class CameraHandler:
    """Unified camera handler supporting both YOLO and CNN models"""

    def __init__(self, camera_index=0, width=1280, height=720, model_type="yolo", model_path="models/yolov8n.pt", confidence_threshold=0.5):
        self.camera_index = self._normalize_camera_source(camera_index)
        self.width = width
        self.height = height
        self.model_type = model_type
        self.cap = None
        self.yolo_model = None
        self.cnn_model = None
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold

    def _camera_readable(self, cap, warmup_reads=10):
        """Return True if the capture object can provide at least one frame."""
        if not cap or not cap.isOpened():
            return False

        for _ in range(warmup_reads):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return True
            time.sleep(0.03)
        return False

    def _normalize_camera_source(self, source):
        """Normalize source values from CLI/env/config into int index or string path."""
        if isinstance(source, int):
            return source

        if isinstance(source, str):
            value = source.strip()
            if value.isdigit():
                return int(value)
            return value

        try:
            return int(source)
        except (TypeError, ValueError):
            return str(source)

    def _candidate_camera_sources(self):
        """Build ordered camera source candidates (device path first on Linux)."""
        candidates = []
        source = self._normalize_camera_source(self.camera_index)

        if isinstance(source, int):
            if sys.platform.startswith("linux"):
                dev_path = f"/dev/video{source}"
                if os.path.exists(dev_path):
                    candidates.append(dev_path)
            candidates.append(source)
        elif isinstance(source, str):
            candidates.append(source)

        scan_all = os.getenv("AI_STUDIO_CAM_SCAN_ALL_DEVICES", "0") == "1"
        if scan_all and sys.platform.startswith("linux"):
            for path in sorted(glob.glob("/dev/video*")):
                suffix = path.replace("/dev/video", "", 1)
                if suffix.isdigit():
                    candidates.append(path)
                    candidates.append(int(suffix))

        # De-duplicate while preserving order
        return list(dict.fromkeys(candidates))

    def _source_backends(self, source):
        """Preferred OpenCV backends for a given source."""
        if not sys.platform.startswith("linux"):
            return [cv2.CAP_ANY]

        if isinstance(source, str) and source.startswith("/dev/video"):
            return [cv2.CAP_V4L2]

        return [cv2.CAP_V4L2, cv2.CAP_ANY]

    def _open_capture(self, source, backend):
        """Open a capture source with backend, handling OpenCV API variants."""
        try:
            return cv2.VideoCapture(source, backend)
        except TypeError:
            return cv2.VideoCapture(source)

    def _open_camera_with_fallback(self):
        """Try camera sources/backends and keep the first that can produce frames."""
        candidates = self._candidate_camera_sources()
        if not candidates:
            raise RuntimeError("No camera devices found to probe")

        tried = []
        for source in candidates:
            for backend in self._source_backends(source):
                cap = self._open_capture(source, backend)
                if not cap.isOpened():
                    cap.release()
                    tried.append(f"{source!r}@{backend}:open_failed")
                    continue

                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                if self._camera_readable(cap):
                    self.camera_index = source
                    return cap

                cap.release()
                tried.append(f"{source!r}@{backend}:no_frames")

        tried_msg = ", ".join(tried[:16])
        if len(tried) > 16:
            tried_msg += ", ..."
        raise RuntimeError(
            f"Failed to open a readable camera stream. Tried: {tried_msg}"
        )

    def _suppress_opencv_logs(self):
        """Best-effort OpenCV log suppression across OpenCV API variants."""
        try:
            if hasattr(cv2, "setLogLevel"):
                cv2.setLogLevel(0)
                return

            # Fallback for OpenCV builds exposing logging via cv2.utils.logging
            if hasattr(cv2, "utils") and hasattr(cv2.utils, "logging"):
                cv2_log = cv2.utils.logging
                if hasattr(cv2_log, "setLogLevel"):
                    log_level = getattr(cv2_log, "LOG_LEVEL_ERROR", 0)
                    cv2_log.setLogLevel(log_level)
        except Exception as e:
            logger.debug(f"Could not set OpenCV log level: {e}")
        
    def initialize(self):
        """Initialize camera and selected model"""
        self._suppress_opencv_logs()
        
        # Initialize camera
        self.cap = self._open_camera_with_fallback()
        
        # Initialize selected model
        if self.model_type == "yolo":
            self._init_yolo()
        elif self.model_type == "cnn":
            self._init_cnn()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        logger.info(
            f"Camera {self.camera_index} and {self.model_type.upper()} model initialized successfully"
        )
    
    def _init_yolo(self):
        """Initialize YOLO model"""
        try:
            from ultralytics import YOLO
            original_load = torch.load
            torch.load = lambda *args, **kwargs: original_load(*args, **kwargs, weights_only=False) if 'weights_only' not in kwargs else original_load(*args, **kwargs)
            
            self.yolo_model = YOLO(self.model_path)
            torch.load = original_load
        except Exception as e:
            logger.error(f"Failed to initialize YOLO model: {e}")
            raise
    
    def _init_cnn(self):
        """Initialize CNN model"""
        try:
            self.cnn_model = CNNObjectDetector(confidence_threshold=self.confidence_threshold)
        except Exception as e:
            logger.error(f"Failed to initialize CNN model: {e}")
            raise
    
    def capture_frame(self):
        """Capture a single frame from camera"""
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError("Camera not initialized or not opened")
            
        success, frame = self.cap.read()
        if not success:
            raise RuntimeError("Failed to capture frame")
            
        return frame
    
    def detect_objects(self, frame):
        """Detect objects in frame and return results"""
        if self.model_type == "yolo":
            return self._detect_yolo(frame)
        elif self.model_type == "cnn":
            return self._detect_cnn(frame)
        else:
            raise RuntimeError(f"Unknown model type: {self.model_type}")
    
    def _detect_yolo(self, frame):
        """Detect objects using YOLO model"""
        if not self.yolo_model:
            raise RuntimeError("YOLO model not initialized")
            
        try:
            results = self.yolo_model(frame, verbose=False)
            annotated_frame = results[0].plot()
            
            detected_classes = [
                self.yolo_model.model.names[int(cls)] 
                for cls in results[0].boxes.cls
            ]
            unique_objects = list(set(detected_classes))
            
            return annotated_frame, unique_objects
        except Exception as e:
            logger.error(f"YOLO detection failed: {e}")
            return frame, []
    
    def _detect_cnn(self, frame):
        """Detect objects using CNN model"""
        if not self.cnn_model:
            raise RuntimeError("CNN model not initialized")
            
        try:
            labels, confidences = self.cnn_model.predict(frame)

            annotated_frame = frame.copy()
            if labels:
                for idx, (label, conf) in enumerate(zip(labels, confidences)):
                    text = f"{label}: {conf:.2f}"
                    y = 30 + idx * 28
                    cv2.putText(annotated_frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                return annotated_frame, labels
            else:
                cv2.putText(annotated_frame, "No confident detection", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                return annotated_frame, []

        except Exception as e:
            logger.error(f"CNN detection failed: {e}")
            return frame, []
    
    def is_opened(self):
        """Check if camera is opened"""
        return self.cap is not None and self.cap.isOpened()
    
    def release(self):
        """Release camera resources"""
        if self.cap:
            self.cap.release()
            logger.info("Camera released")
    
    def set_confidence_threshold(self, threshold):
        """Set confidence threshold (CNN mode only)"""
        if self.model_type == "cnn" and self.cnn_model:
            self.cnn_model.confidence_threshold = threshold
            logger.info(f"CNN confidence threshold set to {threshold}")
        else:
            logger.warning("Confidence threshold can only be set in CNN mode")
    
    def get_model_info(self):
        """Get information about the current model"""
        if self.model_type == "yolo":
            return {
                "type": "YOLO",
                "model_path": self.model_path,
                "classes": "80+ COCO classes" if self.yolo_model else "Not loaded"
            }
        elif self.model_type == "cnn":
            return {
                "type": "CNN",
                "classes": self.cnn_model.class_names if self.cnn_model else "Not loaded",
                "confidence_threshold": self.confidence_threshold
            }
        else:
            return {"type": "Unknown", "status": "Not initialized"}
