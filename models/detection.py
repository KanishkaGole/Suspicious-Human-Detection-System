from typing import List, Dict, Tuple
import torch
import numpy as np
from ultralytics import YOLO
import logging
from dataclasses import dataclass

@dataclass
class Detection:
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int

class HumanDetector:
    def __init__(self, config: Dict, device: torch.device):
        """Initialize the human detector with YOLOv8.
        
        Args:
            config: Detection configuration dictionary
            device: torch.device for model inference
        """
        self.logger = logging.getLogger(__name__)
        self.device = device
        self.conf_threshold = config['confidence_threshold']
        
        try:
            self.model = YOLO(config['model'])
            self.model.to(device)
            self.logger.info(f"Loaded YOLOv8 model on {device}")
        except Exception as e:
            self.logger.error(f"Failed to load YOLOv8 model: {str(e)}")
            raise
        
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detect humans in the input frame.
        
        Args:
            frame: Input image as numpy array (BGR)
            
        Returns:
            List of Detection objects containing bounding boxes and confidences
        """
        try:
            # Run inference
            results = self.model(frame, verbose=False)[0]
            detections = []
            
            # Process results (only person class - typically class 0 in COCO)
            for det in results.boxes.data.cpu().numpy():
                x1, y1, x2, y2, conf, cls = det
                
                if cls == 0 and conf >= self.conf_threshold:  # Person class
                    detections.append(Detection(
                        bbox=(float(x1), float(y1), float(x2), float(y2)),
                        confidence=float(conf),
                        class_id=int(cls)
                    ))
            
            return detections
            
        except Exception as e:
            self.logger.error(f"Error during detection: {str(e)}")
            return [] 