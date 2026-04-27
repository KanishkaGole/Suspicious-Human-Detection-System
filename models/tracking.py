from typing import List, Dict, Tuple, Optional
import numpy as np
from collections import deque
import logging
from dataclasses import dataclass
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

@dataclass
class TrackingResult:
    track_id: int
    bbox: Tuple[float, float, float, float]
    identity: Optional[str]
    confidence: float
    trajectory: deque  # Store recent positions for trajectory analysis
    is_suspicious: bool = False
    suspicious_reason: Optional[str] = None

class Track:
    def __init__(self, track_id: int, bbox: Tuple[float, float, float, float]):
        self.id = track_id
        self.bbox = bbox
        self.time_since_update = 0
        self.hits = 1
        self.trajectory = deque(maxlen=30)
        self.trajectory.append(self._get_center(bbox))
        
        # Initialize Kalman filter
        self.kf = KalmanFilter(dim_x=7, dim_z=4)  # State: [x, y, w, h, vx, vy, s]
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],  # x
            [0, 1, 0, 0, 0, 1, 0],  # y
            [0, 0, 1, 0, 0, 0, 0],  # w
            [0, 0, 0, 1, 0, 0, 0],  # h
            [0, 0, 0, 0, 1, 0, 0],  # vx
            [0, 0, 0, 0, 0, 1, 0],  # vy
            [0, 0, 0, 0, 0, 0, 1],  # s (scale)
        ])
        
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ])
        
        self.kf.R *= 10.0  # Measurement noise
        self.kf.P *= 10.0  # Covariance matrix
        self.kf.Q[4:, 4:] *= 0.01  # Process noise for velocity components
        
        # Initialize state
        self.kf.x[:4] = self._bbox_to_z(bbox)
    
    @staticmethod
    def _get_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
        """Calculate center point of bounding box."""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    @staticmethod
    def _bbox_to_z(bbox):
        """Convert bounding box to measurement vector."""
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        x = x1 + w/2
        y = y1 + h/2
        return np.array([x, y, w, h]).reshape((4, 1))
    
    @staticmethod
    def _z_to_bbox(z):
        """Convert measurement vector to bounding box."""
        x, y, w, h = z
        x1 = x - w/2
        x2 = x + w/2
        y1 = y - h/2
        y2 = y + h/2
        return (float(x1), float(y1), float(x2), float(y2))
    
    def predict(self):
        """Predict next state using Kalman filter."""
        self.kf.predict()
        self.time_since_update += 1
        return self._z_to_bbox(self.kf.x[:4].flatten())
    
    def update(self, bbox: Tuple[float, float, float, float]):
        """Update track with new detection."""
        self.time_since_update = 0
        self.hits += 1
        self.kf.update(self._bbox_to_z(bbox))
        self.bbox = bbox
        self.trajectory.append(self._get_center(bbox))

class ObjectTracker:
    def __init__(self, config: Dict):
        """Initialize multi-object tracker.
        
        Args:
            config: Tracking configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.max_age = config.get('max_age', 30)
        self.min_hits = config.get('min_hits', 3)
        self.iou_threshold = config.get('iou_threshold', 0.3)
        
        self.tracks = []
        self.frame_count = 0
        self.track_id_count = 0
    
    @staticmethod
    def _iou(bbox1: Tuple[float, float, float, float], 
             bbox2: Tuple[float, float, float, float]) -> float:
        """Calculate Intersection over Union between two boxes."""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def _match_detections_to_tracks(self, detections: List[Tuple]):
        """Match detections to existing tracks using IoU."""
        if not self.tracks:
            return [], [], detections
            
        # Calculate IoU matrix
        iou_matrix = np.zeros((len(self.tracks), len(detections)))
        for t, track in enumerate(self.tracks):
            for d, detection in enumerate(detections):
                iou_matrix[t, d] = self._iou(track.predict(), detection)
        
        # Use Hungarian algorithm to find optimal matching
        track_indices, detection_indices = linear_sum_assignment(-iou_matrix)
        
        matches = []
        unmatched_tracks = []
        unmatched_detections = list(range(len(detections)))
        
        for t, d in zip(track_indices, detection_indices):
            if iou_matrix[t, d] >= self.iou_threshold:
                matches.append((t, d))
                unmatched_detections.remove(d)
            else:
                unmatched_tracks.append(t)
        
        for t in range(len(self.tracks)):
            if t not in track_indices:
                unmatched_tracks.append(t)
        
        return matches, unmatched_tracks, [detections[i] for i in unmatched_detections]
    
    def update(self, detections: List, face_results: List) -> List[TrackingResult]:
        """Update tracks with new detections.
        
        Args:
            detections: List of Detection objects
            face_results: List of FaceResult objects
            
        Returns:
            List of TrackingResult objects
        """
        self.frame_count += 1
        
        # Extract bounding boxes from detections
        detection_bboxes = [det.bbox for det in detections]
        
        # Match detections to tracks
        matches, unmatched_tracks, unmatched_detections = \
            self._match_detections_to_tracks(detection_bboxes)
        
        # Update matched tracks
        for track_idx, detection_idx in matches:
            self.tracks[track_idx].update(detection_bboxes[detection_idx])
        
        # Delete old tracks
        self.tracks = [track for t, track in enumerate(self.tracks)
                      if track.time_since_update <= self.max_age and
                      t not in unmatched_tracks]
        
        # Create new tracks
        for bbox in unmatched_detections:
            self.tracks.append(Track(self.track_id_count, bbox))
            self.track_id_count += 1
        
        # Prepare results
        results = []
        for track in self.tracks:
            if track.hits >= self.min_hits:
                # Match with face results
                identity = None
                confidence = 0.0
                for face in face_results:
                    if self._iou(track.bbox, face.bbox) > 0.5:
                        identity = face.identity
                        confidence = face.confidence
                        break
                
                results.append(TrackingResult(
                    track_id=track.id,
                    bbox=track.bbox,
                    identity=identity,
                    confidence=confidence,
                    trajectory=track.trajectory.copy()
                ))
        
        return results 