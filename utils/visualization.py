from typing import List, Dict, Tuple
import cv2
import numpy as np
import logging
from datetime import datetime

class Visualizer:
    def __init__(self):
        """Initialize visualizer with colors and fonts."""
        self.logger = logging.getLogger(__name__)
        
        # Color schemes (BGR format)
        self.colors = {
            'known': (0, 255, 0),      # Green
            'unknown': (0, 0, 255),     # Red
        }
        
        # Font settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.5
        self.thickness = 2
        
    def draw(self, frame: np.ndarray, tracking_results: List, alerts: List, 
            anonymize: bool = False) -> np.ndarray:
        """Draw tracking results and alerts on the frame."""
        try:
            output_frame = frame.copy()
            
            # Draw tracking results
            for idx, track in enumerate(tracking_results, 1):
                # Determine color based on identity (explicitly check if identity is not None)
                color = self.colors['known'] if track.identity is not None else self.colors['unknown']
                
                # Draw bounding box
                x1, y1, x2, y2 = map(int, track.bbox)
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw person number (small, in top-left corner of box)
                cv2.putText(output_frame, f"#{idx}", (x1, y1-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            return output_frame
            
        except Exception as e:
            self.logger.error(f"Error during visualization: {str(e)}")
            return frame
    
    def _draw_bbox(self, frame: np.ndarray, bbox: Tuple[float, float, float, float], 
                   color: Tuple[int, int, int]) -> None:
        """Draw bounding box on frame."""
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.thickness)
    
    def _draw_label(self, frame: np.ndarray, track, color: Tuple[int, int, int]) -> None:
        """Draw ID and identity label."""
        x1, y1, _, _ = map(int, track.bbox)
        
        # Prepare label text
        label = f"ID: {track.track_id}"
        if track.identity:
            label += f" ({track.identity})"
        if track.suspicious_reason:
            label += f" - {track.suspicious_reason}"
            
        # Draw label background
        (label_w, label_h), _ = cv2.getTextSize(label, self.font, self.font_scale, self.thickness)
        cv2.rectangle(frame, (x1, y1-label_h-10), (x1+label_w, y1), color, -1)
        
        # Draw label text
        cv2.putText(frame, label, (x1, y1-5), self.font, self.font_scale, 
                    (255, 255, 255), self.thickness)
    
    def _draw_trajectory(self, frame: np.ndarray, trajectory: List[Tuple[float, float]]) -> None:
        """Draw movement trajectory."""
        points = np.array(trajectory, dtype=np.int32)
        cv2.polylines(frame, [points], False, self.colors['trajectory'], 2)
    
    def _draw_alerts(self, frame: np.ndarray, alerts: List) -> None:
        """Draw alert messages in top-left corner."""
        y_offset = 30
        for alert in alerts:
            msg = f"ALERT: {alert.reason} (ID: {alert.track_id}) - Severity: {alert.severity:.0f}"
            cv2.putText(frame, msg, (10, y_offset), self.font, self.font_scale, 
                       self.colors['suspicious'], self.thickness)
            y_offset += 25
    
    def _draw_timestamp(self, frame: np.ndarray) -> None:
        """Draw current timestamp."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (10, frame.shape[0]-10), self.font, 
                    self.font_scale, (255, 255, 255), self.thickness) 