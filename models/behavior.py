from typing import List, Dict, Tuple, Optional
import numpy as np
from dataclasses import dataclass
import logging
from shapely.geometry import Polygon, Point
import math
from datetime import datetime

@dataclass
class Alert:
    track_id: int
    reason: str
    severity: float  # 0-100
    location: Tuple[float, float]

class BehaviorAnalyzer:
    def __init__(self, config: Dict):
        """Initialize behavior analysis with configuration parameters.
        
        Args:
            config: Behavior analysis configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        
        # Load configuration parameters
        self.min_speed = config.get('min_speed', 2.0)
        self.max_speed = config.get('max_speed', 50.0)
        self.loitering_frames = config.get('loitering_frames', 50)
        self.loitering_threshold = config.get('loitering_threshold', 100)
        self.direction_threshold = config['direction_threshold']
        
        # Initialize restricted zones if provided
        self.restricted_zones = []
        if 'restricted_zones' in config:
            for zone in config['restricted_zones']:
                self.restricted_zones.append(Polygon(zone))
                
        # Track suspicious behavior history
        self.suspicious_tracks = {}
        
    def analyze(self, tracking_results: List) -> List[Alert]:
        """Analyze tracked objects for suspicious behavior."""
        alerts = []
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        for track in tracking_results:
            # Only analyze unknown persons
            if not track.identity:
                track_id = track.track_id
                current_position = self._get_current_position(track.bbox)
                
                # Initialize track history if new
                if track_id not in self.suspicious_tracks:
                    self.suspicious_tracks[track_id] = {
                        'positions': [current_position],
                        'loitering_start': None
                    }
                else:
                    self.suspicious_tracks[track_id]['positions'].append(current_position)
                
                # Check for suspicious behaviors
                if self._check_loitering(track_id):
                    print(f"[{timestamp}] Unknown Person {track_id}: Suspicious - Loitering")
                    alerts.append(Alert(track_id, "Loitering", 70.0, current_position))
                    
                if self._check_restricted_zone(current_position):
                    print(f"[{timestamp}] Unknown Person {track_id}: Suspicious - Restricted Zone Violation")
                    alerts.append(Alert(track_id, "Restricted Zone", 90.0, current_position))
        
        return alerts
    
    def _check_unknown_identity(self, track, alerts):
        """Check for unknown individuals."""
        if track.identity is None:
            alerts.append(Alert(
                track_id=track.track_id,
                reason="Unknown Person",
                severity=70.0,
                location=self._get_current_position(track.bbox)
            ))
    
    def _check_speed(self, track, track_history, alerts):
        """Analyze movement speed."""
        if len(track_history['positions']) < 2:
            return
            
        speed = self._calculate_speed(track_history['positions'][-2:])
        
        if speed < self.min_speed:
            alerts.append(Alert(
                track_id=track.track_id,
                reason="Suspiciously Slow Movement",
                severity=50.0,
                location=track_history['positions'][-1]
            ))
        elif speed > self.max_speed:
            alerts.append(Alert(
                track_id=track.track_id,
                reason="Suspiciously Fast Movement",
                severity=80.0,
                location=track_history['positions'][-1]
            ))
    
    def _check_restricted_zones(self, track, current_position, alerts):
        """Check for restricted zone violations."""
        point = Point(current_position)
        
        for zone in self.restricted_zones:
            if zone.contains(point):
                alerts.append(Alert(
                    track_id=track.track_id,
                    reason="Restricted Zone Violation",
                    severity=90.0,
                    location=current_position
                ))
                break
    
    def _check_loitering(self, track_id: int) -> bool:
        """Check if a track shows loitering behavior."""
        track_history = self.suspicious_tracks[track_id]
        positions = track_history['positions']
        
        if len(positions) < self.loitering_frames:
            return False
        
        # Calculate variance of recent positions
        recent_positions = positions[-self.loitering_frames:]
        position_array = np.array(recent_positions)
        variance = np.var(position_array[:, 0]) + np.var(position_array[:, 1])
        
        return variance < self.loitering_threshold
    
    def _check_direction(self, track, track_history, alerts):
        """Analyze movement direction."""
        if len(track_history['positions']) < 3:
            return
            
        direction = self._calculate_direction(track_history['positions'][-3:])
        if abs(direction) > self.direction_threshold:
            alerts.append(Alert(
                track_id=track.track_id,
                reason="Suspicious Direction Change",
                severity=40.0,
                location=track_history['positions'][-1]
            ))
    
    def _get_current_position(self, bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
        """Calculate center point of bounding box."""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def _check_restricted_zone(self, position: Tuple[float, float]) -> bool:
        """Check if a position is within any restricted zone."""
        if not self.restricted_zones:
            return False
            
        point = Point(position)
        return any(zone.contains(point) for zone in self.restricted_zones)
    
    @staticmethod
    def _calculate_speed(positions: List[Tuple[float, float]]) -> float:
        """Calculate speed between two positions."""
        p1, p2 = positions
        return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
    
    @staticmethod
    def _calculate_position_variance(positions: List[Tuple[float, float]]) -> float:
        """Calculate variance of positions to detect loitering."""
        if not positions:
            return 0.0
            
        positions = np.array(positions)
        return np.var(positions[:, 0]) + np.var(positions[:, 1])
    
    @staticmethod
    def _calculate_direction(positions: List[Tuple[float, float]]) -> float:
        """Calculate direction change in degrees."""
        p1, p2, p3 = positions
        
        # Calculate vectors
        v1 = (p2[0] - p1[0], p2[1] - p1[1])
        v2 = (p3[0] - p2[0], p3[1] - p2[1])
        
        # Calculate angle between vectors
        dot_product = v1[0]*v2[0] + v1[1]*v2[1]
        v1_norm = math.sqrt(v1[0]**2 + v1[1]**2)
        v2_norm = math.sqrt(v2[0]**2 + v2[1]**2)
        
        if v1_norm == 0 or v2_norm == 0:
            return 0.0
            
        cos_angle = dot_product / (v1_norm * v2_norm)
        cos_angle = max(min(cos_angle, 1), -1)  # Ensure value is in [-1, 1]
        
        return math.degrees(math.acos(cos_angle)) 