from typing import List, Optional
import pygame
import logging
from pathlib import Path
import threading
import queue
from datetime import datetime
import json

class AlertSystem:
    def __init__(self, config: dict):
        """Initialize alert system with sound and logging capabilities.
        
        Args:
            config: Alert configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.enable_sound = False  # Changed to False by default
        self.sound_queue = queue.Queue()
        
        # Initialize sound system only if needed
        if config.get('enable_sound', False):
            try:
                pygame.mixer.init()
                self.enable_sound = True
                self.logger.info("Sound system initialized successfully")
            except Exception as e:
                self.logger.warning(f"Sound system disabled: {str(e)}")
        
        # Setup alert logging
        self.log_file = Path("logs/alerts.json")
        self.log_file.parent.mkdir(exist_ok=True)
        
    def trigger(self, alerts: List) -> None:
        """Process and trigger alerts.
        
        Args:
            alerts: List of Alert objects to process
        """
        try:
            for alert in alerts:
                # Log alert
                self._log_alert(alert)
                
                # Queue sound alert based on reason
                if self.enable_sound:
                    if "Unknown Person" in alert.reason:
                        self.sound_queue.put('unknown_face')
                    elif "Restricted Zone" in alert.reason:
                        self.sound_queue.put('zone_breach')
                        
        except Exception as e:
            self.logger.error(f"Error triggering alerts: {str(e)}")
    
    def _sound_player(self) -> None:
        """Background thread for playing sound alerts."""
        while True:
            try:
                sound_key = self.sound_queue.get()
                if sound_key in self.sounds:
                    self.sounds[sound_key].play()
                self.sound_queue.task_done()
            except Exception as e:
                self.logger.error(f"Error playing sound alert: {str(e)}")
    
    def _log_alert(self, alert) -> None:
        """Log alert to JSON file."""
        try:
            alert_data = {
                'timestamp': datetime.now().isoformat(),
                'track_id': alert.track_id,
                'reason': alert.reason,
                'severity': alert.severity,
                'location': alert.location
            }
            
            # Append to log file
            with self.log_file.open('a') as f:
                json.dump(alert_data, f)
                f.write('\n')
                
        except Exception as e:
            self.logger.error(f"Error logging alert: {str(e)}")
    
    def cleanup(self) -> None:
        """Cleanup resources on shutdown."""
        if self.enable_sound:
            pygame.mixer.quit() 