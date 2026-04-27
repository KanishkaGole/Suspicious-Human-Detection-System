import argparse
import yaml
import torch
import cv2
from pathlib import Path
import os
from models.detection import HumanDetector
from models.recognition import FaceRecognizer
from models.tracking import ObjectTracker
from models.behavior import BehaviorAnalyzer
from utils.visualization import Visualizer
from utils.alerts import AlertSystem
import logging

def setup_logging(config):
    """Setup logging with directory creation."""
    # Create logs directory if it doesn't exist
    log_dir = Path(config['logging']['output_dir'])
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, config['logging']['level']),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'app.log'),
            logging.StreamHandler()
        ]
    )

def parse_args():
    parser = argparse.ArgumentParser(description='Suspicious Human Detection System')
    parser.add_argument('--video', required=True, help='Path to video file or RTSP stream')
    parser.add_argument('--config', default='config/settings.yaml', help='Path to config file')
    parser.add_argument('--mode', choices=['live', 'file'], default='live', help='Processing mode')
    parser.add_argument('--output', default='results', help='Output directory')
    parser.add_argument('--anonymize', action='store_true', help='Anonymize non-suspicious detections')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup logging
    setup_logging(config)
    logger = logging.getLogger(__name__)
    
    # Initialize components
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    detector = HumanDetector(config['detection'], device)
    face_recognizer = FaceRecognizer(config['face'], device)
    tracker = ObjectTracker(config['tracking'])
    behavior_analyzer = BehaviorAnalyzer(config['behavior'])
    visualizer = Visualizer()
    alert_system = AlertSystem(config['alerts'])
    
    # Open video source
    try:
        if args.video.isdigit():
            # If input is a number, convert to int for webcam
            cap = cv2.VideoCapture(int(args.video))
        else:
            # Otherwise treat as file path
            cap = cv2.VideoCapture(args.video)
            
        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {args.video}")
            
        logger.info(f"Successfully opened video source: {args.video}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Human detection
            human_detections = detector.detect(frame)
            
            # Face detection and recognition
            face_results = face_recognizer.process(frame, human_detections)
            
            # Tracking
            tracking_results = tracker.update(human_detections, face_results)
            
            # Behavior analysis
            alerts = behavior_analyzer.analyze(tracking_results)
            
            # Handle alerts
            if alerts:
                alert_system.trigger(alerts)
            
            # Visualize results
            output_frame = visualizer.draw(
                frame, 
                tracking_results, 
                alerts,
                anonymize=args.anonymize
            )
            
            # Display output
            cv2.imshow('Suspicious Human Detection', output_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        logger.error(f"Error during processing: {str(e)}")
    finally:
        if 'cap' in locals():
            cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main() 