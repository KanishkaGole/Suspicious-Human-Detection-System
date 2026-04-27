from typing import List, Dict, Tuple, Optional
import torch
import numpy as np
import cv2
import logging
from dataclasses import dataclass
from pathlib import Path
import os
from datetime import datetime

@dataclass
class FaceResult:
    bbox: Tuple[float, float, float, float]
    embedding: np.ndarray
    identity: Optional[str]
    confidence: float

class FaceRecognizer:
    def __init__(self, config: Dict, device: torch.device):
        """Initialize face detection and recognition components."""
        self.logger = logging.getLogger(__name__)
        self.device = device
        self.similarity_threshold = config.get('similarity_threshold', 0.95)
        
        # Add minimum face size requirements
        self.min_face_size = config.get('min_face_size', (30, 30))
        self.min_neighbors = config.get('min_neighbors', 5)
        
        # Load OpenCV's face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        if self.face_cascade.empty():
            self.logger.error("Error loading face cascade classifier")
            raise RuntimeError("Could not load face cascade classifier")
        
        # Load known faces
        self.known_faces = {}
        self.load_known_faces()
        self.logger.info(f"Loaded {len(self.known_faces)} known faces")
        
        # Add tracking for last printed names
        self.last_printed = {}
        self.print_cooldown = 3.0  # seconds between prints for same person

    def load_known_faces(self):
        """Load known faces from the database."""
        database_path = Path("data/face_database/known_faces")
        if not database_path.exists():
            self.logger.warning("No face database found")
            return

        # Debug: Print all directories found
        print("Scanning directories:", list(database_path.iterdir()))

        for person_dir in database_path.iterdir():
            if person_dir.is_dir():
                person_name = person_dir.name
                face_embeddings = []
                
                # Debug: Print person name and image count
                print(f"Loading faces for: {person_name}")
                
                # Load all face images for this person
                image_files = list(person_dir.glob("*.jpg"))
                print(f"Found {len(image_files)} images for {person_name}")

                for img_path in image_files:
                    print(f"Processing image: {img_path}")
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        # Convert to grayscale for face detection
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5)
                        
                        if len(faces) > 0:
                            # Get the largest face
                            x, y, w, h = max(faces, key=lambda x: x[2] * x[3])
                            face = img[y:y+h, x:x+w]
                            
                            # Create a simple embedding (using normalized pixels)
                            face_resized = cv2.resize(face, (64, 64))
                            embedding = face_resized.flatten() / 255.0
                            face_embeddings.append(embedding)
                            print(f"Successfully processed {img_path}")
                        else:
                            print(f"No face detected in {img_path}")
                    else:
                        print(f"Failed to load image: {img_path}")
                
                if face_embeddings:
                    # Store average embedding for this person
                    self.known_faces[person_name] = np.mean(face_embeddings, axis=0)
                    print(f"Added {person_name} to known faces database")
                else:
                    print(f"Warning: No valid face embeddings for {person_name}")

        print(f"Total known faces loaded: {len(self.known_faces)}")

    def compare_faces(self, face_embedding: np.ndarray) -> Tuple[Optional[str], float]:
        """Compare face embedding with known faces."""
        if not self.known_faces:
            return None, 0.0

        best_match = None
        best_similarity = 0.0
        
        for name, known_embedding in self.known_faces.items():
            # Calculate cosine similarity
            similarity = np.dot(face_embedding, known_embedding) / \
                        (np.linalg.norm(face_embedding) * np.linalg.norm(known_embedding))
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = name

        # Only return a match if similarity is high enough
        if best_similarity > self.similarity_threshold:
            return best_match, best_similarity
        else:
            # Print unknown person detection with timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{timestamp}] Unknown Person Detected")
            return None, best_similarity

    def process(self, frame: np.ndarray, human_detections: List) -> List[FaceResult]:
        """Detect and process faces in the frame."""
        try:
            # Detect faces with stricter parameters
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=self.min_neighbors,
                minSize=self.min_face_size,
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            results = []
            current_time = datetime.now()
            
            # If faces detected, print total count
            if len(faces) > 0:
                timestamp = current_time.strftime("%Y-%m-%d %H:%M:%S")
                print(f"\n[{timestamp}] Number of people detected: {len(faces)}")
            
            for idx, (x, y, w, h) in enumerate(faces, 1):
                # Additional validation check for face size
                if w < self.min_face_size[0] or h < self.min_face_size[1]:
                    continue
                    
                # Check face region brightness and contrast
                face_roi = gray[y:y+h, x:x+w]
                if not self._is_valid_face(face_roi):
                    continue
                
                face = frame[y:y+h, x:x+w]
                face_resized = cv2.resize(face, (64, 64))
                embedding = face_resized.flatten() / 255.0
                
                # Compare with known faces
                identity, confidence = self.compare_faces(embedding)
                
                # Print recognition result for each person
                timestamp = current_time.strftime("%Y-%m-%d %H:%M:%S")
                if identity and confidence > self.similarity_threshold:
                    last_print_time = self.last_printed.get(identity)
                    if last_print_time is None or \
                       (current_time - last_print_time).total_seconds() >= self.print_cooldown:
                        print(f"[{timestamp}] Person {idx}: Recognized as {identity}")
                        self.last_printed[identity] = current_time
                else:
                    print(f"[{timestamp}] Person {idx}: Unknown")
                
                results.append(FaceResult(
                    bbox=(float(x), float(y), float(x+w), float(y+h)),
                    embedding=embedding,
                    identity=identity if confidence > self.similarity_threshold else None,
                    confidence=float(confidence)
                ))
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error during face recognition: {str(e)}")
            return []

    def _is_valid_face(self, face_roi: np.ndarray) -> bool:
        """Check if the detected face region is valid based on image properties."""
        # Check minimum size
        if face_roi.shape[0] < self.min_face_size[0] or face_roi.shape[1] < self.min_face_size[1]:
            return False
        
        # Check brightness
        mean_brightness = np.mean(face_roi)
        if mean_brightness < 30 or mean_brightness > 240:  # Too dark or too bright
            return False
        
        # Check contrast
        std_dev = np.std(face_roi)
        if std_dev < 20:  # Too little contrast
            return False
        
        return True