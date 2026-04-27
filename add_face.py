import cv2
import os
import numpy as np
from pathlib import Path
import argparse

def add_known_face(name: str):
    # Create directory for the person if it doesn't exist
    save_dir = Path("data/face_database/known_faces") / name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    print(f"Adding face for: {name}")
    print("Press 'c' to capture (capture 5 images)")
    print("Press 'q' to quit")
    
    count = 0
    while count < 5:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        # Draw rectangle around faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Display the frame
        cv2.imshow('Add Known Face', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') and len(faces) > 0:
            # Save the face image
            x, y, w, h = faces[0]  # Take the first face detected
            face_img = frame[y:y+h, x:x+w]
            save_path = save_dir / f"{name}_{count}.jpg"
            cv2.imwrite(str(save_path), face_img)
            print(f"Saved image {count+1}/5")
            count += 1
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"Successfully added {count} images for {name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Add a known face to the database')
    parser.add_argument('name', type=str, help='Name of the person to add')
    args = parser.parse_args()
    
    add_known_face(args.name) 