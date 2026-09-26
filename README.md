# Suspicious Human Detection System

A comprehensive computer vision system designed for real-time human detection, facial recognition, and suspicious behavior analysis. This project leverages state-of-the-art models like YOLOv8 and InsightFace to provide robust security monitoring and identification capabilities.

## 🚀 Features

- **Human Detection**: Real-time detection and localization of individuals using YOLOv8.
- **Face Recognition**: Advanced facial identification using InsightFace and FAISS for fast similarity search.
- **Object Tracking**: Continuous tracking of detected individuals across frames.
- **Behavior Analysis**: Automated analysis of human behavior to identify suspicious activities.
- **Real-time Visualization**: Interactive display with detection bounding boxes, tracking IDs, and alert overlays.
- **Anonymization Mode**: Option to anonymize non-suspicious individuals for privacy compliance.
- **Alert System**: Immediate notification triggers based on behavioral analysis.

## 🛠️ Tech Stack

- **Core**: Python 3.10+
- **Deep Learning**: PyTorch
- **Computer Vision**: OpenCV, Ultralytics (YOLOv8), InsightFace
- **Data Processing**: NumPy, Faiss, Shapely
- **UI/Utilities**: Pygame, PyYAML, tqdm, Pillow

## 📂 Folder Structure

```text
SIP_V5 - Copy/
├── config/             # YAML configuration files
├── data/               # Face database and sample data
├── logs/               # Application log files
├── models/             # Detection, recognition, tracking, and behavior modules
├── utils/              # Visualization and alert utilities
├── add_face.py         # Script to add new faces to the database
├── run.py              # Main entry point for the detection system
├── requirements.txt    # Python dependencies
├── setup.sh            # Environment setup script
├── Dockerfile          # Docker container configuration
└── yolov8n.pt          # Pre-trained YOLOv8 model weights
```

## ⚙️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/KanishkaGole/Suspicious-Human-Detection-System.git
   cd Suspicious-Human-Detection-System
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Install system requirements** (Linux/Ubuntu):
   ```bash
   sudo apt-get update && sudo apt-get install -y libgl1-mesa-glx libglib2.0-0
   ```

## 🎮 Usage

### Running the System
To start the detection system on a video file or webcam:
```bash
python run.py --video 0 --mode live
```

### Adding Faces to Database
To register a new face for recognition:
```bash
python add_face.py --name "John Doe" --image "path/to/image.jpg"
```

## 🐳 Docker Setup

Build and run the system using Docker:
```bash
docker build -t suspicious-human-detection .
docker run --device /dev/video0 suspicious-human-detection
```

## 👤 Contributors

- **Kanishka Gole** - [GitHub Profile](https://github.com/KanishkaGole)
- **Disha Gaonkar**
- **Jhilik Biswas**

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
