#!/bin/bash

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install requirements
pip install -r requirements.txt

# Create necessary directories
mkdir -p data/face_database
mkdir -p logs
mkdir -p assets

# Download default alert sounds
wget -O assets/unknown_face.wav https://example.com/alert1.wav
wget -O assets/zone_breach.wav https://example.com/alert2.wav

# Download default face recognition model
python -c "import insightface; insightface.model_zoo.get_model('buffalo_l')"

echo "Setup complete! Activate the environment with: source venv/bin/activate" 