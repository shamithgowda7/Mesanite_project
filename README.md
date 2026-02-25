# Mesanite Project

Mesanite is a unified platform for deepfake detection, integrating multiple state-of-the-art models for robust analysis.

## Project Structure
The project is organized into self-contained model modules under the `models/` directory. Each model can be used independently or integrated into a larger pipeline.

```
Mesanite/
├── models/
│   ├── fsbi_deepfake/      # FSBI Frequency-based model
│   │   ├── src/            # Model architecture
│   │   ├── weights/        # Pre-trained weights (.pth)
│   │   ├── inference.py    # Main script
│   │   └── README.md       # Model-specific guide
│   └── prnu_detection/     # PRNU Noise-based model
│       ├── weights/        # Pre-trained weights (.pkl)
│       ├── inference.py    # Training/Eval script
│       ├── test.py         # Testing script
│       └── README.md       # Model-specific guide
├── README.md               # This file
└── requirements.txt        # Combined dependencies for all models
```

## Getting Started

### 1. Setup
You can install all dependencies for the entire project:
```bash
pip install -r requirements.txt
```
Or navigate to a specific model folder and install its individual `requirements.txt`.

### 2. Available Models

#### FSBI Deepfake Detection
Located in `models/fsbi_deepfake/`. Best for frequency-domain analysis of deepfakes.
- **Run**: `python models/fsbi_deepfake/inference.py`

#### PRNU Detection Engine
Located in `models/prnu_detection/`. Focuses on sensor noise patterns to detect manipulations.
- **Run**: `python models/prnu_detection/test.py`

## Team Integration
Each model folder is designed to be easily shared or integrated. Teammates can simply copy a model directory into their own projects and follow the model-specific README.
