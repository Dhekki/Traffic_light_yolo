# 🚦 Traffic Light Detection & Classification Pipeline

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32.2-FF4B4B.svg)](https://streamlit.io/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-yellow.svg)](https://ultralytics.com/)

A Computer Vision Proof of Concept (PoC) designed to detect and classify the state (Red, Yellow, Green) of traffic lights in real-world scenarios.

## 🧠 Architecture Overview

This project implements a robust **Two-Stage Pipeline** adhering to Clean Code and SOLID principles (Single Responsibility Principle):

1. **Stage 1: Object Detection (`YoloTrafficLightDetector`)**
   - Utilizes a pre-trained **YOLOv8** foundational model to accurately locate traffic lights in the image, effectively extracting the Region of Interest (ROI) and ignoring irrelevant background noise (cars, pedestrians).

2. **Stage 2: State Classification (`SpatialStateClassifier`)**
   - Implements a highly efficient **Spatial Heuristic** algorithm via OpenCV. Instead of relying on fragile pixel color logic (which fails under glare or cloudy conditions), this classifier converts the ROI to a Value channel, applies an Otsu's binarization, and determines the light's state based on its vertical spatial position (Top = Red, Middle = Yellow, Bottom = Green), backed by an HSV color fallback.

## 🚀 How to Run (Docker)

The application is fully containerized. You do not need to install Python or OpenCV locally, just Docker.

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/traffic-light-ai.git](https://github.com/your-username/traffic-light-ai.git)
   cd traffic-light-ai
