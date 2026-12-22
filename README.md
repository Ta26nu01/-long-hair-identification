# -long-hair-identification

# Long Hair Identification System

## Overview
An AI-based project that classifies hair length and estimates a person's age using machine learning.

## Technologies Used
- Python
- TensorFlow
- Keras
- MobileNetV2
- DeepFace
- Gradio
- OpenCV

## Features
- Long and short hair classification.
- Age estimation using DeepFace.
- Age-based demonstration decision logic.
- Interactive Gradio GUI.
- Image upload and prediction results.

## Model Details
The hair classification model was trained using transfer learning with MobileNetV2 and data augmentation.

## Disclaimer
Age and hair classifications are estimates. The age-based decision logic produces simulated demonstration labels, not actual gender predictions.

## How to Run
Install dependencies:

pip install -r requirements.txt

Run the application:

python app.py
