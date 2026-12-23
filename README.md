# Long Hair Identification

## Project Overview
This project identifies whether a person has long or short hair using a deep learning model. It also estimates the person's age and applies a decision-making rule based on the estimated age.

The project is designed for people in the 20–30 age range. For this range, long hair is assigned a simulated female label and short hair a simulated male label. For people outside this range, the application asks the user to voluntarily provide a gender label.

**Note:** These are demonstration labels based on hair length, not actual gender predictions. Age and hair-length predictions are estimates and may not always be accurate.

## Technologies Used
- Python
- TensorFlow and Keras
- MobileNetV2
- DeepFace
- OpenCV
- Gradio
- NumPy
- PIL

## Dataset
The project uses a dataset containing 300 images with six original hair categories:

- Long Curly Hair
- Long Straight Hair
- Long Wavy Hair
- Short Curly Hair
- Short Straight Hair
- Short Wavy Hair

These categories were grouped into two classes: `Long_Hair` and `Short_Hair`.

| Dataset Split | Long Hair | Short Hair | Total |
|---|---:|---:|---:|
| Training | 91 | 115 | 206 |
| Validation | 26 | 33 | 59 |
| Testing | 12 | 23 | 35 |
| **Total** | **129** | **171** | **300** |

## Model Development
MobileNetV2 with transfer learning was used for hair-length classification.

Two models were trained:
- Model 1: Basic transfer learning model.
- Model 2: Transfer learning model with data augmentation.

Model 2 was selected for the application.

### Model 2 Performance
- Training accuracy: 93.69%
- Validation accuracy: 91.53%
- Testing accuracy: 77.14%
- Testing loss: 1.0221

## Age Estimation
DeepFace is used to estimate the person's age from the uploaded image. The estimated age is used by the application's decision logic.

Age estimation is approximate and can produce incorrect results.

## Application Logic
1. The user uploads an image.
2. The application estimates the person's age.
3. The hair classification model predicts long or short hair.
4. If the estimated age is between 20 and 30, the application displays the corresponding simulated label.
5. If the estimated age is outside this range, the application asks for a user-provided gender label.

## Running the Application

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

The application provides a Gradio interface for uploading an image and viewing the predictions.

## Project Files
- `app.py` – Application and prediction logic.
- `hair_length_model.keras` – Trained hair classification model.
- `Intern1.ipynb` – Model training and experimentation notebook.
- `requirements.txt` – Project dependencies.

## Limitations
- Age estimation may not match a person's actual age.
- Hair classification may produce incorrect predictions.
- The test dataset contains 35 images, so the measured test accuracy should be interpreted with this limitation in mind.
- The displayed gender labels are simulated for demonstration and should not be interpreted as actual gender identification.

## Conclusion
This project demonstrates the use of transfer learning, image classification, age estimation, and Gradio to build an interactive machine learning application.</WritingBlock
