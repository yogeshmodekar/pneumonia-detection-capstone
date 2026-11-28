# Pneumonia Detection Using VGG16 Transfer Learning

## Project Overview

This project implements a deep learning-based Pneumonia Detection application using chest X-ray DICOM images.

The application uses a VGG16 Transfer Learning model trained to classify chest X-ray images into two categories:

- 0 – No Pneumonia
- 1 – Pneumonia

## Technologies Used

- Python
- TensorFlow / Keras
- VGG16 Transfer Learning
- Streamlit
- OpenCV
- NumPy
- Pydicom

## Model Architecture

- Model: VGG16 Transfer Learning
- Input image size: 224 × 224 × 3
- Image format: Grayscale converted to three channels
- Normalization: Pixel values scaled between 0 and 1
- Output: Binary classification

## Application Features

- DICOM image upload
- DICOM image preprocessing
- Chest X-ray image preview
- Pneumonia prediction
- Pneumonia probability display
- Streamlit web interface

## Project Structure

```text
Pneumonia_Streamlit_App/
│
├── app.py
├── app_utils.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── best_pneumonia_model.keras
│
├── sample_images/
└── screenshots/
```

## Run Locally

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the application:

```bash
python -m streamlit run app.py
```

Open the local application at:

http://localhost:8501

## Deployment

The application is intended for deployment using Streamlit Community Cloud connected to GitHub.

## Disclaimer

This project is developed for academic and educational purposes only. It is not a clinically validated medical diagnostic tool. Predictions must not be used for clinical decisions or patient treatment.