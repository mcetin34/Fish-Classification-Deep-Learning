# Fish Classification with Deep Learning

## Project Overview
This project aims to classify nine seafood categories using Convolutional Neural Networks (CNN) and MobileNetV2 Transfer Learning.

## Dataset
[A Large Scale Fish Dataset – Kaggle](https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset)

- Total images: 9,000
- Number of classes: 9
- Input image size: 128 × 128 pixels
- Train/Test split: 80% / 20%

## Model Performance

| Metric | CNN | MobileNetV2 |
|---|---:|---:|
| Train Accuracy | 99.42% | 100% |
| Test Accuracy | 96.78% | 99.83% |
| Test Loss | 0.1212 | 0.0043 |

## Application
A Streamlit application allows users to upload fish images and select either CNN or MobileNetV2 for classification.

## Technologies
- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Pillow
- Streamlit

## Limitations
The dataset contains previously augmented images. Therefore, high test accuracy may not reflect performance on independent real-world images.

## Dataset Reference
Ulucan, O., Karakaya, D., & Turkan, M. (2020). A Large-Scale Dataset for Fish Segmentation and Classification. IEEE ASYU.

## Author
Murat Cetin
