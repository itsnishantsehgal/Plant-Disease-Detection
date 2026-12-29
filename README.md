# 🌿 Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

A web application that detects plant diseases from leaf images using transfer learning.

**Live app:** https://plant-disease-detection-nishant.streamlit.app

## Features
- Leaf image upload and preview
- Disease prediction with confidence score
- Healthy or diseased status
- Grad-CAM heatmap for visual explanation
- Disease description and recommendation
- Top 3 predictions and prediction time

## Dataset
[PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) (colour images): 54,305 images in 38 classes. After removing 21 exact duplicates, the data was split with stratification into 37,998 training, 8,143 validation and 8,143 test images.

## Method
1. Image verification and duplicate removal
2. Resizing to 224 × 224 and augmentation (flip, rotation, zoom, brightness)
3. Class weights to handle imbalance
4. Baseline CNN, EfficientNetB0 and ResNet50
5. Evaluation using accuracy, precision, recall, F1-score, confusion matrix and Grad-CAM

## Results (test set)
| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Baseline CNN | 53.27% | 60.25% | 52.59% | 48.32% |
| **EfficientNetB0 (deployed)** | **95.03%** | **93.87%** | **95.24%** | **94.34%** |
| ResNet50 | 96.00% | 95.50% | 95.65% | 95.44% |

Precision, recall and F1-score are macro averages. EfficientNetB0 was deployed because it is much lighter than ResNet50 with comparable performance.

## Project Structure
```
app.py              Streamlit application
best_model.keras    Trained EfficientNetB0 model
class_names.json    Class label mapping
requirements.txt    Python dependencies
```

## Run Locally
Use Python 3.13.
```bash
git clone https://github.com/itsnishantsehgal/Plant-Disease-Detection.git
cd Plant-Disease-Detection
pip install -r requirements.txt
streamlit run app.py
```

## Tech Stack
Python, TensorFlow, Keras, scikit-learn, Matplotlib, Streamlit

## Limitations
- PlantVillage images have controlled backgrounds, so accuracy on field photographs may be lower.
- The model always predicts one of the 38 classes, even for unrelated images.
- This is an educational tool. Confirm any treatment with an agriculture expert.

## Author
Nishant Sehgal, MCA student (Labmentix Data Science with AI internship)
