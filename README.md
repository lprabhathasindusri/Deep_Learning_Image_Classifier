# Deep Learning Image Classifier using PyTorch

## Project
Image Classification using a pretrained ResNet18 model on the CIFAR-10 dataset.

## Features
- Transfer Learning using ResNet18
- Data Augmentation
- CIFAR-10 Dataset
- Training Accuracy and Loss Curves
- Evaluation using Classification Report
- Saved Model
- Inference Script

## Requirements

Install the required packages:

```bash
pip install -r requirements.txt
```

## Train the Model

Run the Jupyter notebook:

```
Deep_Learning_CIFAR10.ipynb
```

## Saved Model

```
saved_models/resnet18_cifar10.pth
```

## Run Prediction

Place an image named `test.jpg` in the project folder and run:

```bash
python predict.py
```