"""
===============================================================================
Classification Project: Automatic Consumer Product Classification Engine 
Application - Prediction
===============================================================================

This file is organised as follows:
1. Data Preprocessing
2. Machine Learning
"""
# Standard libraries
import platform
import csv

# Other libraries
import ultralytics


from csv import DictReader
from pathlib import Path
from shutil import copy2
from ultralytics import YOLO


# Display versions of platforms and packages
print('\n\nPython: {}'.format(platform.python_version()))
print('CSV: {}'.format(csv.__version__))
print('Ultralytics: {}'.format(ultralytics.__version__))



"""
===============================================================================
1. Data Preprocessing
===============================================================================
"""
print(f'\n\n\n1. Data Preprocessing')


# Paths
INPUT_CSV = 'datasets/Flipkart/data.csv'
SOURCE_FOLDER = 'datasets/Flipkart/Images'
OUTPUT_FOLDER = 'datasets/images'

# Image preparation
Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)
with open(file=INPUT_CSV, mode='r', encoding='utf-8') as f:
  reader = DictReader(f)
  for row in reader:
    image_name = row['pictures_id']
    class_name = row['category']
    source_path = Path(SOURCE_FOLDER) / image_name
    destination_dir = Path(OUTPUT_FOLDER) / class_name
    destination_path = destination_dir / image_name
    destination_dir.mkdir(parents=True, exist_ok=True)

    if source_path.exists():
      copy2(str(source_path), str(destination_path))
    else:
      print(f'Image not found: {source_path}')



"""
===============================================================================
2. Machine Learning
===============================================================================
"""
print(f'\n\n\n2. Machine Learning')


# Load the pre-trained YOLO model
model = YOLO(model='models/yolo26x-cls.pt', task='classify', verbose=True)

# Train the model
train_path = 'datasets/images'
results = model.train(data=train_path, epochs=100, patience=5)

# Evaluation
scores = model.val()
print(f'\nBest result score top1: {scores.top1}')
print(f'Best result score top5: {scores.top5}')

# Model persistence
model.export()
