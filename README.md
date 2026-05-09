# YOLO v1 from Scratch

A complete implementation of YOLO v1 (You Only Look Once) object detection model built from scratch using TensorFlow/Keras, without relying on pre-existing YOLO libraries. This project focuses on understanding the fundamental concepts of modern object detection.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Key Components](#key-components)
- [Data Preparation](#data-preparation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Contributing](#contributing)
- [License](#license)

## Overview

YOLO (You Only Look Once) is a real-time object detection algorithm that treats object detection as a single regression problem. Unlike traditional methods that repurpose classifiers for detection, YOLO predicts bounding boxes and class probabilities directly from full images in one forward pass.

This implementation builds YOLO v1 from the ground up, covering:
- **Anchor box generation and management**
- **Intersection over Union (IoU) calculations**
- **Bounding box encoding/decoding**
- **Grid-based object detection**
- **Training pipeline setup**

## Features

✅ **Anchor Box Generation** - Dynamically generate anchor boxes based on aspect ratios and grid sizes  
✅ **IoU Computation** - Calculate intersection over union for bounding box matching  
✅ **Bounding Box Transformations** - Convert between centroid and min-max formats  
✅ **Data Analysis Tools** - Explore dataset statistics and visualize bounding boxes  
✅ **VGG16 Backbone** - Pre-trained feature extraction with custom detection layers  
✅ **Complete Training Pipeline** - End-to-end setup for object detection training  

## Requirements

- Python 3.7+
- TensorFlow 2.x
- Keras (included with TensorFlow)
- NumPy
- Pandas
- OpenCV (cv2)
- Matplotlib
- BeautifulSoup4

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/yolo_v1_from_scratch.git
cd yolo_v1_from_scratch
```

### 2. Create a Virtual Environment (Recommended)
```bash
# On Windows
python -m venv .venv
.venv\Scripts\activate

# On macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Optional: Download PASCAL VOC Dataset
The project can work with PASCAL VOC dataset. Download from:
```bash
# The VOCtrainval_11-May-2012.tar file should be extracted to the project root
# This will create the VOCdevkit/ directory (already in .gitignore)
```

## Project Structure

```
yolo_v1_from_scratch/
├── src.ipynb                          # Main implementation notebook
├── anchor-boxes-v2.ipynb             # Anchor box analysis notebook
├── training_data.csv                 # Training dataset with annotations
├── cv_data.csv                       # Computer vision data
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Git ignore patterns
├── lib_install.sh                    # Installation script
└── README.md                         # This file
```

## Key Components

### 1. Anchor Boxes (`anchor_boxes` function)
Generates a tensor of anchor boxes that serve as priors for object detection.

**Parameters:**
- `image_size`: Tuple of (width, height, channels)
- `grid_size`: Tuple of (grid_width, grid_height) - how many cells divide the image
- `aspect_ratios`: List of aspect ratios for anchor boxes

**Output:**
- Tensor of shape `(grid_width, grid_height, num_anchors, 4)`
- Each element contains [center_x, center_y, width, height]

**Example:**
```python
anchor_boxes_tensor = anchor_boxes(
    image_size=(416, 416, 3),
    grid_size=(13, 13),
    aspect_ratios=[0.5, 1.0, 2.0]
)
# Output shape: (13, 13, 3, 4)
```

### 2. Coordinate Conversion (`centroid2minmax` function)
Converts anchor boxes from centroid format (cx, cy, w, h) to min-max format (xmin, ymin, xmax, ymax).

**Why:** Centroid format is useful for model predictions, while min-max format is standard for IoU calculations and visualization.

### 3. IoU Computation (`compute_IoU` function)
Calculates Intersection over Union between anchor boxes and ground truth bounding boxes.

**Formula:**
IoU = Area of Intersection / Area of Union

**Purpose:** Used to match ground truth boxes to anchor boxes during training and for NMS (Non-Maximum Suppression) during inference.

## Data Preparation

### Training Data Format

The project uses CSV files with the following structure:

**training_data.csv:**
```
image_id | img_path | img_gt_class_labels | img_gt_bbox_coords
```

Where:
- `img_gt_class_labels`: List of class indices for objects in the image
- `img_gt_bbox_coords`: List of bounding boxes in format [[xmin, ymin, xmax, ymax], ...]

**Example:**
```python
import pandas as pd
import ast

training_data = pd.read_csv("training_data.csv")
training_data["img_gt_class_labels"] = training_data["img_gt_class_labels"].apply(ast.literal_eval)
training_data["img_gt_bbox_coords"] = training_data["img_gt_bbox_coords"].apply(ast.literal_eval)
```

### Dataset Statistics

Use `anchor-boxes-v2.ipynb` to analyze your dataset:
- Average bounding box width and height
- Distribution of object sizes
- Class distribution
- Dataset coverage

## Usage

### 1. Data Exploration
Open and run `anchor-boxes-v2.ipynb` to understand your dataset:
```
jupyter notebook anchor-boxes-v2.ipynb
```

### 2. Model Development
Use `src.ipynb` for building and training the model:
```
jupyter notebook src.ipynb
```

### 3. Key Workflow
1. **Load training data** - Read CSV files and parse annotations
2. **Generate anchor boxes** - Create prior boxes based on grid division
3. **Match ground truth** - Assign objects to anchor boxes using IoU
4. **Build model** - Create neural network with VGG16 backbone
5. **Train** - Optimize detection and localization losses
6. **Evaluate** - Calculate mAP and other metrics

## How It Works

### YOLO Detection Process

1. **Grid Division**: Image is divided into S×S grid cells
2. **Anchor Boxes**: Each cell has K anchor boxes with different aspect ratios
3. **Predictions**: Network predicts:
   - Bounding box offsets (dx, dy, dw, dh)
   - Objectness score (confidence that cell contains object)
   - Class probabilities
4. **Matching**: Ground truth boxes matched to anchors using IoU
5. **Loss Calculation**: Combined localization and classification loss

### Key Differences from Original YOLO

- **Anchor-based**: Uses predefined anchor boxes (more similar to SSD/Faster R-CNN)
- **Modern framework**: Built with Keras/TensorFlow instead of Darknet
- **From scratch**: All core functions implemented manually for learning

## Dataset

This project can work with:

### PASCAL VOC Dataset
- **Classes**: 20 object categories
- **Format**: XML annotations with bounding boxes
- **Download**: http://host.robots.ox.ac.uk/pascal/VOC/

### Custom Datasets
To use your own dataset:
1. Create a CSV file matching the format above
2. Place images in an accessible directory
3. Update image paths in the CSV
4. Adjust image preprocessing as needed

## Model Architecture

```
Input Image (416x416x3)
    ↓
VGG16 Backbone (Pre-trained on ImageNet)
    ↓
Conv Layers (Feature Extraction)
    ↓
Custom Detection Head
    ├─ Bounding Box Regression (4 values)
    ├─ Objectness Score (1 value)
    └─ Class Predictions (num_classes values)
    ↓
Post-processing (NMS, Thresholding)
    ↓
Final Detections
```

**Backbone**: VGG16 - transfers pre-trained ImageNet knowledge  
**Detection Head**: Custom convolutional layers for prediction  
**Output**: Tensor of shape (grid_h, grid_w, num_anchors, 4+1+num_classes)

## Configuration

Key hyperparameters you may want to adjust:

```python
# Image and Grid
IMAGE_SIZE = (416, 416, 3)
GRID_SIZE = (13, 13)
NUM_CLASSES = 20  # For PASCAL VOC

# Anchor boxes
ASPECT_RATIOS = [0.5, 1.0, 2.0]
NUM_ANCHORS = len(ASPECT_RATIOS)

# Training
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 100
IoU_THRESHOLD = 0.25  # For matching boxes
```

## Contributing

Contributions are welcome! Areas for enhancement:

- [ ] Add support for more datasets
- [ ] Implement YOLO v2/v3 improvements
- [ ] Add data augmentation pipeline
- [ ] Create inference script for custom images
- [ ] Add visualization utilities
- [ ] Implement training script with callbacks
- [ ] Add comprehensive unit tests
- [ ] Write dataset conversion utilities

To contribute:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit changes (`git commit -am 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

## Troubleshooting

### Memory Issues
- Reduce batch size
- Use gradient checkpointing
- Work with smaller image sizes

### Slow Training
- Use GPU acceleration (CUDA for NVIDIA GPUs)
- Reduce model complexity initially
- Use data generators for loading

### Import Errors
```bash
# Ensure all packages are installed
pip install -r requirements.txt

# If using Jupyter, reinstall ipykernel
python -m ipykernel install --user
```

## Learning Resources

- [YOLO v1 Paper](https://arxiv.org/abs/1506.02640) - Original research paper
- [Understanding YOLO](https://pjreddie.com/darknet/yolo/) - Author's explanation
- [Object Detection with TensorFlow](https://www.tensorflow.org/hub/tutorials/object_detection)
- [Anchor Boxes Explained](https://towardsdatascience.com/understanding-region-based-convolutional-neural-networks-r-cnn-3d4f73a006a)

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{redmon2016you,
  title={You only look once: Unified, real-time object detection},
  author={Redmon, Joseph and Divvala, Santosh and Girshick, Ross and Farhadi, Ali},
  journal={arXiv preprint arXiv:1506.02640},
  year={2016}
}
```

## Acknowledgments

- Original YOLO implementation by Joseph Redmon
- PASCAL VOC dataset creators
- TensorFlow and Keras teams for excellent deep learning frameworks

## Support

For questions, issues, or suggestions:
- Open an GitHub issue
- Check existing issues for solutions
- Review notebooks for implementation details

---

**Happy Learning!** 🚀  
This project is designed to help you understand object detection from first principles.
