# Deep Learning - Assignment 3

This repository contains the notebooks, helper scripts, and dataset organization used for **Assignment 3 of a Deep Learning course at UNAM**. It focuses on modern computer vision and audio tasks, including face classification with FairFace, command recognition from audio, and training Vision Transformer (ViT) models on datasets such as CIFAR-10. The goal is to provide a complete, reproducible environment for experimenting with different architectures and training strategies.

## Repository contents

### Main notebooks

- `2b_rostros.ipynb`: Baseline training of a face classification model (FairFace or a similar dataset).
- `2b_rostros_finetune.ipynb`: Fine-tuning of the face model, typically starting from a pretrained backbone.
- `2c_audio.ipynb`: Experiments with audio data (loading datasets, feature extraction, and training audio models).
- `4b_vit_cifar10.ipynb`: Training a Vision Transformer (ViT) model on the CIFAR-10 dataset.
- `vit_fairface.ipynb`: Training a ViT-based model for face classification using FairFace.
- `vit_fairface_resnet.ipynb`: Experiments comparing or combining ViT and ResNet architectures on the face dataset.
- `vit_fairface_old.ipynb`: Older version of the ViT pipeline for FairFace (kept for reference/history).
- `commando_voz.ipynb`: Notebook focused on voice/command recognition (audio classification).
- `organize_fairface_data.ipynb`: Utility notebook to organize the FairFace dataset into train/validation folders.

### Data structure

- `datos/`: General folder for storing raw datasets (images, audio, etc.). Exact contents may vary.
- `train_groups/`: Training data organized into subfolders by class or group.
  - `train_groups/0/`, `train_groups/1/`, ..., `train_groups/8/`
- `val_groups/`: Validation data organized into subfolders by class or group.
  - `val_groups/0/`, `val_groups/1/`, ..., `val_groups/8/`
- `fairface_label_train.csv`: CSV file with labels for the FairFace training split.
- `fairface_label_val.csv`: CSV file with labels for the FairFace validation split.

## Requirements

The notebooks are designed to run with Python 3 and typical deep learning libraries, for example:

- `numpy`, `pandas`, `matplotlib`
- `torch`, `torchvision`
- `scikit-learn`
- Additional audio libraries such as `torchaudio` or `librosa` (depending on the notebook)

Install the required packages using `pip`, adapting versions as needed for your environment:

```bash
pip install numpy pandas matplotlib torch torchvision scikit-learn librosa torchaudio
```

## How to run the notebooks

1. Clone or download this repository.
2. Create and activate a Python environment (e.g. with `venv` or Conda) and install the dependencies.
3. Open the `.ipynb` notebooks with Jupyter, VS Code, or Google Colab.
4. Before running training cells, ensure that the paths to the data (`datos/`, `train_groups/`, `val_groups/`, CSVs) match your local directory structure.

## Additional notes

- Some notebooks assume that FairFace has already been downloaded and organized with `organize_fairface_data.ipynb`.
- Training can be computationally expensive; using a GPU is highly recommended.
- This repository is intended as course material and an assignment submission. Feel free to adapt or extend the notebooks according to the specific requirements of your course.