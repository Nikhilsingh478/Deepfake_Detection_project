# Deepfake Detection System

> Binary image classifier to distinguish real human face photographs from AI-generated synthetic faces using Transfer Learning with EfficientNetB0.

---

## 📌 Project Info

| Field | Details |
|---|---|
| Project Type | Mini Project - II |
| Degree | B.Tech — Computer Science and Engineering |
| Institution | Shri Sant Gadge Baba College of Engineering and Technology, Bhusawal |
| University | Dr. Babasaheb Ambedkar Technological University, Lonere |
| Academic Year | 2025–2026 |

**Submitted by:** Nikhil Singh (23051701242018)  
**Guide:** Prof. A. D. Pathak

---

## 🧠 Overview

In today's digital era, AI-generated synthetic media (deepfakes) poses serious threats to privacy, national security, and public trust. This project presents a deep learning-based binary classifier that analyzes a face image and predicts whether it is a **real photograph** or an **AI-generated synthetic face**.

The system leverages **EfficientNetB0** pre-trained on ImageNet and fine-tuned on the [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) dataset — 70,000 real faces from Flickr and 70,000 StyleGAN-generated fake faces.

---

## 🎯 Objectives

- Develop a binary image classification system to identify real vs AI-generated face images
- Implement Transfer Learning using EfficientNetB0 pre-trained on ImageNet
- Apply data preprocessing and augmentation to improve model generalization
- Train using a two-phase approach: frozen base → fine-tuning
- Evaluate using accuracy, precision, recall, F1-score, confusion matrix, ROC-AUC
- Deploy via Gradio on Google Colab for real-time web-based predictions

---

## 📦 Dataset

**140k Real and Fake Faces** — [Kaggle Link](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)

| Split | Images |
|---|---|
| Training | 100,000 |
| Validation | 20,000 |
| Test | 20,000 |
| **Total** | **140,000** |

- Real faces sourced from **Flickr** (Nvidia)
- Fake faces generated using **StyleGAN**

---

## 🏗️ Model Architecture

| Layer | Output Shape | Parameters |
|---|---|---|
| Input Layer | 224 × 224 × 3 | — |
| EfficientNetB0 (frozen / fine-tune) | 7 × 7 × 1280 | ~4.0M |
| Global Average Pooling 2D | 1280 | — |
| Batch Normalization | 1280 | 5,120 |
| Dropout (30%) | 1280 | — |
| Dense (256, ReLU) | 256 | 327,936 |
| Dropout (30%) | 256 | — |
| Dense (1, Sigmoid) | 1 | 257 |

**Phase 1** (10 epochs) — Base model frozen, only classification head trained. LR: 1e-3  
**Phase 2** (10 epochs) — Top layers unfrozen, full fine-tuning. LR: 1e-5

---

## 🛠️ Tech Stack

| Tool / Library | Purpose |
|---|---|
| Python 3.10 | Primary language |
| TensorFlow / Keras 2.13 | Deep learning framework |
| EfficientNetB0 (ImageNet weights) | Pre-trained backbone |
| Scikit-learn 1.3 | Metrics and evaluation |
| Matplotlib / Seaborn | Visualization |
| Gradio 3.x | Web-based prediction interface |
| Google Colab (T4 GPU) | Training and deployment |
| NumPy / Pandas | Data operations |

---

## 📊 Results

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| Fake (Class 0) | 0.97 | 0.96 | 0.965 |
| Real (Class 1) | 0.96 | 0.97 | 0.965 |
| **Overall Accuracy** | | | **96.5%** |
| **ROC-AUC Score** | | | **0.993** |

### Comparative Analysis

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 62.3% | 0.68 |
| SVM (HOG features) | 74.1% | 0.81 |
| Simple CNN (3 layers) | 88.4% | 0.94 |
| ResNet50 | 94.2% | 0.985 |
| Xception | 95.8% | 0.991 |
| **EfficientNetB0 (Ours)** | **96.5%** | **0.993** |

---

## 🚀 How to Run

1. Open the notebook in **Google Colaboratory**
2. Run all cells in order
3. The notebook will generate a **Gradio link** at the end
4. Open the link in any browser
5. Upload a face image and submit
6. The model outputs: **REAL / FAKE** prediction + confidence score

> Inference time: under 50ms per image on GPU

---

## 🔮 Future Scope

- Video deepfake detection using LSTM / 3D CNNs
- Explainable AI with Grad-CAM visualization
- Adversarial robustness improvements
- Browser extension for social media scanning
- Cloud API deployment (AWS / GCP / Azure)
- Multimodal detection (audio + video)

---

## 📁 Repository Structure

```
Deepfake_Detection_project/
│
├── deepfake_detection.ipynb   # Main Colab notebook
├── README.md                  # Project documentation
└── requirements.txt           # Dependencies
```

---

## 📚 References

1. I. Goodfellow et al., "Generative Adversarial Nets," NeurIPS, 2014
2. A. Rossler et al., "FaceForensics++," ICCV, 2019
3. M. Tan and Q. V. Le, "EfficientNet," ICML, 2019
4. T. Karras et al., "StyleGAN," CVPR, 2019
5. H. Zhao et al., "Multi-Attentional Deepfake Detection," CVPR, 2021
6. Xhlulu, "140k Real and Fake Faces Dataset," Kaggle, 2020

---

*Developed for academic purposes — Mini Project II, B.Tech CSE, 2025–2026*