---
title: PrivaMed
emoji: 🏥
colorFrom: blue
colorTo: blue
sdk: docker
pinned: false
---

# PrivaMed - Federated Learning for Medical AI

A privacy-preserving federated learning system that trains AI models across multiple hospitals without sharing patient data.

## 🎯 Live Demo
[Try PrivaMed](https://huggingface.co/spaces/NMMAITA/PrivaMed)

## 🔬 What It Does

PrivaMed enables hospitals to collaboratively train powerful medical AI models while keeping patient data completely private. The system currently supports:

- **Diabetes Risk Assessment** - 76.6% accuracy
- **Heart Disease Prediction** - 83.4% accuracy
- **Cancer Screening** - Coming Soon

## 🛡️ How It Works

1. **Local Training**: Each hospital trains on its own data - nothing leaves their servers
2. **Weight Sharing**: Only model parameters are sent to the central server
3. **FedAvg Aggregation**: The server combines weights to create a stronger global model
4. **Privacy Guaranteed**: Raw patient data never transmitted or stored externally

## 📊 Features

- **Federated Training Dashboard**: Real-time visualization of distributed training
- **Multi-Disease Prediction**: Instant risk assessment for diabetes and heart disease
- **Scalable Architecture**: Easily add new disease models
- **HIPAA/GDPR Compliant**: Privacy by design

## 🏗️ Project Structure
```
PrivaMed/
├── app.py                  # Flask web application
├── server.py               # Federated aggregation server
├── client.py               # Hospital client simulation
├── model.py                # Neural network definition
├── diabetes_model.keras    # Trained diabetes model
├── heart_model.keras       # Trained heart disease model
├── templates/
│   ├── landing.html       # Marketing page
│   ├── index.html         # Training dashboard
│   └── predict.html       # Prediction interface
├── diabetes.csv           # Diabetes dataset
└── heart.csv              # Heart disease dataset
```

## 🚀 Quick Start
```bash
pip install -r requirements.txt
python3 app.py
```

Open `http://localhost:8000`

## 📈 Results

- **Diabetes Model**: 76.6% accuracy (3 federated rounds)
- **Heart Disease Model**: 83.4% accuracy (3 federated rounds)
- **Zero data sharing** between simulated hospitals

## 🛠️ Tech Stack

- Python 3.9
- Flower (Federated Learning)
- TensorFlow/Keras
- Flask
- Pandas
- Chart.js

## 💡 Use Cases

- Multi-hospital disease prediction
- Privacy-preserving medical research
- Collaborative AI training without data centralization
- HIPAA-compliant machine learning

## 📫 Contact

- GitHub: [nmaaitallh](https://github.com/nmaaitallh)
- LinkedIn: [Nour Maaita](https://www.linkedin.com/in/nour-maaita-197733243/)

---

© 2026 Nour Maaita. All rights reserved.
