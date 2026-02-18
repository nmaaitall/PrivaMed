# PrivaMed - Federated Learning for Medical AI

A privacy-preserving federated learning system that trains a shared AI model across multiple hospitals without sharing patient data.

## Live Demo
[Try PrivaMed](https://privamed.onrender.com)

## How It Works

Each hospital uploads its local dataset and trains independently. Only model weights are sent to the central server — raw patient data never leaves the hospital. The server aggregates all weights using the FedAvg algorithm and returns a stronger global model to everyone.

## Project Structure

- `model.py` - Neural network model
- `client.py` - Hospital client (local training)
- `server.py` - Central server (FedAvg aggregation)
- `app.py` - Flask web application
- `results.py` - Visualize training results
- `templates/` - Web interface

## Installation

pip install -r requirements.txt

## Usage

python3 app.py

Then open http://localhost:8000

## Results

Reached **77% accuracy** on Diabetes dataset in 3 federated rounds with zero data sharing between hospitals.

## Tech Stack

- Python 3.9
- Flower (flwr)
- TensorFlow
- Flask
- Pandas
- Matplotlib

## Contact

- GitHub: [nmaaitallh](https://github.com/nmaaitallh)
- LinkedIn: [Nour Maaita](https://www.linkedin.com/in/nour-maaita-197733243/)

© 2026 Nour Maaita. All rights reserved.