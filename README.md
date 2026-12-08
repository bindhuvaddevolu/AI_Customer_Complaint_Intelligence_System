# AI Customer Complaint Intelligence System

## Project Overview

The AI Customer Complaint Intelligence System is a Machine Learning and NLP-based application designed to automatically analyze customer complaints.

The system classifies customer complaints into different categories and provides additional information such as prediction confidence, sentiment, priority, department routing, and a suggested response.

## Features

- Complaint Category Prediction
- Prediction Confidence Score
- Sentiment Analysis
- Priority Assignment
- Automatic Department Routing
- Suggested Customer Response
- Interactive Streamlit Web Interface

## Complaint Categories

The system currently supports five categories:

1. Payment Issue
2. Delivery Issue
3. Technical Issue
4. Refund Issue
5. Account Issue

## Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- VADER Sentiment Analysis
- Streamlit
- Joblib

## Machine Learning Workflow

Customer Complaint
        ↓
TF-IDF Vectorization
        ↓
Logistic Regression
        ↓
Category Prediction
        ↓
Confidence Score

The predicted category is then used for rule-based priority assignment,
department routing, and suggested responses.

VADER is used separately to analyze the sentiment of the complaint.

## Model Training

The complaint dataset is loaded using Pandas.

The dataset is divided into training and testing sets using an 80/20 split.

TF-IDF is used to convert complaint text into numerical features.

A Logistic Regression classifier is trained using the transformed training data.

The trained model achieved 95% accuracy on the current prototype test set.

## Project Structure

AI_Customer_Complaint_Intelligence_System/

- app.py
- train_model.py
- complaints.csv
- model.pkl
- vectorizer.pkl
- requirements.txt
- README.md

## Installation

Install the required Python packages:

pip install -r requirements.txt

## Train the Model

Run:

python train_model.py

This creates:

- model.pkl
- vectorizer.pkl

## Run the Application

Run:

streamlit run app.py

Then open the local Streamlit application in the browser.

## Future Enhancements

- Larger real-world complaint dataset
- More complaint categories
- Improved model evaluation and probability calibration
- LLM-based personalized response generation
- Database integration for complaint history
- Analytics dashboard