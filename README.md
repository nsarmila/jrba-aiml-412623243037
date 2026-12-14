## Project Overview

The AI-Powered IT Support Ticket Classification System is a Machine Learning project that automatically classifies customer complaints into different support categories.

It helps organize customer support tickets and makes the ticket-handling process easier and faster.
## Problem Statement

Customer support teams receive many complaints every day. Manually identifying and sorting each complaint takes time.

This project uses Natural Language Processing (NLP) and Machine Learning to predict the category of a customer complaint automatically.
## Technologies Used

- Python
- Machine Learning
- Natural Language Processing (NLP)
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Streamlit
## Ticket Categories

The system classifies complaints into four categories:

1. Billing
2. Installation
3. No Connection
4. Slow Speed
## Key Features

- Accepts customer complaints as text.
- Automatically predicts the ticket category.
- Displays prediction confidence scores.
- Identifies complaints that need human support when confidence is low.
- Provides a simple and interactive Streamlit website.
## Model Evaluation

- Accuracy: 96.7%
- Macro F1 Score: 96.3%
## How to Run the Project


### Step 1: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 2: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.
