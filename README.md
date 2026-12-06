# AI Finance Assistant

A beginner-friendly personal finance web app built with Flask and Machine Learning.
It is made for educational and portfolio purposes and does not give professional financial advice.

## Features
- User registration and login (passwords are hashed)
- Add, edit and delete income and expense transactions
- AI-based expense categorization (TF-IDF + Logistic Regression)
- Monthly budget with overspending warning
- Spending-by-category pie chart
- AI insights (top spending category, savings rate)
- Spending forecast using Linear Regression (needs 3+ months of data)

## Tech Stack
Python, Flask, SQLite, scikit-learn, HTML, CSS, JavaScript (Chart.js)

## How to Run
1. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. Train the AI model (creates `model.pkl`):
   ```
   python train_model.py
   ```
3. Start the app:
   ```
   python app.py
   ```
4. Open http://127.0.0.1:5000 in your browser.

## Limitations
- The category model is trained on a small example dataset, so it can make mistakes.
- Forecasts are estimates and may not reflect unexpected expenses.

## Author
Dasam Archana