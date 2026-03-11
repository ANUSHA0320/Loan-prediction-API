# Loan Prediction API

A machine learning-powered REST API for predicting loan approval outcomes based on applicant data.

## Project Structure

```
├── main.py              # FastAPI application entry point
├── train_model.py       # Model training script
├── requirements.txt     # Python dependencies
├── data/
│   ├── Train_data.csv   # Training dataset
│   └── Test_data.csv    # Test dataset
└── frontend/
    └── index.html       # Frontend interface
```

## Features

- Loan approval prediction using machine learning
- REST API built with FastAPI
- Scikit-learn based model training pipeline
- Simple web frontend for interaction

## Tech Stack

- **Python 3.12**
- **FastAPI** – API framework
- **scikit-learn** – Machine learning
- **pandas** – Data processing
- **numpy** – Numerical computing
- **scipy** – Scientific computing

## Installation

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd loan-prediction-api
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv env
   # Windows
   env\Scripts\activate
   # macOS/Linux
   source env/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Train the Model

```bash
python train_model.py
```

### Run the API

```bash
python main.py
```

The API will be available at `http://localhost:8000`.

### API Documentation

Once running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## API Endpoints

| Method | Endpoint    | Description             |
|--------|-------------|-------------------------|
| POST   | `/predict`  | Predict loan approval   |
| GET    | `/health`   | Health check            |

## Input Features

| Feature              | Type    | Description                  |
|----------------------|---------|------------------------------|
| `Gender`             | string  | Male / Female                |
| `Married`            | string  | Yes / No                     |
| `Dependents`         | integer | Number of dependents         |
| `Education`          | string  | Graduate / Not Graduate      |
| `Self_Employed`      | string  | Yes / No                     |
| `ApplicantIncome`    | float   | Applicant's income           |
| `CoapplicantIncome`  | float   | Co-applicant's income        |
| `LoanAmount`         | float   | Loan amount requested        |
| `Loan_Amount_Term`   | float   | Loan term in months          |
| `Credit_History`     | float   | Credit history (1.0 / 0.0)   |
| `Property_Area`      | string  | Urban / Semiurban / Rural    |

## double click on index.html for Web UI to test the FastApI