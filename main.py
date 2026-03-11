from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle

# Import CORS middleware
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Loan Default Prediction API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
model = pickle.load(open("loan_model.pkl", "rb"))
encoders = pickle.load(open("label_encoders.pkl", "rb"))


class LoanInput(BaseModel):
    Gender: str
    Married: str
    Dependents: str
    Education: str
    Self_Employed: str
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: int
    Property_Area: str


@app.get("/")
def home():
    return {"message": "Loan Default Prediction API Running"}


@app.post("/predict")
def predict(data: LoanInput):

    df = pd.DataFrame([data.dict()])

    # Encode categorical columns
    for col in encoders:
        if col in df.columns:
            df[col] = encoders[col].transform(df[col].astype(str))

    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    result = "Default" if pred == 0 else "No Default"

    return {
        "prediction": result,
        "approval_probability": float(prob)
    }