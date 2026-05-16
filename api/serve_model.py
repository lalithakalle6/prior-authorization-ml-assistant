from fastapi import FastAPI, WebSocket
import sys
import os

# Add parent directory to path so we can import from models/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.recommendation_engine import PARecommendationEngine

# Create the FastAPI app
app = FastAPI(title="PA Prediction API")

# TODO: Load the recommendation engine here
# Think: When should you load the model - once at startup or every request?
engine = PARecommendationEngine(
    model_path='models/pa_model.pkl',
    features_path='models/feature_names.pkl'
)

from pydantic import BaseModel

class PatientRequest(BaseModel):
    """Data that doctors send to the API"""
    # TODO: Add all the fields here
    # Hint: Look at what features your model needs
    age: int
    gender: str
    insurance_type: str
    insurance_company: str
    primary_diagnosis_code: str
    procedure_code: int
    procedure_cost: float
    symptom_duration_weeks: int
    severity_score: int
    prior_conservative_treatment: bool
    weeks_of_conservative_treatment: int
    prior_imaging: bool
    clinical_notes_length: int
    has_objective_findings: bool
    has_red_flags: bool
    documentation_completeness_score: float
    provider_specialty: str
    provider_in_network: bool

@app.post("/predict")
def predict_pa_outcome(patient: PatientRequest):
    """
    Predict PA outcome for a patient
    """
    # TODO: 
    # 1. Encode the patient data
    # 2. Call engine.explain_prediction()
    # 3. Return the result
    
    pass  # Replace this with your code





