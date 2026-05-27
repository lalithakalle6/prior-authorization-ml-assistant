from fastapi import FastAPI, WebSocket
import pandas as pd
from pydantic import BaseModel
from typing import List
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

def encode_single_patient(patient: PatientRequest, feature_names: List[str]) -> pd.DataFrame:
    """Encode patient data into feature vector"""

    # Convert PatientRequest to dict
    patient_dict = patient.dict()

    # Start with an empty feature vector
    encoded = pd.Series(0, index=feature_names, dtype=float)
    
    # Add numeric features directly
    numeric_cols = ['age', 'procedure_cost', 'symptom_duration_weeks', 'severity_score',
                    'weeks_of_conservative_treatment', 'clinical_notes_length',
                    'documentation_completeness_score']
    for col in numeric_cols:
        if col in patient_dict:
            encoded[col] = patient_dict[col]
    
    # Manually set categorical dummy variables
    # Gender
    if patient_dict.get('gender') == 'M':
        encoded['gender_M'] = 1
    
    # Insurance type
    insurance_map = {
        'Medicaid': 'insurance_type_Medicaid',
        'Medicare': 'insurance_type_Medicare',
        'PPO': 'insurance_type_PPO'
    }
    ins_type = patient_dict.get('insurance_type')
    if ins_type in insurance_map:
        encoded[insurance_map[ins_type]] = 1
    
    # Insurance company
    company_map = {
        'Blue Cross': 'insurance_company_Blue Cross',
        'Cigna': 'insurance_company_Cigna',
        'Humana': 'insurance_company_Humana',
        'UnitedHealth': 'insurance_company_UnitedHealth'
    }
    company = patient_dict.get('insurance_company')
    if company in company_map:
        encoded[company_map[company]] = 1
    
    # Diagnosis code
    dx_map = {
        'I10': 'primary_diagnosis_code_I10',
        'M17.11': 'primary_diagnosis_code_M17.11',
        'M25.561': 'primary_diagnosis_code_M25.561',
        'M54.5': 'primary_diagnosis_code_M54.5'
    }
    dx = patient_dict.get('primary_diagnosis_code')
    if dx in dx_map:
        encoded[dx_map[dx]] = 1
    
    # Procedure code
    proc_map = {
        70553: 'procedure_code_70553',
        72148: 'procedure_code_72148',
        73721: 'procedure_code_73721',
        99285: 'procedure_code_99285'
    }
    proc = patient_dict.get('procedure_code')
    if proc in proc_map:
        encoded[proc_map[proc]] = 1
    
    # Provider specialty
    spec_map = {
        'Internal Medicine': 'provider_specialty_Internal Medicine',
        'Neurology': 'provider_specialty_Neurology',
        'Orthopedics': 'provider_specialty_Orthopedics',
        'Primary Care': 'provider_specialty_Primary Care'
    }
    spec = patient_dict.get('provider_specialty')
    if spec in spec_map:
        encoded[spec_map[spec]] = 1
    
    # Boolean features
    if patient_dict.get('prior_conservative_treatment') == True:
        encoded['prior_conservative_treatment_True'] = 1
    if patient_dict.get('prior_imaging') == True:
        encoded['prior_imaging_True'] = 1
    if patient_dict.get('has_objective_findings') == True:
        encoded['has_objective_findings_True'] = 1
    if patient_dict.get('has_red_flags') == True:
        encoded['has_red_flags_True'] = 1
    if patient_dict.get('provider_in_network') == True:
        encoded['provider_in_network_True'] = 1
    
    return pd.DataFrame([encoded])

@app.post("/predict")
def predict_pa_outcome(patient: PatientRequest):
    """
    Predict PA outcome for a patient
    """
    
    X_encoded = encode_single_patient(patient, engine.feature_names)

    result = engine.explain_prediction(X_encoded)

    return result

@app.get("/health")
# check if backend is running
def health():
    return {"status": "ok", "model_loaded": True}

@app.get("/valid-values")
# return valid options for frontend
def valid_values():
    return {
        "insurance_types": ["HMO", "PPO", "Medicare", "Medicaid"],
        "insurance_companies": ["Blue Cross", "Aetna", "UnitedHealth", "Cigna", "Humana"],
        "provider_specialties": ["Primary Care", "Orthopedics", "Neurology", "Internal Medicine", "Emergency Medicine"],
        "primary_diagnosis_codes": ["M54.5", "M25.561", "G43.909", "M17.11", "I10"],
        "procedure_codes": [72148, 73721, 70553, 27447, 99285],
        "genders": ["M", "F"]
    }

@app.websocket("/predict-stream")
# stream predictions as doctor starts typing in each field
async def predict_stream(websocket: WebSocket):
    await websocket.accept()

    try:
        while True:
            data = await websocket.receive_json()

            # Create defaults for all fields
            defaults = {
                "age": 0,
                "gender": "M",
                "insurance_type": "PPO",
                "insurance_company": "Blue Cross",
                "primary_diagnosis_code": "I10",
                "procedure_code": 72148,
                "procedure_cost": 0.0,
                "symptom_duration_weeks": 0,
                "severity_score": 5,
                "prior_conservative_treatment": False,
                "weeks_of_conservative_treatment": 0,
                "prior_imaging": False,
                "clinical_notes_length": 0,
                "has_objective_findings": False,
                "has_red_flags": False,
                "documentation_completeness_score": 0.0,
                "provider_specialty": "Primary Care",
                "provider_in_network": True
            }

            # Merge incoming data with defaults
            merged_data = {**defaults, **data}
            patient_request = PatientRequest(**merged_data)

            result = predict_pa_outcome(patient_request)
            await websocket.send_json(result)

    except Exception as e:
        await websocket.send_json({"error": str(e)})

    finally:
        await websocket.close()













