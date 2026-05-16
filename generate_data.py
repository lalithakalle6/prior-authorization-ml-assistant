import pandas as pd
import numpy as np
import random

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

# Configuration
NUM_RECORDS = 5000

# Insurance companies
INSURANCE_COMPANIES = ["Blue Cross", "Aetna", "UnitedHealth", "Cigna", "Humana"]
INSURANCE_TYPES = ["HMO", "PPO", "Medicare", "Medicaid"]

# Common procedures requiring PA (simplified)
PROCEDURES = [
    {"code": "72148", "desc": "MRI Lumbar Spine", "cost": 2500},
    {"code": "73721", "desc": "MRI Knee", "cost": 2200},
    {"code": "70553", "desc": "MRI Brain", "cost": 3000},
    {"code": "27447", "desc": "Total Knee Replacement", "cost": 35000},
    {"code": "99285", "desc": "Emergency Visit High", "cost": 800},
]

# Common diagnoses
DIAGNOSES = [
    {"code": "M54.5", "desc": "Low back pain"},
    {"code": "M25.561", "desc": "Pain in right knee"},
    {"code": "G43.909", "desc": "Migraine"},
    {"code": "M17.11", "desc": "Osteoarthritis of knee"},
    {"code": "I10", "desc": "Hypertension"},
]

# Provider specialties
SPECIALTIES = ["Primary Care", "Orthopedics", "Neurology", "Internal Medicine", "Emergency Medicine"]

def generate_patient_data(num_records):
    """Generate base patient information"""
    patients = []
    
    for i in range(num_records):
        patient = {
            "patient_id": f"P{i:05d}",
            "age": np.random.randint(18, 85),
            "gender": random.choice(["M", "F"]),
            "insurance_type": random.choice(INSURANCE_TYPES),
            "insurance_company": random.choice(INSURANCE_COMPANIES),
        }
        patients.append(patient)
    
    return patients

def add_clinical_info(patients):
    """Add diagnosis and procedure information to each patient"""
    for patient in patients:
        # Randomly select diagnosis and procedure
        diagnosis = random.choice(DIAGNOSES)
        procedure = random.choice(PROCEDURES)
        
        patient["primary_diagnosis_code"] = diagnosis["code"]
        patient["primary_diagnosis_desc"] = diagnosis["desc"]
        patient["procedure_code"] = procedure["code"]
        patient["procedure_desc"] = procedure["desc"]
        patient["procedure_cost"] = procedure["cost"]
        
        # Symptom characteristics
        patient["symptom_duration_weeks"] = np.random.randint(1, 52)
        patient["severity_score"] = np.random.randint(1, 11)
    
    return patients

def add_treatment_and_documentation(patients):
    """Add prior treatment history and documentation quality"""
    for patient in patients:
        # Prior conservative treatment (50% chance)
        patient["prior_conservative_treatment"] = random.choice([True, False])
        
        # If they had prior treatment, they did it for some duration
        if patient["prior_conservative_treatment"]:
            patient["weeks_of_conservative_treatment"] = np.random.randint(2, 12)
        else:
            patient["weeks_of_conservative_treatment"] = 0
        
        # Prior imaging (30% chance)
        patient["prior_imaging"] = random.choice([True, False, False, False])
        
        # Documentation quality
        # Let's say notes can be 20-500 characters
        patient["clinical_notes_length"] = np.random.randint(20, 500)
        
        # Has objective findings documented (60% chance)
        patient["has_objective_findings"] = random.choice([True, True, False, False, False])
        
        # Red flag symptoms (20% chance - should be rarer)
        patient["has_red_flags"] = random.choice([True, False, False, False, False])
        
        # Documentation completeness (0.3 to 1.0)
        patient["documentation_completeness_score"] = round(random.uniform(0.3, 1.0), 2)
        
        # Provider info
        patient["provider_specialty"] = random.choice(SPECIALTIES)
        patient["provider_in_network"] = random.choice([True, True, True, False])  # 75% in-network
    
    return patients

def calculate_approval_probability(patient):
    """
    Calculate probability of PA approval based on simple rules.
    This simulates real-world patterns that the ML model will learn.
    """
    # Start with baseline 50%
    prob = 0.5
    
    # Factor 1: Prior Conservative Treatment (STRONGEST)
    if patient["prior_conservative_treatment"] and patient["weeks_of_conservative_treatment"] >= 6:
        prob += 0.25  # Big boost
    elif not patient["prior_conservative_treatment"]:
        prob -= 0.25  # Big penalty
    
    # Factor 2: Documentation Quality
    if patient["clinical_notes_length"] > 200 and patient["documentation_completeness_score"] > 0.8:
        prob += 0.15  # Good documentation
    elif patient["clinical_notes_length"] < 100 or patient["documentation_completeness_score"] < 0.5:
        prob -= 0.15  # Poor documentation
    
    # Factor 3: Red Flags (safety concern)
    if patient["has_red_flags"]:
        prob += 0.15
    
    # Factor 4: Insurance Type
    if patient["insurance_type"] == "HMO":
        prob -= 0.10  # Stricter
    elif patient["insurance_type"] == "Medicare":
        prob += 0.10  # More lenient
    
    # Factor 5: High cost procedures get more scrutiny
    if patient["procedure_cost"] > 10000:
        prob -= 0.10
    
    # Factor 6: Provider in-network
    if not patient["provider_in_network"]:
        prob -= 0.15
    
    # Keep probability between 0 and 1
    prob = max(0.0, min(1.0, prob))
    
    return prob

def assign_outcomes(patients):
    """Determine PA outcome based on approval probability"""
    for patient in patients:
        prob = calculate_approval_probability(patient)
        
        # Store the probability (useful for debugging)
        patient["approval_probability"] = round(prob, 3)
        
        # Randomly determine outcome based on probability
        if random.random() < prob:
            patient["pa_outcome"] = "approved"
            patient["denial_reason"] = None
        else:
            patient["pa_outcome"] = "denied"
            # Simple denial reason logic
            if not patient["prior_conservative_treatment"]:
                patient["denial_reason"] = "Step therapy not completed"
            elif patient["documentation_completeness_score"] < 0.5:
                patient["denial_reason"] = "Insufficient documentation"
            elif not patient["provider_in_network"]:
                patient["denial_reason"] = "Out of network provider"
            else:
                patient["denial_reason"] = "Medical necessity not established"
        
        # Decision time (2-10 days)
        patient["time_to_decision_days"] = np.random.randint(2, 11)
    
    return patients

def generate_synthetic_data(num_records=5000, output_file="data/synthetic_pa_data.csv"):
    """Main function to generate complete synthetic dataset"""

    # Create data directory if it doesn't exist
    import os
    os.makedirs("data", exist_ok=True)
    
    print(f"Generating {num_records} synthetic PA records...")
    
    # Generate data step by step
    patients = generate_patient_data(num_records)
    patients = add_clinical_info(patients)
    patients = add_treatment_and_documentation(patients)
    patients = assign_outcomes(patients)
    
    # Convert to DataFrame
    df = pd.DataFrame(patients)
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    
    print(f"✓ Data saved to {output_file}")
    print(f"✓ Approval rate: {(df['pa_outcome'] == 'approved').sum() / len(df) * 100:.1f}%")
    print(f"✓ Denial rate: {(df['pa_outcome'] == 'denied').sum() / len(df) * 100:.1f}%")
    
    return df

# Run it!
if __name__ == "__main__":
    df = generate_synthetic_data(num_records=5000)
    print("\nFirst few records:")
    print(df.head())
    print("\nDataset shape:", df.shape)
    print("\nColumns:", df.columns.tolist())