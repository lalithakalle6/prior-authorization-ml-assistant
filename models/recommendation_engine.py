import pandas as pd
import numpy as np
import joblib

class PARecommendationEngine:
    """
    Generates recommendations to improve PA approval odds.
    Uses feature importance from trained model to identify gaps.
    """
    
    def __init__(self, model_path='models/pa_model.pkl', features_path='models/feature_names.pkl'):
        """Load the trained model and feature names"""
        self.model = joblib.load(model_path)
        self.feature_names = joblib.load(features_path)
        
        # Get feature importance (coefficients from logistic regression)
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'coefficient': self.model.coef_[0]
        }).sort_values('coefficient', ascending=False)
        
        print("✓ Model and feature importance loaded")
        print(f"✓ Tracking {len(self.feature_names)} features\n")
    
    def predict_with_probability(self, patient_data):
        """
        Predict approval outcome and probability
        
        Args:
            patient_data: DataFrame with encoded features (same format as training)
        
        Returns:
            dict with prediction, probability, and outcome
        """
        # Get probability of approval (class 1)
        approval_prob = self.model.predict_proba(patient_data)[0, 1]
        
        # Apply threshold 0.7 (your chosen threshold)
        prediction = "approved" if approval_prob >= 0.7 else "denied"
        
        return {
            'prediction': prediction,
            'approval_probability': approval_prob,
            'confidence': 'high' if abs(approval_prob - 0.5) > 0.3 else 'medium' if abs(approval_prob - 0.5) > 0.15 else 'low'
        }
    
    def generate_recommendations(self, patient_data, prediction_result):
        """
        Generate actionable recommendations based on feature gaps
        
        Args:
            patient_data: DataFrame with encoded features
            prediction_result: Output from predict_with_probability
        
        Returns:
            List of recommendation dictionaries
        """
        recommendations = []
        prob = prediction_result['approval_probability']
        
        # Get the patient's feature values (first row)
        patient_features = patient_data.iloc[0]
        
        # ========================================================================
        # RULE 1: Prior Conservative Treatment (Biggest Impact)
        # ========================================================================
        if 'prior_conservative_treatment_True' not in patient_features.index or \
        patient_features.get('prior_conservative_treatment_True', 0) == 0:
            recommendations.append({
                'priority': 'high',
                'category': 'step_therapy',
                'issue': 'No prior conservative treatment documented',
                'action': 'Complete 6+ weeks of physical therapy or conservative treatment before requesting authorization',
                'impact': '+25% approval probability',
                'coefficient': 1.176
            })
        
        # ========================================================================
        # RULE 2: Red Flags (High Impact)
        # ========================================================================
        if 'has_red_flags_True' not in patient_features.index or \
        patient_features.get('has_red_flags_True', 0) == 0:
            recommendations.append({
                'priority': 'medium',
                'category': 'clinical_urgency',
                'issue': 'No red flag symptoms documented',
                'action': 'Document any neurological deficits, severe pain, progressive symptoms, or safety concerns',
                'impact': '+15% approval probability',
                'coefficient': 1.154
            })
        
        # ========================================================================
        # RULE 3: Provider Network Status (High Impact)
        # ========================================================================

        if patient_features.get('provider_in_network_True', 0) == 0:
            recommendations.append({
                'priority': 'high',
                'category': 'network',
                'issue': 'Out-of-network provider',
                'action': 'Consider referring to an in-network provider or obtain prior authorization for out-of-network care',
                'impact': '+15% approval probability',
                'coefficient': 0.914
            })
        
        # ========================================================================
        # RULE 4: Documentation Quality (Medium Impact)
        # ========================================================================
        doc_completeness = patient_features.get('documentation_completeness_score', 0)
        if doc_completeness < 0.7:
            recommendations.append({
                'priority': 'medium',
                'category': 'documentation',
                'issue': f'Documentation incomplete ({doc_completeness:.0%} complete)',
                'action': 'Complete all required fields and provide supporting clinical notes',
                'impact': '+10-15% approval probability',
                'coefficient': 0.746
            })
        
        # ========================================================================
        # RULE 5: Clinical Notes Length (Lower Impact)
        # ========================================================================
        notes_length = patient_features.get('clinical_notes_length', 0)
        if notes_length < 150:
            recommendations.append({
                'priority': 'low',
                'category': 'documentation',
                'issue': f'Clinical notes too brief ({int(notes_length)} characters)',
                'action': 'Add detailed clinical findings, objective exam results, and treatment rationale (target 200+ characters)',
                'impact': '+5% approval probability',
                'coefficient': 0.002
            })
        
        # Sort by priority and coefficient
        priority_order = {'high': 0, 'medium': 1, 'low': 2}
        recommendations.sort(key=lambda x: (priority_order[x['priority']], -x['coefficient']))
        
        return recommendations
    
    def explain_prediction(self, patient_data):
        """
        Full explanation: prediction + recommendations
        
        Args:
            patient_data: DataFrame with encoded features
        
        Returns:
            dict with prediction and recommendations
        """
        prediction = self.predict_with_probability(patient_data)
        recommendations = self.generate_recommendations(patient_data, prediction)
        
        return {
            'prediction': prediction['prediction'],
            'approval_probability': prediction['approval_probability'],
            'confidence': prediction['confidence'],
            'recommendations': recommendations
        }


# ============================================================================
# TODO: Test the engine with a sample patient
# ============================================================================
if __name__ == "__main__":
    print("Testing PA Recommendation Engine\n")
    print("="*80)
    
    # Initialize engine
    engine = PARecommendationEngine()
    
    # Load and prepare test data
    df = pd.read_csv('data/synthetic_pa_data.csv')
    
    # Pick a DENIED case to test recommendations
    denied_cases = df[df['pa_outcome'] == 'denied'].head(1)
    
    print("\n" + "="*80)
    print("TEST CASE: Denied Patient")
    print("="*80)
    print(f"Patient ID: {denied_cases.iloc[0]['patient_id']}")
    print(f"Diagnosis: {denied_cases.iloc[0]['primary_diagnosis_desc']}")
    print(f"Procedure: {denied_cases.iloc[0]['procedure_desc']}")
    print(f"Prior Treatment: {denied_cases.iloc[0]['prior_conservative_treatment']}")
    print(f"Red Flags: {denied_cases.iloc[0]['has_red_flags']}")
    print(f"In Network: {denied_cases.iloc[0]['provider_in_network']}")
    
    # Prepare features (same as train_model.py)
    feature_columns = [
        "age", "gender", "insurance_type", "insurance_company", "primary_diagnosis_code",
        "procedure_code", "procedure_cost", "symptom_duration_weeks", "severity_score",
        "prior_conservative_treatment", "weeks_of_conservative_treatment", "prior_imaging",
        "clinical_notes_length", "has_objective_findings", "has_red_flags",
        "documentation_completeness_score", "provider_specialty", "provider_in_network"
    ]

    def encode_single_patient(patient_row, feature_names):
        """
        Manually encode a single patient to match training feature format
        Handles the single-row get_dummies bug
        """
        # Start with an empty feature vector
        encoded = pd.Series(0, index=feature_names, dtype=float)
        
        # Add numeric features directly
        numeric_cols = ['age', 'procedure_cost', 'symptom_duration_weeks', 'severity_score',
                        'weeks_of_conservative_treatment', 'clinical_notes_length',
                        'documentation_completeness_score']
        for col in numeric_cols:
            if col in patient_row.index:
                encoded[col] = patient_row[col]
        
        # Manually set categorical dummy variables
        # Gender
        if patient_row.get('gender') == 'M':
            encoded['gender_M'] = 1
        
        # Insurance type
        insurance_map = {
            'Medicaid': 'insurance_type_Medicaid',
            'Medicare': 'insurance_type_Medicare',
            'PPO': 'insurance_type_PPO'
        }
        ins_type = patient_row.get('insurance_type')
        if ins_type in insurance_map:
            encoded[insurance_map[ins_type]] = 1
        
        # Insurance company
        company_map = {
            'Blue Cross': 'insurance_company_Blue Cross',
            'Cigna': 'insurance_company_Cigna',
            'Humana': 'insurance_company_Humana',
            'UnitedHealth': 'insurance_company_UnitedHealth'
        }
        company = patient_row.get('insurance_company')
        if company in company_map:
            encoded[company_map[company]] = 1
        
        # Diagnosis code
        dx_map = {
            'I10': 'primary_diagnosis_code_I10',
            'M17.11': 'primary_diagnosis_code_M17.11',
            'M25.561': 'primary_diagnosis_code_M25.561',
            'M54.5': 'primary_diagnosis_code_M54.5'
        }
        dx = patient_row.get('primary_diagnosis_code')
        if dx in dx_map:
            encoded[dx_map[dx]] = 1
        
        # Procedure code
        proc_map = {
            70553: 'procedure_code_70553',
            72148: 'procedure_code_72148',
            73721: 'procedure_code_73721',
            99285: 'procedure_code_99285'
        }
        proc = patient_row.get('procedure_code')
        if proc in proc_map:
            encoded[proc_map[proc]] = 1
        
        # Provider specialty
        spec_map = {
            'Internal Medicine': 'provider_specialty_Internal Medicine',
            'Neurology': 'provider_specialty_Neurology',
            'Orthopedics': 'provider_specialty_Orthopedics',
            'Primary Care': 'provider_specialty_Primary Care'
        }
        spec = patient_row.get('provider_specialty')
        if spec in spec_map:
            encoded[spec_map[spec]] = 1
        
        # Boolean features
        if patient_row.get('prior_conservative_treatment') == True:
            encoded['prior_conservative_treatment_True'] = 1
        if patient_row.get('prior_imaging') == True:
            encoded['prior_imaging_True'] = 1
        if patient_row.get('has_objective_findings') == True:
            encoded['has_objective_findings_True'] = 1
        if patient_row.get('has_red_flags') == True:
            encoded['has_red_flags_True'] = 1
        if patient_row.get('provider_in_network') == True:
            encoded['provider_in_network_True'] = 1
        
        return pd.DataFrame([encoded])

    # Use the manual encoding function
    X_encoded = encode_single_patient(denied_cases.iloc[0], engine.feature_names)
    
    # Get explanation
    result = engine.explain_prediction(X_encoded)
    
    print("\n" + "="*80)
    print("PREDICTION RESULT")
    print("="*80)
    print(f"Predicted Outcome: {result['prediction'].upper()}")
    print(f"Approval Probability: {result['approval_probability']:.1%}")
    print(f"Confidence: {result['confidence'].upper()}")
    
    print("\n" + "="*80)
    print("RECOMMENDATIONS TO IMPROVE APPROVAL ODDS")
    print("="*80)
    
    if result['recommendations']:
        for i, rec in enumerate(result['recommendations'], 1):
            print(f"\n{i}. [{rec['priority'].upper()}] {rec['category'].replace('_', ' ').title()}")
            print(f"   Issue: {rec['issue']}")
            print(f"   Action: {rec['action']}")
            print(f"   Impact: {rec['impact']}")
    else:
        print("\n✓ No major issues found. Case looks strong for approval.")