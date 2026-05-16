import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Load the data
print("Loading data...")
df = pd.read_csv('../data/synthetic_pa_data.csv')

print(f"Dataset loaded: {df.shape[0]} records, {df.shape[1]} columns")
print(f"Approval rate: {(df['pa_outcome'] == 'approved').sum() / len(df) * 100:.1f}%\n")

# ============================================================================
# TODO 1: SELECT FEATURES
# ============================================================================
# Question: Which columns should we use as features (X)?
# Hint: We want features that are AVAILABLE when the PA request is made
# Exclude: patient_id, approval_probability (that's cheating!), pa_outcome (that's the target), 
#          denial_reason (only known after decision), time_to_decision_days (only known after)

# YOUR CODE HERE:
# Create a list called 'feature_columns' with the column names you want to use
feature_columns = [
    "age",
    "gender",
    "insurance_type",
    "insurance_company",
    "primary_diagnosis_code",  
    "procedure_code",  
    "procedure_cost",
    "symptom_duration_weeks",
    "severity_score",
    "prior_conservative_treatment",
    "weeks_of_conservative_treatment",
    "prior_imaging",
    "clinical_notes_length",
    "has_objective_findings",
    "has_red_flags", 
    "documentation_completeness_score",
    "provider_specialty",
    "provider_in_network"
]

print(f"Selected {len(feature_columns)} features:")
print(feature_columns)
print()

# ============================================================================
# TODO 2: PREPARE X (features) and y (target)
# ============================================================================
# X should be a DataFrame with only the feature columns
# y should be a Series with the target variable (pa_outcome)
# But we need to convert 'approved'/'denied' to 1/0

# YOUR CODE HERE:
X = df[feature_columns]
y = (df['pa_outcome'] == 'approved').astype(int)

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"y distribution:\n{y.value_counts()}\n")

# ============================================================================
# TODO 3: HANDLE CATEGORICAL VARIABLES
# ============================================================================
# Some features are categorical (insurance_type, gender, etc.)
# We need to convert them to numbers
# Hint: Use pd.get_dummies() for one-hot encoding

# Check which columns are categorical
print("Data types:")
print(X.dtypes)
print()


# YOUR CODE HERE:
# Convert categorical columns to dummy variables

categorical_columns = [
    "gender",
    "insurance_type",
    "insurance_company",
    "primary_diagnosis_code",
    "procedure_code",  # Even though it's int, it's really categorical
    "prior_conservative_treatment",
    "prior_imaging",
    "has_objective_findings",
    "has_red_flags",
    "provider_specialty",
    "provider_in_network"
]

X_encoded = pd.get_dummies(X, columns=categorical_columns, drop_first=True)

print(f"After encoding, X shape: {X_encoded.shape}")
print(f"New columns: {X_encoded.columns.tolist()}\n")

# ============================================================================
# TODO 4: TRAIN/TEST SPLIT
# ============================================================================
# Split data into training (80%) and testing (20%) sets
# Use random_state=42 for reproducibility

# YOUR CODE HERE:
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

print(f"Training set: {X_train.shape[0]} records")
print(f"Test set: {X_test.shape[0]} records\n")

# ============================================================================
# TODO 5: TRAIN LOGISTIC REGRESSION MODEL
# ============================================================================
# Create a LogisticRegression model and train it
# Hint: Use max_iter=1000 to ensure convergence

# YOUR CODE HERE:
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Model trained!\n")

# ============================================================================
# TODO 6: MAKE PREDICTIONS
# ============================================================================
# Use the trained model to predict on the test set

# YOUR CODE HERE:
y_pred = model.predict(X_test)

# ============================================================================
# TODO 7: EVALUATE THE MODEL
# ============================================================================
# Calculate accuracy and print classification report

# YOUR CODE HERE:
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.3f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print("\n[[TN, FP],")
print(" [FN, TP]]")
print(f"\nTrue Negatives (denied correctly): {cm[0,0]}")
print(f"False Positives (denied but predicted approved): {cm[0,1]}")
print(f"False Negatives (approved but predicted denied): {cm[1,0]}")
print(f"True Positives (approved correctly): {cm[1,1]}")


# ============================================================================
# THRESHOLD TUNING - Minimizing False Positives
# ============================================================================
print("\n" + "="*80)
print("THRESHOLD TUNING EXPERIMENT")
print("="*80)
print("Goal: Minimize False Positives (predicting approval when it'll be denied)\n")

# Get probability predictions instead of binary 0/1
y_pred_proba = model.predict_proba(X_test)[:, 1]  # Probability of approval (class 1)

# Test different thresholds
thresholds = [0.5, 0.6, 0.7, 0.8]

results = []

for threshold in thresholds:
    # Apply custom threshold
    y_pred_threshold = (y_pred_proba >= threshold).astype(int)
    
    # Calculate metrics
    cm = confusion_matrix(y_test, y_pred_threshold)
    accuracy = accuracy_score(y_test, y_pred_threshold)
    
    tn, fp, fn, tp = cm.ravel()
    
    # Calculate rates
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Negative Rate
    
    results.append({
        'threshold': threshold,
        'accuracy': accuracy,
        'fp': fp,
        'fn': fn,
        'fpr': fpr,
        'fnr': fnr
    })
    
    print(f"Threshold: {threshold}")
    print(f"  Accuracy: {accuracy:.1%}")
    print(f"  False Positives: {fp} (predicted approved, actually denied) - {fpr:.1%}")
    print(f"  False Negatives: {fn} (predicted denied, actually approved) - {fnr:.1%}")
    print(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print()

# Create summary
print("="*80)
print("SUMMARY: How threshold affects errors")
print("="*80)
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# ============================================================================
# TODO 8: FEATURE IMPORTANCE
# ============================================================================
# Logistic Regression coefficients tell us feature importance
# Positive coefficient = increases approval probability
# Negative coefficient = decreases approval probability

# Get feature importance
feature_importance = pd.DataFrame({
    'feature': X_encoded.columns,
    'coefficient': model.coef_[0]
}).sort_values('coefficient', ascending=False)

print("\n" + "="*80)
print("TOP 10 FEATURES INCREASING APPROVAL:")
print("="*80)
print(feature_importance.head(10))

print("\n" + "="*80)
print("TOP 10 FEATURES DECREASING APPROVAL:")
print("="*80)
print(feature_importance.tail(10))

# ============================================================================
# SAVE THE MODEL
# ============================================================================
print("\nSaving model...")
joblib.dump(model, 'pa_model.pkl')  # Already in models/ folder
joblib.dump(X_encoded.columns.tolist(), 'feature_names.pkl')
print("✓ Model saved to models/pa_model.pkl")
print("✓ Feature names saved to models/feature_names.pkl")
