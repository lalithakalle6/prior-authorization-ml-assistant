import pandas as pd
df = pd.read_csv('data/synthetic_pa_data.csv')

print("Unique values per column:")
print(f"primary_diagnosis_code: {df['primary_diagnosis_code'].nunique()}")
print(f"primary_diagnosis_desc: {df['primary_diagnosis_desc'].nunique()}")
print(f"procedure_code: {df['procedure_code'].nunique()}")
print(f"procedure_desc: {df['procedure_desc'].nunique()}")
print(f"insurance_company: {df['insurance_company'].nunique()}")