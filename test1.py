import pandas as pd

df = pd.read_csv('data/synthetic_pa_data.csv')

print("Pattern Check - Does prior treatment matter?")
print(df.groupby('prior_conservative_treatment')['pa_outcome'].value_counts(normalize=True).unstack())

print("\nPattern Check - Does insurance type matter?")
print(df.groupby('insurance_type')['pa_outcome'].value_counts(normalize=True).unstack())

print("\nPattern Check - Do red flags matter?")
print(df.groupby('has_red_flags')['pa_outcome'].value_counts(normalize=True).unstack())