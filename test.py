import pandas as pd

df = pd.read_csv('data/synthetic_pa_data.csv')

print("Dataset Overview:")
print(f"Total records: {len(df)}")
print(f"\nApproval rate: {(df['pa_outcome'] == 'approved').sum() / len(df) * 100:.1f}%")
print(f"Denial rate: {(df['pa_outcome'] == 'denied').sum() / len(df) * 100:.1f}%")

print("\n" + "="*80)
print("APPROVED EXAMPLE:")
print("="*80)
approved = df[df['pa_outcome'] == 'approved'].iloc[0]
print(approved.to_string())

print("\n" + "="*80)
print("DENIED EXAMPLE:")
print("="*80)
denied = df[df['pa_outcome'] == 'denied'].iloc[0]
print(denied.to_string())