
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducible synthetic data
np.random.seed(42)

states = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar",
    "Chhattisgarh", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala",
    "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya",
    "Mizoram", "Nagaland", "Odisha", "Punjab",
    "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana",
    "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
    "Andaman and Nicobar Islands", "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi", "Jammu and Kashmir", "Ladakh",
    "Lakshadweep", "Puducherry"
]

project_types = [
    "Highway",
    "Expressway",
    "Road Expansion",
    "Railway",
    "Industrial Corridor"
]

administrative_stages = [
    "Planning",
    "Notification",
    "Objection Review",
    "Compensation",
    "Possession"
]

records = []

for i in range(5000):

    state = np.random.choice(states)

    # Synthetic district identifier, not an official district name
    district = f"District-{np.random.randint(1, 11):02d}"

    project_type = np.random.choice(project_types)

    area_acres = round(np.random.uniform(5, 500), 2)

    affected_villages = np.random.randint(1, 30)

    objections = np.random.randint(0, 150)

    litigation_cases = np.random.randint(0, 30)

    administrative_stage = np.random.choice(administrative_stages)

    compensation_amount = round(
        np.random.uniform(10, 500), 2
    )  # Simulated amount in lakh rupees

    procedural_delay = np.random.randint(0, 365)

    # Simulated delay pattern
    delay_days = (
        procedural_delay
        + objections * 1.5
        + litigation_cases * 12
        + affected_villages * 4
        + area_acres * 0.08
        + np.random.normal(0, 30)
    )

    # Stage-based simulation adjustment
    stage_delay = {
        "Planning": 20,
        "Notification": 40,
        "Objection Review": 70,
        "Compensation": 100,
        "Possession": 130
    }

    delay_days += stage_delay[administrative_stage]

    delay_days = max(0, int(delay_days))

    records.append({
        "state": state,
        "district": district,
        "project_type": project_type,
        "area_acres": area_acres,
        "affected_villages": affected_villages,
        "objections": objections,
        "litigation_cases": litigation_cases,
        "administrative_stage": administrative_stage,
        "compensation_amount_lakh": compensation_amount,
        "procedural_delay_days": procedural_delay,
        "delay_days": delay_days,

    })

df = pd.DataFrame(records)
df["risk_level"] = pd.qcut(
    df["delay_days"].rank(method="first"),
    q=3,
    labels=["Low", "Medium", "High"]
)

print("\nRisk thresholds (simulated delay days):")
print(df.groupby("risk_level", observed=True)["delay_days"].agg(["min", "max", "count"]))

output_path = Path(__file__).parent / "data" / "national_land_acquisition.csv"

df.to_csv(output_path, index=False)

print("Synthetic dataset generated successfully!")
print(f"Total records: {len(df)}")
print(f"Saved to: {output_path}")

print("\nRisk distribution:")
print(df["risk_level"].value_counts())

print("\nSample records:")
print(df.head())
