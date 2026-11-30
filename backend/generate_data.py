
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)

TOTAL_RECORDS = 50_000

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

stage_delay = {
    "Planning": 20,
    "Notification": 40,
    "Objection Review": 70,
    "Compensation": 100,
    "Possession": 130
}

project_adjustments = {
    "Highway": 10,
    "Expressway": 25,
    "Road Expansion": 5,
    "Railway": 30,
    "Industrial Corridor": 35
}



state = rng.choice(states, TOTAL_RECORDS)

district = np.array([
    f"District-{x:02d}"
    for x in rng.integers(1, 11, TOTAL_RECORDS)
])

project_type = rng.choice(project_types, TOTAL_RECORDS)

administrative_stage = rng.choice(
    administrative_stages, TOTAL_RECORDS
)

area_acres = np.round(
    rng.uniform(5, 500, TOTAL_RECORDS), 2
)

affected_villages = rng.integers(
    1, 30, TOTAL_RECORDS
)

objections = rng.poisson(
    15 + affected_villages * 2.5
)

objections = np.minimum(objections, 149)


litigation_cases = rng.poisson(
    2 + objections * 0.12
)

litigation_cases = np.minimum(litigation_cases, 29)

compensation_amount_lakh = np.round(
    rng.uniform(10, 500, TOTAL_RECORDS), 2
)

procedural_delay_days = rng.integers(
    0, 365, TOTAL_RECORDS
)


stage_effect = np.array([
    stage_delay[s] for s in administrative_stage
])

project_effect = np.array([
    project_adjustments[p] for p in project_type
])


compensation_effect = (
    (250 - compensation_amount_lakh) * 0.08
)

delay_days = (
    procedural_delay_days
    + objections * 1.5
    + litigation_cases * 12
    + affected_villages * 4
    + area_acres * 0.08
    + project_effect
    + stage_effect
    + compensation_effect
    + rng.normal(0, 55, TOTAL_RECORDS)
)

delay_days = np.maximum(
    0, np.round(delay_days)
).astype(int)


risk_level = np.select(
    [
        delay_days < 480,
        delay_days < 720
    ],
    [
        "Low",
        "Medium"
    ],
    default="High"
)



df = pd.DataFrame({
    "state": state,
    "district": district,
    "project_type": project_type,
    "area_acres": area_acres,
    "affected_villages": affected_villages,
    "objections": objections,
    "litigation_cases": litigation_cases,
    "administrative_stage": administrative_stage,
    "compensation_amount_lakh": compensation_amount_lakh,
    "procedural_delay_days": procedural_delay_days,
    "delay_days": delay_days,
    "risk_level": risk_level
})


print("\nSimulated risk thresholds:")
print("Low: less than 480 days")
print("Medium: 480 to 719 days")
print("High: 720 days or more")

print("\nRisk distribution:")
print(df["risk_level"].value_counts())

print("\nRisk distribution percentage:")
print(
    (df["risk_level"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nDelay statistics:")
print(
    df.groupby("risk_level", observed=True)["delay_days"]
    .agg(["min", "max", "mean", "count"])
)


output_path = (
    Path(__file__).parent
    / "data"
    / "national_land_acquisition.csv"
)

output_path.parent.mkdir(
    parents=True, exist_ok=True
)

df.to_csv(output_path, index=False)

print("\nSynthetic dataset generated successfully!")
print("Total records:", len(df))
print("Saved to:", output_path)

print("\nSample records:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nDATA GENERATION COMPLETED!")
