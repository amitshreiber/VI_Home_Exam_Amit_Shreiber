from pathlib import Path

# Paths
DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
PLOTS_DIR = OUTPUT_DIR / "plots"


# Split configuration
TRAIN_PERCENTILE = 0.7  # 70% oldest members for training
EVAL_PERCENTILE = 0.15
PREDICTION_HORIZON_DAYS = 3  # Buffer between observation_end and label period

# Outreach configuration
TOP_N_OUTREACH = 150  # Number of  members to target for outreach



PRIORITY_ICD_CODES = {
    "E11.9": "diabetes_type2",
    "I10": "hypertension",
    "Z71.3": "dietary_counseling",
}

# Content themes from client brief


# Members are routinely engaged with materials on nutrition tips, balanced diet,
# healthy eating, Mediterranean diet, and high fiber meals, alongside guidance
# for weight management and weight loss.
NUTRITION = {
    "nutrition": [
        "nutrition",
        "diet",
        "mediterranean",
        "fiber",
        "balanced",
        "eating",
        "food",
    ]
}
#  Movement-focused journeys promote sustainable physical activity through exercise,
#  aerobic exercise, strength training, cardio, and cardiovascular fitness.
EXERCISE = {
    "exercise": [
        "exercise",
        "aerobic",
        "strength",
        "cardio",
        "fitness",
        "physical",
        "activity",
    ]
}
#  Sleep health is a parallel priority with resources on sleep, sleep hygiene,
#  restorative sleep, and sleep quality, including awareness for sleep apnea.
SLEEP = {"sleep": ["sleep", "restorative", "apnea", "hygiene", "rest"]}
#  Resilience and wellbeing services address stress, stress management, mindfulness,
#  and meditation to support overall wellness, wellbeing, and mental health.
STRESS = {
    "stress": ["stress", "mindfulness", "meditation", "wellness", "wellbeing", "mental"]
}
# emphasize diabetes fundamentals (diabetes, blood glucose, insulin resistance, glycemic control, HbA1c),
DIABETES = {
    "diabetes": ["diabetes", "glucose", "insulin", "glycemic", "hba1c", "blood sugar"]
}
# hypertension control (hypertension, blood pressure), and heart health

HYPERTENSION = {"hypertension": ["hypertension", "blood pressure", "heart"]}

CONTENT_THEMES = {
    **NUTRITION,
    **EXERCISE,
    **SLEEP,
    **STRESS,
    **DIABETES,
    **HYPERTENSION,
}

EXCLUDE_IDENTITY_TARGET = [
    'member_id',
    'churn',
    'outreach',
    'signup_date',
]

EXCLUDE_RAW_TIMESTAMPS = [
    'first_web_visit',
    'last_web_visit',
    'first_app_session',
    'last_app_session',
    'first_diagnosis',
    'last_diagnosis',
]

EXCLUDE_REDUNDANT = [
    'web_tail_recency_days',
    'web_engagement_span_days',
    'app_engagement_span_days',
    'days_since_first_web_visit',
    'days_since_first_app_session',
    'days_since_first_diagnosis',
    'diagnosis_events',
]

FEATURES_TO_EXCLUDE_BEFORE_TRAINING = EXCLUDE_IDENTITY_TARGET + EXCLUDE_RAW_TIMESTAMPS + EXCLUDE_REDUNDANT



#
# # Evaluation metrics
LIFT_K_VALUES = [0.01, 0.03, 0.05, 0.10, 0.15, 0.20]  # Top 1%, 3%, 5%, etc.
#
#Random seed for reproducibility
RANDOM_SEED = 42