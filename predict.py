# import joblib
# import pandas as pd
# from pathlib import Path

# # Load the trained model
# model = joblib.load("fake_review_svm.joblib")

# # Input and output CSV files
# INPUT_FILE = "flipkart_reviews.csv"
# OUTPUT_FILE = "review_predictions.csv"

# # Load the reviews
# df = pd.read_csv(INPUT_FILE)

# # Check required columns
# required_columns = ["text", "rating"]
# missing_columns = [
#     col for col in required_columns if col not in df.columns
# ]

# if missing_columns:
#     raise ValueError(f"Missing required columns: {missing_columns}")

# # Prepare data in the format used during training
# input_data = pd.DataFrame({
#     "review_text": df["text"].fillna("").astype(str),
#     "rating": pd.to_numeric(df["rating"], errors="coerce")
# })

# # Handle missing or in values
# valid = (
#     input_data["review_text"].str.strip().ne("")
#     & input_data["rating"].between(1, 5)
# )

# # Initialize result columns
# df["prediction"] = "Not evaluated"
# df["confidence_OR"] = None
# df["confidence_CG"] = None

# if valid.any():
#     valid_data = input_data.loc[valid]

#     # Predict review labels
#     predictions = model.predict(valid_data)

#     # Get probabilities for each class
#     probabilities = model.predict_proba(valid_data)
#     classes = list(model.classes_)

#     # Find probability columns by class label
#     og_index = classes.index(0)
#     cg_index = classes.index(1)

#     # Add decisions to the original CSV
#     df.loc[valid, "prediction"] = [
#         "CG (Fake)" if p == 1 else "OR (Genuine)"
#         for p in predictions
#     ]

#     df.loc[valid, "confidence_OR"] = (
#         probabilities[:, og_index] * 100
#     ).round(2)

#     df.loc[valid, "confidence_CG"] = (
#         probabilities[:, cg_index] * 100
#     ).round(2)

# # Save all original columns plus the predictions
# df.to_csv(OUTPUT_FILE, index=False)

# # Print summary
# print("\nReview detection completed!")
# print(f"Total reviews: {len(df)}")
# print(f"Evaluated reviews: {valid.sum()}")
# print(f"Skipped reviews: {(~valid).sum()}")
# print("\nPrediction summary:")
# print(df["prediction"].value_counts().to_string())
# print(f"\nResults saved to: {Path(OUTPUT_FILE).resolve()}")





# import joblib
# import pandas as pd
# import numpy as np
# from pathlib import Path

# # ==============================
# # PROJECT PATHS
# # ==============================

# BASE_DIR = Path(__file__).resolve().parent

# MODEL_FILE = BASE_DIR / "fake_review_svm.joblib"
# INPUT_FILE = BASE_DIR / "flipkart_reviews.csv"
# OUTPUT_FILE = BASE_DIR / "review_predictions.csv"


# # ==============================
# # LOAD MODEL
# # ==============================

# model = joblib.load(MODEL_FILE)

# print("Model loaded successfully")
# print("Model classes:", model.classes_)


# # ==============================
# # LOAD REVIEWS
# # ==============================

# df = pd.read_csv(INPUT_FILE)

# required_columns = ["text", "rating"]

# missing_columns = [
#     col for col in required_columns
#     if col not in df.columns
# ]

# if missing_columns:
#     raise ValueError(
#         f"Missing required columns: {missing_columns}"
#     )


# # ==============================
# # PREPARE INPUT DATA
# # ==============================

# input_data = pd.DataFrame({
#     "review_text": df["text"].fillna("").astype(str),
#     "rating": pd.to_numeric(
#         df["rating"], errors="coerce"
#     )
# })

# valid = (
#     input_data["review_text"].str.strip().ne("")
#     & input_data["rating"].between(1, 5)
# )

# # Initialize output columns
# df["prediction"] = "Not evaluated"
# df["confidence_OR"] = np.nan
# df["confidence_CG"] = np.nan


# # ==============================
# # PREDICTION
# # ==============================



# # if valid.any():

# #     valid_data = input_data.loc[valid]

# # # Model accepts text only
# #     valid_text = valid_data["review_text"].tolist()

# #     predictions = model.predict(valid_text)
# #     scores = model.decision_function(valid_text)

# #     # Predict review labels
# #     predictions = model.predict(valid_data)

# #     print("Input shape:", valid_data.shape)
# #     print("Prediction type:", type(predictions))
# #     print("Prediction shape:", np.asarray(predictions).shape)
# #     print("Prediction output:", predictions)
# #     print("Model classes:", model.classes_)
# #     # Get SVM decision scores
# #     scores = model.decision_function(valid_data)

# #     # Get model classes
# #     classes = list(model.classes_)

# #     if "CG" not in classes or "OR" not in classes:
# #         raise ValueError(
# #             f"Unexpected model classes: {classes}. "
# #             "Expected CG and OR."
# #         )

# #     # LinearSVC decision_function:
# #     # Positive scores point toward classes_[1]
# #     positive_class = classes[1]

# #     # Convert decision scores into sigmoid-based estimates
# #     estimates = 1 / (1 + np.exp(-scores))

# #     # Map estimates to the correct classes
# #     if positive_class == "OR":
# #         confidence_OR = estimates
# #         confidence_CG = 1 - estimates
# #     else:
# #         confidence_CG = estimates
# #         confidence_OR = 1 - estimates

# #     # Prepare predictions with original CSV indices
# #     prediction_labels = pd.Series(
# #         [
# #             "CG (Fake)" if p == "CG"
# #             else "OR (Genuine)"
# #             for p in predictions
# #         ],
# #         index=df.index[valid]
# #     )

# #     # Assign predictions
# #     df.loc[valid, "prediction"] = prediction_labels

# #     # Assign confidence estimates
# #     df.loc[valid, "confidence_OR"] = pd.Series(
# #         (confidence_OR * 100).round(2),
# #         index=df.index[valid]
# #     )

# #     df.loc[valid, "confidence_CG"] = pd.Series(
# #         (confidence_CG * 100).round(2),
# #         index=df.index[valid]
# #     )

# valid_data = input_data.loc[valid]

# # Pass text only to TF-IDF Pipeline
# valid_text = valid_data["review_text"].tolist()

# predictions = model.predict(valid_text)

# print("Reviews:", len(valid_text))
# print("Predictions shape:", np.asarray(predictions).shape)
# print("Predictions:", predictions)

# scores = model.decision_function(valid_text)

# print("Decision scores shape:", np.asarray(scores).shape)

# # ==============================
# # SAVE RESULTS
# # ==============================

# df.to_csv(OUTPUT_FILE, index=False)


# # ==============================
# # SUMMARY
# # ==============================

# print("\nReview detection completed!")

# print(f"Total reviews: {len(df)}")
# print(f"Evaluated reviews: {valid.sum()}")
# print(f"Skipped reviews: {(~valid).sum()}")

# print("\nPrediction summary:")

# print(
#     df["prediction"]
#     .value_counts()
#     .to_string()
# )

# print(
#     f"\nResults saved to: "
#     f"{OUTPUT_FILE.resolve()}"
# )



import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# ==============================
# PROJECT PATHS
# ==============================

BASE_DIR = Path(__file__).resolve().parent

MODEL_FILE = BASE_DIR / "fake_review_svm.joblib"
INPUT_FILE = BASE_DIR / "flipkart_reviews.csv"
OUTPUT_FILE = BASE_DIR / "review_predictions.csv"


# ==============================
# LOAD MODEL
# ==============================

model = joblib.load(MODEL_FILE)

print("Model loaded successfully")
print("Model classes:", model.classes_)


# ==============================
# LOAD REVIEWS
# ==============================

df = pd.read_csv(INPUT_FILE)

required_columns = ["text", "rating"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ==============================
# PREPARE INPUT DATA
# ==============================

input_data = pd.DataFrame({
    "review_text": df["text"].fillna("").astype(str),
    "rating": pd.to_numeric(
        df["rating"], errors="coerce"
    )
})

valid = (
    input_data["review_text"].str.strip().ne("")
    & input_data["rating"].between(1, 5)
)

# Initialize output columns
df["prediction"] = "Not evaluated"
df["confidence_OR"] = np.nan
df["confidence_CG"] = np.nan


# ==============================
# PREDICTION
# ==============================

if valid.any():

    valid_data = input_data.loc[valid]

    # Model uses TF-IDF text only
    valid_text = valid_data["review_text"].tolist()

    # Predict review labels
    predictions = model.predict(valid_text)

    # Get SVM decision scores
    scores = model.decision_function(valid_text)

    # Ensure one prediction per review
    predictions = np.asarray(predictions)
    scores = np.asarray(scores)

    if len(predictions) != len(valid_data):
        raise ValueError(
            f"Prediction count mismatch: "
            f"{len(predictions)} predictions for "
            f"{len(valid_data)} reviews"
        )

    if len(scores) != len(valid_data):
        raise ValueError(
            f"Score count mismatch: "
            f"{len(scores)} scores for "
            f"{len(valid_data)} reviews"
        )

    # Get actual model classes
    classes = list(model.classes_)

    if "CG" not in classes or "OR" not in classes:
        raise ValueError(
            f"Unexpected model classes: {classes}"
        )

    # LinearSVC decision scores are positive
    # toward classes_[1]
    positive_class = classes[1]

    # Convert scores to sigmoid-based estimates
    estimates = 1 / (1 + np.exp(-scores))

    if positive_class == "OR":
        confidence_OR = estimates
        confidence_CG = 1 - estimates
    else:
        confidence_CG = estimates
        confidence_OR = 1 - estimates

    # Convert predictions into readable labels
    prediction_labels = np.where(
        predictions == "CG",
        "CG (Fake)",
        "OR (Genuine)"
    )

    # Get original CSV row positions
    valid_positions = np.flatnonzero(
        valid.to_numpy()
    )

    # Assign results by position to avoid
    # Pandas index alignment problems
    df.iloc[
        valid_positions,
        df.columns.get_loc("prediction")
    ] = prediction_labels

    df.iloc[
        valid_positions,
        df.columns.get_loc("confidence_OR")
    ] = (confidence_OR * 100).round(2)

    df.iloc[
        valid_positions,
        df.columns.get_loc("confidence_CG")
    ] = (confidence_CG * 100).round(2)


# ==============================
# SAVE RESULTS
# ==============================

df.to_csv(OUTPUT_FILE, index=False)


# ==============================
# SUMMARY
# ==============================

print("\nReview detection completed!")

print(f"Total reviews: {len(df)}")
print(f"Evaluated reviews: {valid.sum()}")
print(f"Skipped reviews: {(~valid).sum()}")

print("\nPrediction summary:")

print(
    df["prediction"]
    .value_counts()
    .to_string()
)

print("\nConfidence preview:")

print(
    df[
        [
            "text",
            "prediction",
            "confidence_OR",
            "confidence_CG"
        ]
    ].head(10).to_string(index=False)
)

print(
    f"\nResults saved to: "
    f"{OUTPUT_FILE.resolve()}"
)

