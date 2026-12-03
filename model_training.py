import pandas as pd
import joblib
import time

from sklearn.model_selection import train_test_split

from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================================
# CONFIGURATION
# =====================================================

DATASET_FILE = "ml_dataset.csv"

DURATION_MODEL_FILE = "best_model.pkl"

TRAFFIC_MODEL_FILE = "traffic_model.pkl"

SAMPLE_SIZE = 200_000

RANDOM_STATE = 42


# =====================================================
# LOAD DATA
# =====================================================

print("\n" + "=" * 70)
print("             TAXI ROUTE ML MODEL TRAINING")
print("=" * 70)

print("\nLoading dataset...", flush=True)

df = pd.read_csv(
    DATASET_FILE
)

print(
    "Original dataset:",
    df.shape,
    flush=True
)


# =====================================================
# SAMPLE DATA
# =====================================================

sample_size = min(
    SAMPLE_SIZE,
    len(df)
)

df = df.sample(
    n=sample_size,
    random_state=RANDOM_STATE
).reset_index(drop=True)


print(
    "Sampled dataset:",
    df.shape,
    flush=True
)


# =====================================================
# REMOVE ID COLUMN
# =====================================================

if "c_id" in df.columns:

    df = df.drop(
        columns=["c_id"]
    )

    print(
        "Removed c_id identifier."
    )


# =====================================================
# REMOVE MISSING VALUES
# =====================================================

before = len(df)

df = df.dropna().reset_index(
    drop=True
)

after = len(df)

print(
    f"Removed {before - after} rows "
    "with missing values."
)


# =====================================================
# CHECK REQUIRED COLUMNS
# =====================================================

required_columns = [
    "duration_sec",
    "traffic",
    "hour",
    "day"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Required column '{column}' "
            "not found in dataset."
        )


# =====================================================
# DISPLAY DATASET
# =====================================================

print("\nDataset columns:")

for column in df.columns:

    print(
        "  -",
        column
    )


# =====================================================
# =====================================================
# PART 1
# DURATION / TRAVEL-TIME MODEL
# =====================================================
# =====================================================

print("\n\n")
print("=" * 70)
print("              PART 1: TRAVEL-TIME MODEL")
print("=" * 70)


# =====================================================
# FEATURES AND TARGET
# =====================================================

TARGET_DURATION = "duration_sec"


X_duration = df.drop(
    columns=[
        TARGET_DURATION
    ]
)

y_duration = df[
    TARGET_DURATION
]


print("\nDuration model features:")

for column in X_duration.columns:

    print(
        "  -",
        column
    )


print(
    "\nTarget:",
    TARGET_DURATION
)


# =====================================================
# TRAIN / TEST SPLIT
# =====================================================

X_train_duration, X_test_duration, \
y_train_duration, y_test_duration = train_test_split(

    X_duration,

    y_duration,

    test_size=0.20,

    random_state=RANDOM_STATE
)


print("\n" + "=" * 70)
print("              DURATION MODEL DATA SPLIT")
print("=" * 70)

print(
    f"Training samples : "
    f"{len(X_train_duration):,}"
)

print(
    f"Testing samples  : "
    f"{len(X_test_duration):,}"
)


# =====================================================
# DURATION MODELS
# =====================================================

duration_models = {

    "Random Forest":
        RandomForestRegressor(

            n_estimators=100,

            max_depth=20,

            min_samples_leaf=2,

            random_state=RANDOM_STATE,

            n_jobs=-1
        ),


    "Histogram Gradient Boosting":
        HistGradientBoostingRegressor(

            max_iter=150,

            learning_rate=0.05,

            max_leaf_nodes=31,

            l2_regularization=1.0,

            random_state=RANDOM_STATE
        )
}


# =====================================================
# TRAIN DURATION MODELS
# =====================================================

duration_results = []

trained_duration_models = {}


for name, model in duration_models.items():

    print("\n")
    print("=" * 70)
    print(
        "TRAINING DURATION MODEL:",
        name.upper()
    )
    print("=" * 70)


    # -------------------------------------------------
    # TRAIN
    # -------------------------------------------------

    print(
        "Training...",
        flush=True
    )

    start_time = time.time()

    model.fit(
        X_train_duration,
        y_train_duration
    )

    training_time = (
        time.time() - start_time
    )


    print(
        f"Training completed in "
        f"{training_time:.2f} seconds.",
        flush=True
    )


    # -------------------------------------------------
    # PREDICT
    # -------------------------------------------------

    print(
        "Predicting...",
        flush=True
    )

    prediction_start = time.time()

    predictions = model.predict(
        X_test_duration
    )

    prediction_time = (
        time.time() - prediction_start
    )


    # -------------------------------------------------
    # METRICS
    # -------------------------------------------------

    mae = mean_absolute_error(
        y_test_duration,
        predictions
    )


    rmse = mean_squared_error(
        y_test_duration,
        predictions
    ) ** 0.5


    r2 = r2_score(
        y_test_duration,
        predictions
    )


    # -------------------------------------------------
    # STORE
    # -------------------------------------------------

    duration_results.append({

        "Model":
            name,

        "MAE_sec":
            mae,

        "RMSE_sec":
            rmse,

        "R2":
            r2,

        "Training_Time_sec":
            training_time,

        "Prediction_Time_sec":
            prediction_time
    })


    trained_duration_models[
        name
    ] = model


    # -------------------------------------------------
    # PRINT
    # -------------------------------------------------

    print("\nRESULTS")

    print(
        f"MAE  : "
        f"{mae:.2f} seconds"
    )

    print(
        f"RMSE : "
        f"{rmse:.2f} seconds"
    )

    print(
        f"R²   : "
        f"{r2:.4f}"
    )

    print(
        f"Training time   : "
        f"{training_time:.2f} sec"
    )

    print(
        f"Prediction time : "
        f"{prediction_time:.2f} sec"
    )


# =====================================================
# DURATION MODEL COMPARISON
# =====================================================

duration_comparison = pd.DataFrame(
    duration_results
)


duration_comparison = (
    duration_comparison
    .sort_values(
        by="RMSE_sec",
        ascending=True
    )
    .reset_index(
        drop=True
    )
)


print("\n")
print("=" * 80)
print("                  TRAVEL-TIME MODEL COMPARISON")
print("=" * 80)


print(
    duration_comparison.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


# =====================================================
# SELECT BEST DURATION MODEL
# =====================================================

best_duration_name = (
    duration_comparison.iloc[0]["Model"]
)


best_duration_model = (
    trained_duration_models[
        best_duration_name
    ]
)


best_duration_result = (
    duration_comparison.iloc[0]
)


print("\n")
print("=" * 70)
print("                    BEST TRAVEL-TIME MODEL")
print("=" * 70)


print(
    f"Model : "
    f"{best_duration_name}"
)


print(
    f"MAE   : "
    f"{best_duration_result['MAE_sec']:.2f} seconds"
)


print(
    f"RMSE  : "
    f"{best_duration_result['RMSE_sec']:.2f} seconds"
)


print(
    f"R²    : "
    f"{best_duration_result['R2']:.4f}"
)


# =====================================================
# SAVE BEST DURATION MODEL
# =====================================================

joblib.dump(
    best_duration_model,
    DURATION_MODEL_FILE
)


print(
    f"\nBest travel-time model saved as: "
    f"{DURATION_MODEL_FILE}"
)


# =====================================================
# SAVE DURATION COMPARISON
# =====================================================

duration_comparison.to_csv(
    "model_comparison.csv",
    index=False
)


print(
    "Saved: model_comparison.csv"
)


# =====================================================
# DURATION FEATURE IMPORTANCE
# =====================================================

if hasattr(
    best_duration_model,
    "feature_importances_"
):

    duration_importance = pd.DataFrame({

        "Feature":
            X_duration.columns,

        "Importance":
            best_duration_model
            .feature_importances_
    })


    duration_importance = (
        duration_importance
        .sort_values(
            by="Importance",
            ascending=False
        )
    )


    print("\n")
    print("=" * 70)
    print("                TRAVEL-TIME FEATURE IMPORTANCE")
    print("=" * 70)


    print(
        duration_importance.to_string(
            index=False
        )
    )


    duration_importance.to_csv(
        "feature_importance.csv",
        index=False
    )


    print(
        "\nSaved: feature_importance.csv"
    )


# =====================================================
# =====================================================
# PART 2
# TRAFFIC PREDICTION MODEL
# =====================================================
# =====================================================

print("\n\n")
print("=" * 70)
print("                PART 2: TRAFFIC MODEL")
print("=" * 70)


# =====================================================
# TRAFFIC TARGET
# =====================================================

TARGET_TRAFFIC = "traffic"


# =====================================================
# CREATE TRAFFIC FEATURES
# =====================================================
#
# IMPORTANT:
#
# traffic itself must NOT be included as a feature.
#
# We want:
#
# hour + day + road type
#          ↓
#    predicted traffic
#
# =====================================================

X_traffic = df.drop(
    columns=[
        "traffic",
        "duration_sec"
    ]
)


y_traffic = df[
    TARGET_TRAFFIC
]


print("\nTraffic model features:")

for column in X_traffic.columns:

    print(
        "  -",
        column
    )


print(
    "\nTarget:",
    TARGET_TRAFFIC
)


# =====================================================
# TRAIN / TEST SPLIT
# =====================================================

X_train_traffic, X_test_traffic, \
y_train_traffic, y_test_traffic = train_test_split(

    X_traffic,

    y_traffic,

    test_size=0.20,

    random_state=RANDOM_STATE
)


print("\n" + "=" * 70)
print("                TRAFFIC MODEL DATA SPLIT")
print("=" * 70)


print(
    f"Training samples : "
    f"{len(X_train_traffic):,}"
)


print(
    f"Testing samples  : "
    f"{len(X_test_traffic):,}"
)


# =====================================================
# TRAFFIC MODELS
# =====================================================

traffic_models = {

    "Random Forest":
        RandomForestRegressor(

            n_estimators=100,

            max_depth=20,

            min_samples_leaf=2,

            random_state=RANDOM_STATE,

            n_jobs=-1
        ),


    "Histogram Gradient Boosting":
        HistGradientBoostingRegressor(

            max_iter=150,

            learning_rate=0.05,

            max_leaf_nodes=31,

            l2_regularization=1.0,

            random_state=RANDOM_STATE
        )
}


# =====================================================
# TRAIN TRAFFIC MODELS
# =====================================================

traffic_results = []

trained_traffic_models = {}


for name, model in traffic_models.items():

    print("\n")
    print("=" * 70)
    print(
        "TRAINING TRAFFIC MODEL:",
        name.upper()
    )
    print("=" * 70)


    # -------------------------------------------------
    # TRAIN
    # -------------------------------------------------

    print(
        "Training...",
        flush=True
    )


    start_time = time.time()


    model.fit(
        X_train_traffic,
        y_train_traffic
    )


    training_time = (
        time.time() - start_time
    )


    print(
        f"Training completed in "
        f"{training_time:.2f} seconds.",
        flush=True
    )


    # -------------------------------------------------
    # PREDICT
    # -------------------------------------------------

    print(
        "Predicting traffic...",
        flush=True
    )


    prediction_start = time.time()


    traffic_predictions = model.predict(
        X_test_traffic
    )


    prediction_time = (
        time.time() - prediction_start
    )


    # Traffic must remain between 0 and 10

    traffic_predictions = (
        traffic_predictions
        .clip(
            0,
            10
        )
    )


    # -------------------------------------------------
    # METRICS
    # -------------------------------------------------

    mae = mean_absolute_error(
        y_test_traffic,
        traffic_predictions
    )


    rmse = mean_squared_error(
        y_test_traffic,
        traffic_predictions
    ) ** 0.5


    r2 = r2_score(
        y_test_traffic,
        traffic_predictions
    )


    # -------------------------------------------------
    # STORE
    # -------------------------------------------------

    traffic_results.append({

        "Model":
            name,

        "MAE_traffic":
            mae,

        "RMSE_traffic":
            rmse,

        "R2":
            r2,

        "Training_Time_sec":
            training_time,

        "Prediction_Time_sec":
            prediction_time
    })


    trained_traffic_models[
        name
    ] = model


    # -------------------------------------------------
    # PRINT
    # -------------------------------------------------

    print("\nTRAFFIC RESULTS")


    print(
        f"MAE  : "
        f"{mae:.4f}"
    )


    print(
        f"RMSE : "
        f"{rmse:.4f}"
    )


    print(
        f"R²   : "
        f"{r2:.4f}"
    )


    print(
        f"Training time   : "
        f"{training_time:.2f} sec"
    )


    print(
        f"Prediction time : "
        f"{prediction_time:.2f} sec"
    )


# =====================================================
# TRAFFIC MODEL COMPARISON
# =====================================================

traffic_comparison = pd.DataFrame(
    traffic_results
)


traffic_comparison = (
    traffic_comparison
    .sort_values(
        by="RMSE_traffic",
        ascending=True
    )
    .reset_index(
        drop=True
    )
)


print("\n")
print("=" * 80)
print("                    TRAFFIC MODEL COMPARISON")
print("=" * 80)


print(
    traffic_comparison.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


# =====================================================
# SELECT BEST TRAFFIC MODEL
# =====================================================

best_traffic_name = (
    traffic_comparison.iloc[0]["Model"]
)


best_traffic_model = (
    trained_traffic_models[
        best_traffic_name
    ]
)


best_traffic_result = (
    traffic_comparison.iloc[0]
)


print("\n")
print("=" * 70)
print("                      BEST TRAFFIC MODEL")
print("=" * 70)


print(
    f"Model : "
    f"{best_traffic_name}"
)


print(
    f"MAE   : "
    f"{best_traffic_result['MAE_traffic']:.4f}"
)


print(
    f"RMSE  : "
    f"{best_traffic_result['RMSE_traffic']:.4f}"
)


print(
    f"R²    : "
    f"{best_traffic_result['R2']:.4f}"
)


# =====================================================
# SAVE TRAFFIC MODEL
# =====================================================

joblib.dump(
    {
        "model":
            best_traffic_model,

        "features":
            list(
                X_traffic.columns
            )
    },

    TRAFFIC_MODEL_FILE
)


print(
    f"\nTraffic model saved as: "
    f"{TRAFFIC_MODEL_FILE}"
)


# =====================================================
# SAVE TRAFFIC COMPARISON
# =====================================================

traffic_comparison.to_csv(
    "traffic_model_comparison.csv",
    index=False
)


print(
    "Saved: "
    "traffic_model_comparison.csv"
)


# =====================================================
# TRAFFIC FEATURE IMPORTANCE
# =====================================================

if hasattr(
    best_traffic_model,
    "feature_importances_"
):

    traffic_importance = pd.DataFrame({

        "Feature":
            X_traffic.columns,

        "Importance":
            best_traffic_model
            .feature_importances_
    })


    traffic_importance = (
        traffic_importance
        .sort_values(
            by="Importance",
            ascending=False
        )
    )


    print("\n")
    print("=" * 70)
    print("                   TRAFFIC FEATURE IMPORTANCE")
    print("=" * 70)


    print(
        traffic_importance.to_string(
            index=False
        )
    )


    traffic_importance.to_csv(
        "traffic_feature_importance.csv",
        index=False
    )


    print(
        "\nSaved: "
        "traffic_feature_importance.csv"
    )


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n\n")
print("=" * 70)
print("                    TRAINING COMPLETE")
print("=" * 70)


print("\nTravel-time model:")
print(
    f"  {best_duration_name}"
)


print(
    f"  MAE  : "
    f"{best_duration_result['MAE_sec']:.2f} sec"
)


print(
    f"  RMSE : "
    f"{best_duration_result['RMSE_sec']:.2f} sec"
)


print(
    f"  R²   : "
    f"{best_duration_result['R2']:.4f}"
)


print("\nTraffic model:")
print(
    f"  {best_traffic_name}"
)


print(
    f"  MAE  : "
    f"{best_traffic_result['MAE_traffic']:.4f}"
)


print(
    f"  RMSE : "
    f"{best_traffic_result['RMSE_traffic']:.4f}"
)


print(
    f"  R²   : "
    f"{best_traffic_result['R2']:.4f}"
)


print("\nFiles created:")

print(
    "  best_model.pkl"
)

print(
    "  traffic_model.pkl"
)

print(
    "  model_comparison.csv"
)

print(
    "  traffic_model_comparison.csv"
)

print(
    "  feature_importance.csv"
)

print(
    "  traffic_feature_importance.csv"
)


print("\n" + "=" * 70)