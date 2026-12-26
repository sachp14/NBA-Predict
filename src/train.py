
from pathlib import Path

import pandas as pd
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_error


df = pd.read_csv("data/processed/training_data.csv")

df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")

df = df.dropna(subset=["PTS", "BASELINE_PTS", "GAME_DATE"]).copy()

df["TARGET"] = df["PTS"] - df["BASELINE_PTS"]

df["PLAYER_ID"] = df["PLAYER_ID"].astype(str)
df["OPPONENT"] = df["OPPONENT"].fillna("UNKNOWN").astype(str)

NUMERIC_FEATURES = [
    "BASELINE_PTS",
    "SEASON_PPG",
    "RECENT_PPG",
    "RECENT_MIN",
    "RECENT_MIN_TREND",
    "RECENT_REB",
    "RECENT_AST",
    "RECENT_FG_PCT",
    "RECENT_3P_PCT",
    "RECENT_FT_PCT",
    "RECENT_USAGE_RATE",
    "REST_DAYS",
    "IS_HOME",
    "HAS_PREVIOUS_MATCHUP",
    "OPPONENT_DEF_RATING"
]

missing_columns = [
    column for column in NUMERIC_FEATURES
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing training features: {missing_columns}"
    )


df = df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)

unique_dates = np.sort(df["GAME_DATE"].unique())

test_start = int(len(unique_dates) * 0.8)

test_date = unique_dates[test_start:]

train_val_date = unique_dates[:test_start]

train_split = int(len(train_val_date) * 0.8)

validation_date = train_val_date[train_split:]

train_date = train_val_date[:train_split]

train_df = df["GAME_DATE"].isin(train_date)

val_df = df["GAME_DATE"].isin(validation_date)

test_df = df["GAME_DATE"].isin(test_date)

train_df = df[
    df["GAME_DATE"].isin(train_date)
].copy()

val_df = df[
    df["GAME_DATE"].isin(validation_date)
].copy()

test_df = df[
    df["GAME_DATE"].isin(test_date)
].copy()

medians = train_df[NUMERIC_FEATURES].median()

if medians.isna().any():
    raise ValueError(
        "Some numeric features contain no usable training values."
    )

for dataset in [train_df, val_df, test_df]:
    dataset[NUMERIC_FEATURES] = (
        dataset[NUMERIC_FEATURES].fillna(medians)
    )

def prepare_data(data):
    return {
        "PLAYER_ID": data["PLAYER_ID"].to_numpy(),
        "OPPONENT": data["OPPONENT"].to_numpy(),
        "numeric": data[NUMERIC_FEATURES].to_numpy(dtype=np.float32)
    }

X_train = prepare_data(train_df)
X_val = prepare_data(val_df)
X_test = prepare_data(test_df)

y_train = train_df["TARGET"].to_numpy(dtype=np.float32)
y_val = val_df["TARGET"].to_numpy(dtype=np.float32)
y_test = test_df["TARGET"].to_numpy(dtype=np.float32)


player_input = layers.Input(shape=(), dtype=tf.string, name="PLAYER_ID")

player_lookup = layers.StringLookup(
    vocabulary=sorted(train_df["PLAYER_ID"].unique())
)

player_encoded = player_lookup(player_input)
player_embedding = layers.Embedding(
    player_lookup.vocabulary_size(), 8
)(player_encoded)


opponent_input = layers.Input(shape=(), dtype=tf.string, name="OPPONENT")

opponent_lookup = layers.StringLookup(
    vocabulary=sorted(train_df["OPPONENT"].unique())
)

opponent_encoded = opponent_lookup(opponent_input)
opponent_embedding = layers.Embedding(
    opponent_lookup.vocabulary_size(), 4
)(opponent_encoded)


numeric_input = layers.Input(
    shape=(len(NUMERIC_FEATURES),),
    name="numeric"
)

normalizer = layers.Normalization()
normalizer.adapt(X_train["numeric"])

numeric_normalized = normalizer(numeric_input)


combined = layers.Concatenate()([
    player_embedding,
    opponent_embedding,
    numeric_normalized
])

hidden = layers.Dense(64, activation="relu")(combined)
hidden = layers.Dense(64, activation="relu")(combined)
output = layers.Dense(1)(hidden)

model = Model(
    inputs=[player_input, opponent_input, numeric_input],
    outputs=output
)

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=12,
    batch_size=256,
    shuffle=True
)

predicted_adjustments = model.predict(X_test).flatten()

predicted_points = (
    test_df["BASELINE_PTS"].to_numpy()
    + predicted_adjustments
)

actual_points = test_df["PTS"].to_numpy()

mae = mean_absolute_error(actual_points, predicted_points)

within_eight = np.mean(
    np.abs(actual_points - predicted_points) <= 8
) * 100

print("Model MAE:", round(mae, 2))
print("Predictions within 8 points:", round(within_eight, 2), "%")

Path("models").mkdir(parents=True, exist_ok=True)

model.save("models/points_model.keras")

print("Model saved successfully!")