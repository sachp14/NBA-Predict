
from pathlib import Path

import pandas as pd
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, Model
from sklearn.metrics import mean_absolute_error


df = pd.read_csv("data/processed/training_data.csv")

df["TARGET"] = df["PTS"] - df["BASELINE_PTS"]

df["PLAYER_ID"] = df["PLAYER_ID"].astype(str)
df["OPPONENT"] = df["OPPONENT"].fillna("UNKNOWN").astype(str)

NUMERIC_FEATURES = [
    "BASELINE_PTS",
    "RECENT_PPG",
    "SEASON_PPG",
    "RECENT_MIN",
    "RECENT_REB",
    "RECENT_AST",
    "REST_DAYS",
    "IS_HOME",
    "HAS_PREVIOUS_MATCHUP"
]

df = df.dropna(
    subset=["PTS", "BASELINE_PTS", "GAME_DATE"]
).copy()

df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

df = df.sort_values("GAME_DATE")

split = int(len(df) * 0.8)

train_df = df.iloc[:split]
test_df = df.iloc[split:]

medians = train_df[NUMERIC_FEATURES].median()

train_df = train_df.copy()
test_df = test_df.copy()

train_df[NUMERIC_FEATURES] = train_df[NUMERIC_FEATURES].fillna(medians)
test_df[NUMERIC_FEATURES] = test_df[NUMERIC_FEATURES].fillna(medians)


def prepare_data(data):
    return {
        "PLAYER_ID": data["PLAYER_ID"].to_numpy(),
        "OPPONENT": data["OPPONENT"].to_numpy(),
        "numeric": data[NUMERIC_FEATURES].to_numpy(dtype=np.float32)
    }

X_train = prepare_data(train_df)
X_test = prepare_data(test_df)

y_train = train_df["TARGET"].to_numpy(dtype=np.float32)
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
hidden = layers.Dense(32, activation="relu")(hidden)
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


model.fit(
    X_train,
    y_train,
    epochs=75,
    batch_size=256,
    validation_split=0.2
)


predicted_adjustments = model.predict(X_test).flatten()

predicted_points = (
    test_df["BASELINE_PTS"].to_numpy()
    + predicted_adjustments
)

actual_points = test_df["PTS"].to_numpy()

mae = mean_absolute_error(actual_points, predicted_points)

within_five = np.mean(
    np.abs(actual_points - predicted_points) <= 5
) * 100

print("Model MAE:", round(mae, 2))
print("Predictions within 5 points:", round(within_five, 2), "%")

# Save model
Path("models").mkdir(parents=True, exist_ok=True)

model.save("models/points_model.keras")

print("Model saved successfully!")