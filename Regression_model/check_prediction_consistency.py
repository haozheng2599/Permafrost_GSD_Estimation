
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from sedinet_utils import get_data_generator_Nvars_siso_simo

folder = Path("LDV_baseline")

stem = (
    "LDV_baseline_v3_simo_batch8_im512_512_"
    "6vars_pinball_aug"
)

variables = ["P10", "P16", "P5", "P50", "P84", "P90"]

df = pd.read_csv(folder / "LDV_train.csv")
previous = pd.read_csv(
    folder / f"{stem}_train_predictions.csv"
)

model = tf.keras.models.model_from_json(
    (folder / f"{stem}.json").read_text()
)
model.load_weights(str(folder / f"{stem}.hdf5"))

# Original SediNET style: 8 images in one batch
batch_gen = get_data_generator_Nvars_siso_simo(
    df, np.arange(8), False,
    variables, 8, True, [], False
)

X8, _ = next(batch_gen)
batch_outputs = model.predict(
    X8, batch_size=8, verbose=0
)

print("Batch shape:", X8.shape)
print("\nComparing predictions:")

for i in range(8):

    single_gen = get_data_generator_Nvars_siso_simo(
        df, np.array([i]), False,
        variables, 1, True, [], False
    )

    X1, _ = next(single_gen)
    single_outputs = model(X1, training=False)

    print(f"\nImage {i}: {df.iloc[i]['files']}")

    for j, var in enumerate(variables):

        batch_value = float(
            np.asarray(batch_outputs[j])[i].item()
        )
        single_value = float(
            np.asarray(single_outputs[j]).item()
        )
        saved_value = float(
            previous.iloc[i][f"{var}_pred_px"]
        )

        print(
            f"{var}: batch={batch_value:.5f}, "
            f"single={single_value:.5f}, "
            f"saved={saved_value:.5f}, "
            f"batch-single={abs(batch_value-single_value):.6f}"
        )



# ============================================
# CONTROLLED BATCH-SIZE TEST
# ============================================

print("\n========== CONTROLLED TEST ==========")

# Check whether the first image is identical
single_gen = get_data_generator_Nvars_siso_simo(
    df, np.array([0]), False,
    variables, 1, True, [], False
)

X1, _ = next(single_gen)

print(
    "Input max difference:",
    np.max(np.abs(X8[0:1] - X1))
)

# Same eight images, different inference batch sizes
pred_bs8 = model.predict(
    X8, batch_size=8, verbose=0
)

pred_bs1 = model.predict(
    X8, batch_size=1, verbose=0
)

# Direct inference on the same eight images
pred_direct = model(X8, training=False)

print("\nP50 predictions for first image:")

p50_idx = variables.index("P50")

print(
    "predict(batch_size=8):",
    float(pred_bs8[p50_idx][0, 0])
)

print(
    "predict(batch_size=1):",
    float(pred_bs1[p50_idx][0, 0])
)

print(
    "direct inference (8 images):",
    float(pred_direct[p50_idx][0, 0])
)

print(
    "\nMax absolute difference across all outputs:"
)

for j, var in enumerate(variables):
    diff = np.max(np.abs(
        pred_bs8[j] - pred_bs1[j]
    ))
    print(f"{var}: {diff:.6f}")
