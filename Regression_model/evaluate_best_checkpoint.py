
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from sedinet_utils import get_data_generator_Nvars_siso_simo

# ==================================================
# USER CONFIGURATION
# ==================================================

RESULT_DIR = Path("LDV_baseline")

MODEL_STEM = (
    "LDV_baseline_v3_simo_batch8_im512_512_"
    "6vars_pinball_aug"
)

LR_GSD_MM_PX = 19.524588657480614

VARIABLES = ["P5", "P10", "P16", "P50", "P84", "P90"]

TRAIN_CSV = RESULT_DIR / "LDV_train.csv"
VALIDATION_CSV = RESULT_DIR / "LDV_validation.csv"

WEIGHTS_PATH = RESULT_DIR / (MODEL_STEM + ".hdf5")
MODEL_JSON_PATH = RESULT_DIR / (MODEL_STEM + ".json")

# ==================================================
# LOAD BEST CHECKPOINT
# ==================================================

assert WEIGHTS_PATH.is_file(), WEIGHTS_PATH
assert MODEL_JSON_PATH.is_file(), MODEL_JSON_PATH

model = tf.keras.models.model_from_json(
    MODEL_JSON_PATH.read_text()
)

model.load_weights(str(WEIGHTS_PATH))

print("Best checkpoint loaded successfully.")
print("Model outputs:", model.output_names)

# ==================================================
# EVALUATE ONE DATASET
# ==================================================

def evaluate_dataset(csv_path, split_name):

    df = pd.read_csv(csv_path)
    records = []

    for i in range(len(df)):

        # Original SediNET preprocessing
        generator = get_data_generator_Nvars_siso_simo(
            df,
            np.array([i]),
            True,
            VARIABLES,
            1,
            True,
            [],
            False
        )

        X, _ = next(generator)

        # Predict with the saved best weights
        # outputs = model(X, training=False)
        outputs = model.predict(
             X,
             batch_size=8,
             verbose=0
        )

        if not isinstance(outputs, (list, tuple)):
            outputs = [outputs]

        record = {
            "files": df.iloc[i]["files"]
        }

        for output_name, output in zip(
            model.output_names, outputs
        ):

            variable = output_name.removesuffix("_output")

            if variable not in VARIABLES:
                raise ValueError(
                    f"Unexpected output: {output_name}"
                )

            true_px = float(df.iloc[i][variable])
            pred_px = float(
                np.asarray(output).reshape(-1)[0]
            )

            record[f"{variable}_true_px"] = true_px
            record[f"{variable}_pred_px"] = pred_px

        records.append(record)

    predictions = pd.DataFrame(records)

    assert len(predictions) == len(df)

    output_file = RESULT_DIR / (
        MODEL_STEM + f"_{split_name}_predictions.csv"
    )

    predictions.to_csv(output_file, index=False)

    # Calculate performance metrics
    metrics = []

    for variable in VARIABLES:

        y_true = predictions[
            f"{variable}_true_px"
        ].to_numpy()

        y_pred = predictions[
            f"{variable}_pred_px"
        ].to_numpy()

        abs_error = np.abs(y_true - y_pred)

        mae_px = np.mean(abs_error)
        mae_mm = mae_px * LR_GSD_MM_PX

        mape = np.mean(
            abs_error / y_true
        ) * 100

        metrics.append({
            "dataset": split_name,
            "variable": variable,
            "N": len(y_true),
            "MAE_px": mae_px,
            "MAE_mm": mae_mm,
            "MAPE_percent": mape
        })

    metrics_df = pd.DataFrame(metrics)

    # Check physical ordering of percentiles
    predicted = np.column_stack([
        predictions[f"{v}_pred_px"].to_numpy()
        for v in VARIABLES
    ])

    invalid_order = (
        np.diff(predicted, axis=1) < 0
    ).any(axis=1)

    negative_values = (predicted <= 0).any(axis=1)

    print(f"\n{split_name.upper()}")
    print("Images evaluated:", len(predictions))
    print("Invalid percentile order:", invalid_order.sum())
    print("Non-positive predictions:", negative_values.sum())
    print(metrics_df.to_string(index=False))

    return metrics_df


# ==================================================
# TRAINING AND VALIDATION
# ==================================================

train_metrics = evaluate_dataset(
    TRAIN_CSV, "train"
)

validation_metrics = evaluate_dataset(
    VALIDATION_CSV, "validation"
)

all_metrics = pd.concat(
    [train_metrics, validation_metrics],
    ignore_index=True
)

metrics_file = RESULT_DIR / (
    MODEL_STEM + "_best_metrics.csv"
)

all_metrics.to_csv(metrics_file, index=False)

print("\nEvaluation completed.")
print("Saved metrics:", metrics_file)
