#!/usr/bin/env python3
"""Convert HR-derived grain-size labels (mm) to SediNet LR-image pixels.

No third-party Python packages are required.

Run:
    python3 prepare_sedinet_labels.py

Before running, edit the USER CONFIGURATION section below.
Outputs:
    - SediNet-ready CSV: files,P5,P10,P16,P50,P84,P90
    - Audit CSV: original mm labels and calculated LR-pixel labels

This script DOES NOT resize/copy images or split train/validation/test sets.
"""

import csv
import math
from pathlib import Path

# ============================================================================
# USER CONFIGURATION -- Change these settings for your next UAV dataset
# ============================================================================

# Paths are relative to the folder containing this Python script.
INPUT_LABELS_CSV = "LDV_HRtiles_Dstar_weighted_mm.csv"
SPATIAL_INDEX_CSV = "LDV_tiles_spatial_index.csv"  # Set to None if unavailable
OUTPUT_DIRECTORY = "sedinet_labels"
OUTPUT_STEM = "LDV"

# Source CSV: the column containing each tile's ID.
LABEL_ID_COLUMN = "image_id"
# Optional spatial index CSV: join on tile_id and use the LR_tif filename.
INDEX_ID_COLUMN = "tile_id"
INDEX_IMAGE_COLUMN = "LR_tif"
# Fallback for datasets without a spatial index file.
IMAGE_FILENAME_PATTERN = "{tile_id}_LR.tif"

# Paths WRITTEN into the 'files' column (relative to the SediNet repo root).
# Put/symlink the 377 LR images under SediNet/images before training.
SEDINET_IMAGE_DIRECTORY = "images"

# Actual LR-image ground sampling distance (NOT the older index's rounded GSD).
# Fixed = use this value for every tile.
# Index = read each tile's individual LR resolution from the spatial index.
RESOLUTION_MODE = "fixed"       # "fixed" or "index"
LR_GSD_MM_PER_PX = 19.524588657480614
INDEX_GSD_COLUMN = "LR_GSD_mm_px"  # used ONLY if RESOLUTION_MODE == "index"

# Native LR tile dimensions; this DOES NOT determine the mm->pixel conversion.
# It matters only if LABEL_PIXEL_REFERENCE is changed to "model".
NATIVE_TILE_SIZE_PX = 512
MODEL_INPUT_SIZE_PX = 512

# "native": preserve grain size in pixels of the ORIGINAL LR orthomosaic/tile.
# "model": express grain size in pixels of an explicitly resized model input.
# SediNet's own loader resizes images without rescaling CSV targets, so the
# recommended setting is "native" even if you later change IM_HEIGHT.
LABEL_PIXEL_REFERENCE = "native"  # "native" or "model"

# Labels to convert (edit this dictionary to add/remove targets).
# Keys are final SediNet variable names; values are source mm-column names.
TARGET_COLUMNS = {
    "P5": "Dstar5_mm",
    "P10": "Dstar10_mm",
    "P16": "Dstar16_mm",
    "P50": "Dstar50_mm",
    "P84": "Dstar84_mm",
    "P90": "Dstar90_mm",
}

# For this LDV dataset expect 377 rows. Set None for other-sized datasets.
EXPECTED_ROW_COUNT = 377

# Optional verification that original LR images exist on THIS Mac. These are
# source images (not necessarily copied into the SediNet repo's images folder).
CHECK_SOURCE_IMAGE_FILES = False
SOURCE_LR_IMAGE_DIRECTORY = "LR_tif"

# ============================================================================
# IMPLEMENTATION -- Usually there is no need to change anything below
# ============================================================================

HERE = Path(__file__).resolve().parent


def relative_path(configured):
    path = Path(configured).expanduser()
    return path if path.is_absolute() else HERE / path


def read_csv(file_path):
    if not file_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {file_path}")
    with file_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {file_path}")
        return list(reader), set(reader.fieldnames)


def require_columns(existing, required, filename):
    missing = [c for c in required if c not in existing]
    if missing:
        raise ValueError(f"Missing columns in {filename}: {missing}")


def finite_positive(number, description):
    try:
        value = float(number)
    except (ValueError, TypeError) as err:
        raise ValueError(f"Not a numeric value for {description}: {number!r}") from err
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Must be a positive finite value for {description}: {value}")
    return value


def index_by_id(index_rows):
    mapping = {}
    for row in index_rows:
        key = row[INDEX_ID_COLUMN].strip()
        if not key or key in mapping:
            raise ValueError(f"Missing or duplicate tile ID in index: {key!r}")
        mapping[key] = row
    return mapping


def main():
    if RESOLUTION_MODE not in ("fixed", "index"):
        raise ValueError('RESOLUTION_MODE must be "fixed" or "index".')
    if LABEL_PIXEL_REFERENCE not in ("native", "model"):
        raise ValueError('LABEL_PIXEL_REFERENCE must be "native" or "model".')
    if len(TARGET_COLUMNS) == 0 or len(TARGET_COLUMNS) > 9:
        raise ValueError("Specify 1 to 9 target columns for SediNet.")

    native_size = finite_positive(NATIVE_TILE_SIZE_PX, "NATIVE_TILE_SIZE_PX")
    model_size = finite_positive(MODEL_INPUT_SIZE_PX, "MODEL_INPUT_SIZE_PX")
    fixed_gsd = None
    if RESOLUTION_MODE == "fixed":
        fixed_gsd = finite_positive(LR_GSD_MM_PER_PX, "LR_GSD_MM_PER_PX")

    labels_file = relative_path(INPUT_LABELS_CSV)
    labels, label_fields = read_csv(labels_file)
    require_columns(label_fields, [LABEL_ID_COLUMN] + list(TARGET_COLUMNS.values()), labels_file)

    index = None
    if SPATIAL_INDEX_CSV:
        index_file = relative_path(SPATIAL_INDEX_CSV)
        index_rows, index_fields = read_csv(index_file)
        needed = [INDEX_ID_COLUMN, INDEX_IMAGE_COLUMN]
        if RESOLUTION_MODE == "index":
            needed.append(INDEX_GSD_COLUMN)
        require_columns(index_fields, needed, index_file)
        index = index_by_id(index_rows)
    elif RESOLUTION_MODE == "index":
        raise ValueError("Index-resolution mode requires SPATIAL_INDEX_CSV.")

    sedinet_rows = []
    audit_rows = []
    seen = set()
    img_root = SEDINET_IMAGE_DIRECTORY.strip("/\\").replace("\\", "/")
    if not img_root:
        raise ValueError("SEDINET_IMAGE_DIRECTORY cannot be empty.")

    for line_number, row in enumerate(labels, start=2):
        tile_id = row[LABEL_ID_COLUMN].strip()
        if not tile_id or tile_id in seen:
            raise ValueError(f"Missing/duplicate image ID at CSV line {line_number}: {tile_id!r}")
        seen.add(tile_id)

        index_row = None
        if index is not None:
            if tile_id not in index:
                raise ValueError(f"Tile {tile_id!r} is not found in spatial index.")
            index_row = index[tile_id]
            filename = Path(index_row[INDEX_IMAGE_COLUMN].strip()).name
        else:
            filename = IMAGE_FILENAME_PATTERN.format(tile_id=tile_id)
        if not filename:
            raise ValueError(f"Missing LR image filename for {tile_id}.")

        if CHECK_SOURCE_IMAGE_FILES:
            local_image = relative_path(SOURCE_LR_IMAGE_DIRECTORY) / filename
            if not local_image.is_file():
                raise FileNotFoundError(f"LR image for {tile_id} not found: {local_image}")

        if RESOLUTION_MODE == "fixed":
            gsd = fixed_gsd
        else:
            gsd = finite_positive(index_row[INDEX_GSD_COLUMN], f"GSD for {tile_id}")

        # If the target unit is the resized-image pixel, the physical pixel
        # size decreases by the ratio original_size / model_size.
        pixel_factor = model_size / native_size if LABEL_PIXEL_REFERENCE == "model" else 1.0
        file_ref = f"{img_root}/{filename}"
        sedinet = {"files": file_ref}
        audit = {"image_id": tile_id, "files": file_ref,
                 "lr_gsd_mm_per_px": f"{gsd:.15g}",
                 "native_tile_size_px": f"{native_size:.0f}",
                 "model_input_size_px": f"{model_size:.0f}",
                 "label_pixel_reference": LABEL_PIXEL_REFERENCE}

        mm_values = []
        for target, source in TARGET_COLUMNS.items():
            mm = finite_positive(row[source], f"{tile_id} / {source}")
            px = (mm / gsd) * pixel_factor
            mm_values.append(mm)
            sedinet[target] = f"{px:.12f}"
            audit[source] = row[source].strip()
            audit[f"{target}_LRpx"] = f"{px:.12f}"
            recovered_mm = px * gsd / pixel_factor
            if not math.isclose(mm, recovered_mm, rel_tol=1e-12, abs_tol=1e-9):
                raise ArithmeticError(f"Round-trip conversion failed: {tile_id}, {target}")

        # Target columns should follow ascending grain-size percentiles.
        if any(left > right for left, right in zip(mm_values, mm_values[1:])):
            raise ValueError(f"Grain-size quantiles are not ordered in {tile_id}")

        sedinet_rows.append(sedinet)
        audit_rows.append(audit)

    if EXPECTED_ROW_COUNT is not None and len(sedinet_rows) != EXPECTED_ROW_COUNT:
        raise ValueError(f"Expected {EXPECTED_ROW_COUNT} rows, found {len(sedinet_rows)}")
    if index is not None and len(index) != len(seen):
        extra = sorted(set(index) - seen)
        raise ValueError(f"Index has {len(extra)} unmatched tiles, e.g. {extra[:5]}")

    output_dir = relative_path(OUTPUT_DIRECTORY)
    output_dir.mkdir(parents=True, exist_ok=True)
    sedinet_file = output_dir / f"{OUTPUT_STEM}_SediNET_all_labels_LRpx.csv"
    audit_file = output_dir / f"{OUTPUT_STEM}_SediNET_labels_audit.csv"

    sedinet_headers = ["files"] + list(TARGET_COLUMNS)
    audit_headers = ["image_id", "files", "lr_gsd_mm_per_px",
                     "native_tile_size_px", "model_input_size_px",
                     "label_pixel_reference"]
    for target, source in TARGET_COLUMNS.items():
        audit_headers.extend([source, f"{target}_LRpx"])

    for output_file, headers, rows in [
        (sedinet_file, sedinet_headers, sedinet_rows),
        (audit_file, audit_headers, audit_rows),
    ]:
        with output_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)

    print("\nSediNet training-label conversion completed successfully.")
    print(f"Number of tiles: {len(sedinet_rows)}")
    print(f"Source LR GSD (mm/px): {gsd if RESOLUTION_MODE == 'fixed' else 'variable by tile'}")
    print(f"Native LR tile size: {NATIVE_TILE_SIZE_PX} x {NATIVE_TILE_SIZE_PX}")
    print(f"SediNet network input size setting: {MODEL_INPUT_SIZE_PX} x {MODEL_INPUT_SIZE_PX}")
    print(f"Output label pixel reference: {LABEL_PIXEL_REFERENCE}")
    print("SediNet column names: " + ", ".join(sedinet_headers))
    print(f"\nSediNet CSV: {sedinet_file}")
    print(f"Audit CSV:   {audit_file}")
    print("\nFirst SediNet row:")
    print(sedinet_rows[0])
    print("\nNOTE: No images were copied or resized; no train/test split was created.")
    print("For the original SediNet code, the 'files' paths must exist relative to the repo root.")


if __name__ == "__main__":
    main()
