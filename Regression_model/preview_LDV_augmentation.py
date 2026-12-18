
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sedinet_utils import get_data_generator_Nvars_siso_simo

df = pd.read_csv("LDV_baseline/LDV_train.csv")

variables = ["P5", "P10", "P16", "P50", "P84", "P90"]
idx = np.array([0])

def make_generator(augment):
    return get_data_generator_Nvars_siso_simo(
        df,
        idx,
        True,
        variables,
        1,
        True,
        [],
        augment
    )

original_gen = make_generator(False)
augmented_gen = make_generator(True)

X_original, _ = next(original_gen)


# Get one batch from each generator
X_original, Y_original = next(original_gen)
X_aug, Y_aug = next(augmented_gen)

print("Original batch shape:", X_original.shape)
print("Augmented batch shape:", X_aug.shape)

assert X_aug.ndim == 4
assert X_aug.shape[1:] == X_original.shape[1:]
assert np.isfinite(X_aug).all()

# Show original and every image in the augmented batch
n_images = X_aug.shape[0]

fig, axes = plt.subplots(
    1, n_images + 1,
    figsize=(4 * (n_images + 1), 4)
)

axes[0].imshow(X_original[0, :, :, 0], cmap="gray")
axes[0].set_title("Original")

for i in range(n_images):
    axes[i + 1].imshow(X_aug[i, :, :, 0], cmap="gray")
    axes[i + 1].set_title(f"Augmented batch [{i}]")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("LDV_augmentation_preview.png", dpi=200)
plt.show()
