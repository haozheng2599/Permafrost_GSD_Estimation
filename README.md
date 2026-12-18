# Permafrost GSD Estimation

**UAV-based grain size distribution estimation using SediNet and a conditional generative CNN**

Hao Zheng | University of Lausanne (UNIL)  
Machine Learning for Earth and Environmental Sciences, 2026

## Project overview

This project investigates the estimation of surface grain size distributions (GSDs) from low-resolution UAV imagery at Lac des Vaux, Switzerland. Two approaches are compared: a SediNet-based regression model predicting six grain-size percentiles, and a conditional generative CNN predicting a continuous grain-size distribution. The aim is to assess distribution-level predictive performance using the same spatial data partition and HR-derived reference distributions.

## Code attribution and licensing

**SediNet was originally developed by Dr. Daniel Buscombe.** The original model, source code and associated documentation are the work of their respective copyright holders. The implementation in [`Regression_model/`](Regression_model/) incorporates code from the [original SediNet repository](https://github.com/DigitalGrainSize/SediNet), with project-specific adaptations to data handling, training configurations, bias correction and evaluation. No claim of original authorship or ownership of SediNet is made by the author of this project.

The upstream SediNet software is distributed under the MIT License. Its original [README](Regression_model/README.md) and [LICENSE](Regression_model/LICENSE) are retained in this repository. The upstream copyright and license notices remain applicable to the incorporated SediNet code.

The conditional generative CNN is a PyTorch implementation developed for this course project, using the SediNet feature-extraction architecture as its basis and adapting the output representation and training objective for continuous GSD prediction. Architectural credit remains with the original SediNet author.

This repository is a course-project adaptation, not an official SediNet release. The upstream MIT License does not by itself grant permission to redistribute the associated research dataset or imply a license for all other material in this repository.

## Dataset

The dataset is available in the course report and comprises 377 paired high-resolution (HR) and low-resolution (LR) UAV image tiles. HR-derived grain measurements from ImageGrains are used to construct the reference distributions, while LR images are the model inputs. LR tiles are 512 × 512 pixels, with a spatial resolution of approximately 19.5246 mm/pixel.

Both models use the same fixed 50 × 50 m spatial-block partition:

| Subset | Number of tiles |
| --- | ---: |
| Training | 241 |
| Validation | 61 |
| Test | 75 |
| **Total** | **377** |

The main dataset directories are:

| Directory or file | Description |
| --- | --- |
| `LDV_tiles/` | HR/LR imagery and associated spatial indexing data |
| `LDV_spatial_split_50m/` | Fixed spatial partition files |
| `LDV_HRtiles_Dstar_weighted_mm.csv` | HR-derived weighted grain-size reference percentiles in millimetres |
| `SediNet/` | Regression-model data and archived experimental outputs |
| `Generative_model/` | Generative-model inputs, prepared reference CDFs, archived predictions, diagnostics and comparison results |

The supplied ImageGrains outputs and spatial partitions are the starting point of the modelling workflow. ImageGrains software, the upstream grain-segmentation workflow and the spatial-partition generation notebook are not included in this code submission. The supplied partitions must be preserved; no new split is required. Dataset access is subject to the Google Drive sharing permissions and applicable research-data restrictions.

## Modelling approaches

### 1. Regression model — SediNet

The baseline uses the original SediNet CNN framework to predict D5, D10, D16, D50, D84 and D90 from LR imagery. The model is trained from scratch using the project's reference labels. Predicted grain diameters in pixels are converted to millimetres using the LR spatial resolution. The final V3 configuration uses the original image-augmentation strategy and training-only linear bias correction. The same frozen correction is applied during validation and test inference.

### 2. Conditional generative CNN

The second model retains the SediNet-inspired convolutional feature extractor but replaces the six regression outputs with two parameters of a lognormal distribution conditioned on the input image. The distribution family was selected using training-set grain measurements only. Training minimises the integrated squared difference between the predicted CDF and the weighted empirical reference CDF.

V1 (constant learning rate) is the final generative model. V2 (exponentially decreasing learning rate) is retained as a validation-based hyperparameter experiment, not as the final test model. The predicted lognormal scale describes within-tile grain-size variability, not calibrated model uncertainty.

### 3. Model comparison

The SediNet CDF is reconstructed from its six bias-corrected percentiles using the interpolation and boundary conventions implemented in the comparison notebook. Both models are compared against the same weighted HR-derived empirical CDF, in millimetres, using a common numerical integration framework and equal weighting of tiles.

The common score is the integrated squared CDF distance (CRPS divergence), rather than standard single-observation CRPS. Lower values indicate better agreement with the reference distribution. MAE and MAPE are also retained for the regression baseline, but are not the common model-comparison criterion.

Model selection is based on validation performance, not test performance.

## Repository structure

```text
Permafrost_GSD_Estimation/
├── Regression_model/
│   ├── config/
│   ├── sedinet_train.py
│   ├── sedinet_models.py
│   ├── sedinet_utils.py
│   ├── sedinet_predict.py
│   ├── sedinet_eval.py
│   ├── requirements_sedinet_cpu.txt
│   ├── README.md                  # Original SediNet documentation
│   ├── LICENSE                    # Original SediNet license
│   └── ...                        # Additional SediNet scripts
├── Generative_model/
│   ├── requirements.txt
│   └── notebooks/
│       ├── 01_GSD_distribution_analysis.ipynb
│       ├── 02_Data_preparation.ipynb
│       ├── 03_Generative_CNN_training.ipynb
│       ├── 03_Generative_CNN_training_V2.ipynb
│       ├── 04_Model_evaluation.ipynb
│       └── 05_Model_comparison.ipynb
├── prepare_sedinet_labels.py
├── .gitignore
└── README.md
```

## Software environment

Separate Python environments are recommended for the two modelling frameworks.

| Model | Framework | Dependency file |
| --- | --- | --- |
| Regression | TensorFlow / Keras (original training used TensorFlow 2.14.1 with Apple Metal) | [`Regression_model/requirements_sedinet_cpu.txt`](Regression_model/requirements_sedinet_cpu.txt) |
| Conditional generative CNN | PyTorch (recorded environment: Python 3.14.2, PyTorch 2.15.0, Apple MPS) | [`Generative_model/requirements.txt`](Generative_model/requirements.txt) |

Install the corresponding requirements file in a compatible Python environment. For example, from the repository root:

```bash
# Regression environment
python -m pip install -r Regression_model/requirements_sedinet_cpu.txt
```

```bash
# Separate generative-model environment
python -m pip install -r Generative_model/requirements.txt
```

The regression dependency file is intended for a CPU environment; the original Apple Metal environment requires a compatible TensorFlow/Metal installation. The generative notebooks use MPS when available and otherwise CPU. Select the appropriate Python kernel in VS Code or Jupyter. The dependency lists are not complete cross-platform environment locks; numerical results may vary across environments.

## Running the project

### Step 1 — Restore the data

Download the code and Google Drive dataset. Keep an unmodified copy of the archived data and experimental results. Review the paths in the scripts, configuration files and notebooks before running; adapt any original machine-specific paths to the local environment.

For the generative model, merge the downloaded `Generative_model/` data directories with the code directory so that `data/`, `baseline/`, `outputs/` and `notebooks/` are under the same project root. The notebooks can be run from this root or its `notebooks/` directory. For the regression model, use the data under Drive's `SediNet/` directory and configure the project-specific SediNet paths accordingly. The GitHub folder is named `Regression_model/`, while its associated Drive folder is named `SediNet/`.

### Step 2 — Regression workflow

1. Use the supplied reference labels and fixed spatial split. `prepare_sedinet_labels.py` provides the project-specific conversion of reference grain diameters from millimetres to pixels.
2. Review the LDV configurations in `Regression_model/config/` and the training settings in `defaults.py`.
3. Train using `sedinet_train.py` and the selected V3 configuration, retaining the best validation checkpoint and training-fitted bias correction.
4. Run `sedinet_predict.py` with the appropriate final train, validation and test configuration and the regenerated checkpoint and associated bias file. The adapted `sedinet_eval.py` implements the common prediction and evaluation procedure for the three subsets.
5. Retain the resulting prediction tables and metrics. Do not refit the bias correction on validation or test data.

The original SediNet README provides additional details about the upstream command-line interface. The generic upstream example scripts are not the project-specific experimental protocol.

### Step 3 — Generative-model workflow

The notebooks are organised in the following order:

| Notebook | Purpose |
| --- | --- |
| `01_GSD_distribution_analysis.ipynb` | Training-only distribution analysis and Normal/Lognormal comparison |
| `02_Data_preparation.ipynb` | Data matching, filtering, weighting, empirical reference CDFs and data loaders |
| `03_Generative_CNN_training.ipynb` | V1 model training and validation-based checkpoint selection |
| `03_Generative_CNN_training_V2.ipynb` | Optional V2 learning-rate experiment |
| `04_Model_evaluation.ipynb` | Evaluation of the selected generative V1 model |
| `05_Model_comparison.ipynb` | Comparison of SediNet V3 and generative V1 using the common CDF-based score |

### Archived results and fresh experiments

The Google Drive submission contains archived predictions, metrics and comparison outputs for inspection without retraining. Trained model weights, checkpoints containing weights, optimiser states and fitted SediNet bias files are intentionally excluded.

The evaluation and comparison notebooks contain safeguards for the original frozen experiment, including file hashes, run identities, checkpoint checks and output-overwrite protection. In particular, the comparison notebook verifies the provenance of the generative checkpoint even though it does not perform CNN inference. Consequently, the original notebooks cannot be expected to rerun unchanged with the weight-free archive alone.

To repeat the experiments, use a separate working copy, regenerate the missing training artefacts, preserve the original split and reference definitions, and update run paths and provenance checks to the newly generated artefacts where necessary. Do not disable integrity checks simply to force the original archived run to execute. Do not overwrite archived results or select a model using the test set. Exact numerical reproduction of the original frozen models is not guaranteed without the original weights and complete original environments.

## References and acknowledgements

- Buscombe, D. (2020). SediNet: a configurable deep learning model for mixed qualitative and quantitative optical granulometry. *Earth Surface Processes and Landforms*, 45, 638–651. https://doi.org/10.1002/esp.4760
- Zegers, G., Hayashi, M., & Garcés, A. (2025). Distributed estimation of surface sediment size in paraglacial and periglacial environments using drone photogrammetry. *Earth Surface Processes and Landforms*, 50, e70093. https://doi.org/10.1002/esp.70093
- [ImageGrains](https://github.com/dmair1989/imagegrains), developed by its original authors and contributors, was used for HR grain segmentation and measurement.
- University of Lausanne, Machine Learning for Earth and Environmental Sciences (2026): course materials on neural networks and distributional prediction informed the generative-model workflow.

The original authors and contributors of SediNet, ImageGrains and the cited research are gratefully acknowledged.
