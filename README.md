# Blood cell classification: handcrafted features and CNNs across image resolutions

This repository contains a reproducible comparison of handcrafted-feature models (logistic regression and random forest) and a small CNN for 8-class blood cell classification on BloodMNIST at 28, 64 and 128 px. A pretrained ResNet-18, run at 128 px only, serves as a reference. It is a comparison of methods, not a clinical tool.

## Dataset

The data is BloodMNIST from MedMNIST+, with 8 classes: basophil, eosinophil, erythroblast, immature granulocyte, lymphocyte, monocyte, neutrophil and platelet. The official train, validation and test splits are used. The dataset is licensed under CC BY 4.0 and available at https://doi.org/10.5281/zenodo.10519652.

Some images appear in more than one official split. `src/data.py` drops every validation image that is identical to a training image, and every test image that is identical to a training or validation image. This removes 3 validation images and 6 test images. Duplicates are found by MD5 hash of the 28 px images, and the same images are dropped at every resolution. The training split is unchanged.

If you use this data, please cite the MedMNIST papers and the source dataset:

- J. Yang, R. Shi, B. Ni, "MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis," IEEE ISBI, 2021.
- J. Yang et al., "MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification," Scientific Data, vol. 10, 2023.
- A. Acevedo et al., "A dataset of microscopic peripheral blood cell images for development of automatic recognition systems," Data in Brief, vol. 30, 105474, 2020.

## Results

Test accuracy and macro F1, given as mean ± sample standard deviation over 5 seeds.

| Model | Resolution (px) | Test accuracy | Test macro F1 |
|---|---|---|---|
| Logistic regression | 28 | 0.8917 ± 0.0000 | 0.8780 ± 0.0000 |
| Logistic regression | 64 | 0.9332 ± 0.0000 | 0.9298 ± 0.0000 |
| Logistic regression | 128 | 0.9344 ± 0.0000 | 0.9311 ± 0.0000 |
| Random forest | 28 | 0.8985 ± 0.0010 | 0.8847 ± 0.0011 |
| Random forest | 64 | 0.9295 ± 0.0013 | 0.9246 ± 0.0015 |
| Random forest | 128 | 0.9379 ± 0.0010 | 0.9342 ± 0.0012 |
| Small CNN | 28 | 0.9594 ± 0.0020 | 0.9550 ± 0.0026 |
| Small CNN | 64 | 0.9836 ± 0.0026 | 0.9844 ± 0.0019 |
| Small CNN | 128 | 0.9860 ± 0.0004 | 0.9869 ± 0.0006 |
| ResNet-18 (pretrained) | 128 | 0.9872 ± 0.0019 | 0.9886 ± 0.0022 |

Every number in this table comes from `results/comparison_summary.csv`; the per-run values behind it are also in `results/`.

## Setup

1. Create and activate a Python 3.11 conda environment. The scripts in `scripts/` check for the name `ml_env_1`.

   ```powershell
   conda create -n ml_env_1 python=3.11
   conda activate ml_env_1
   ```

2. Install PyTorch with CUDA, using the command that https://pytorch.org gives for your system.

3. Install the remaining packages from the repository root. `requirements.txt` pins exact versions, including a specific CUDA build of PyTorch, so pip replaces a different PyTorch version.

   ```powershell
   pip install -r requirements.txt
   ```

4. If you need Weights & Biases (W&B) or Azure, copy `.env.example` to `.env` and fill in the values.
   - W&B is required for tuning. The final runs only use it with `--wandb`, which the scripts for the final runs set.
   - Azure Blob storage is an optional backup, used only by `src/storage.py`.

## Reproduce

Run the commands from the repository root, in this order. The files in `scripts/` are PowerShell scripts.

The repository already contains the result files. Before rerunning a step, note that:

- Tuning, the classical final runs and feature selection stop if their results CSVs already exist. Move or delete those files first.
- The CNN final runs skip every run already listed in `results/cnn_runs.csv`.
- The final runs and feature selection read their settings from the tuning CSVs in `results/`, so steps 3 and 5 can be skipped if those files are kept.

| Step | GPU (CUDA) | W&B |
|---|---|---|
| 1. Download | no | no |
| 2. Features and normalization | no | no |
| 3. Classical tuning | no | yes |
| 4. Classical final runs | no | optional |
| 5. CNN tuning | yes | yes |
| 6. CNN final runs | yes | optional |
| 7. Feature selection | no | no |
| 8. Audit | only for the retraining part | no |
| 9. Notebooks | no | no |

**1. Download the data and verify the MD5 checksums**

```powershell
python src/download_data.py
```

**2. Extract the handcrafted features and compute the normalization statistics for the small CNN**

```powershell
python src/extract_features.py
python src/preprocess.py
```

**3. Tune the classical models**

```powershell
.\scripts\tune_classical.ps1
```

**4. Run the final classical models**

```powershell
.\scripts\run_classical.ps1
```

To run without W&B, use `python src/run_classical.py`.

**5. Tune the CNNs**

```powershell
.\scripts\tune_cnn.ps1 -Model SmallCNN -Resolution 28
.\scripts\tune_cnn.ps1 -Model SmallCNN -Resolution 64
.\scripts\tune_cnn.ps1 -Model SmallCNN -Resolution 128
.\scripts\tune_cnn.ps1 -Model ResNet18 -Resolution 128
```

A sweep that stopped early can be continued by adding `-Resume FOLDER`, where `FOLDER` is the name of its folder in `runs/`.

**6. Run the final CNNs**

```powershell
.\scripts\run_cnn.ps1
```

To run without W&B, use `python src/run_cnn.py`.

**7. Run the feature group and top-k selection experiment**

```powershell
.\scripts\feature_selection.ps1
```

This step compares its runs on all features with `results/classical_runs.csv` and stops if they differ.

**8. Audit the saved results**

```powershell
python src/audit.py --part checks
python src/audit.py --part retrain
```

The first command checks the saved files without training. The second retrains models at 28 px, reloads saved CNN weights and trains on shuffled labels; it needs a GPU. Each command overwrites `results/audit_report.txt`. Use `--part all`, the default, to run both parts and keep one report. The audit also checks `results/comparison_summary.csv`, which `notebooks/A4_comparison.ipynb` writes, so rerun that notebook first if the final runs have changed.

**9. Run the notebooks**

Open them in Jupyter with the `ml_env_1` environment and run them in this order:

1. `notebooks/A1_exploration.ipynb`: dataset exploration and data checks
2. `notebooks/A2_features.ipynb`: check of the handcrafted features
3. `notebooks/A3_classical.ipynb`: classical tuning and final results
4. `notebooks/A4_comparison.ipynb`: comparison of all models; writes `results/comparison_summary.csv`
5. `notebooks/A4_error_analysis.ipynb`: test errors; writes `results/error_pairs.csv`
6. `notebooks/Analysis.ipynb`: feature groups, effect of resolution and efficiency

The A3, A4 and Analysis notebooks need the run folders in `runs/`, which are not in the repository, so the final runs must be done first.

## Repository structure

```text
configs/     search spaces and budgets for tuning (YAML)
figures/     figures saved by the notebooks
notebooks/   exploration, feature check, results, error analysis and final analysis
results/     tuning, run and summary CSVs, extraction times and the audit report
scripts/     PowerShell launchers for tuning, final runs and feature selection
src/         data loading, features, models, tuning, final runs, evaluation and audit
```

## Outputs

- **Run folders:** each tuning sweep, final run and feature selection run writes a folder `runs/BloodCellClassification_<name>_<YYYYMMDD>_<HHMMSS>/` with its configuration and logs. Final run folders also hold the metrics, test predictions, plots and the trained model.
- **Results:** CSV files and the audit report go to `results/`.
- **Figures:** the notebooks save their figures to `figures/`.
- **Cache:** the extracted features and normalization statistics go to `cache/`.
- **Data:** the downloaded files go to `data/raw/`.

`runs/`, `cache/` and `data/` are not tracked by git.

## AI assistance

AI assistance: parts of the code and text were drafted with Claude (Anthropic) and reviewed by the author.

## License

License: to be added.
