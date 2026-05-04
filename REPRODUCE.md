# Reproduction guide

## 1. Environment

```bash
conda create -n glaucoma python=3.10 pip -y
conda activate glaucoma
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install numpy pandas scipy scikit-learn matplotlib pillow opencv-python-headless timm transformers xgboost lightgbm shap optuna tqdm openpyxl pyarrow
```

## 2. GLEAM

```bash
python scripts/make_gleam_manifest_labeled.py
bash scripts/run_gleam_baselines_parallel.sh
python scripts/analyze_gleam_ablation.py
python scripts/bootstrap_gleam_model_comparisons.py
python scripts/optimize_gleam_all_policies.py
python scripts/run_gleam_highres_sensitivity.sh
```

## 3. Harvard-GDP

```bash
python scripts/inspect_harvard_rnflt.py
python scripts/make_harvard_gdp_manifest.py
bash scripts/run_harvard_rnflt_experiments.sh
python scripts/summarize_harvard_results.py
```

## 4. AIROGS

```bash
python scripts/make_airogs_manifest.py
python src/train_airogs_fundus.py --manifest manifests/airogs_manifest_binary.csv --backbone resnet50 --img-size 384 --epochs 10 --amp
bash scripts/run_gleam_airogs_transfer.sh
python scripts/bootstrap_airogs_transfer.py
```

## 5. Outputs

Only small CSV, JSON, and figures should be committed. Keep raw data, checkpoints, and temporary training outputs out of git.
