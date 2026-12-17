# DL-13: Voice Command Recognition for Smart Devices

Keyword spotting on Google Speech Commands V2 (12 classes). Baselines: res8 (Tang & Lin 2018), DS-CNN (Zhang et al. 2017), KWT-1 (Berg et al. 2021). Contribution: denoising autoencoder front-end, evaluated under noise.

## Structure
```
src/labels.py     12 classes (0=silence, 1=unknown, 2-11=keywords)
src/index.py      official train/val/test split + silence/unknown samples
src/dataset.py    PyTorch Dataset: MFCC (1x40x98), augmentation, noisy eval (SNR)
src/download.py   downloads Speech Commands V2
scripts/check_data.py   class counts + MFCC examples
tests/test_index.py     split-logic test
data/  results/  notebooks/
```

## Step 1: GitHub repo (one team member)
```bash
cd kws-project
git init && git add . && git commit -m "Initial project scaffold"
# create an empty repo on github.com (e.g. dl13-kws), then:
git remote add origin https://github.com/<user>/dl13-kws.git
git branch -M main && git push -u origin main
```
Add teammates under Settings > Collaborators.

## Step 2: GPU notebook (Colab / Kaggle)
```python
!git clone https://github.com/<user>/dl13-kws.git
%cd dl13-kws
!pip install -q -r requirements.txt
```
Runtime > Change runtime type > GPU.

## Step 3: Download data (about 2.3 GB)
```bash
python -m src.download --out data/speech_commands_v0.02
```

## Step 4-6: Verify pipeline
```bash
python -m tests.test_index
python -m scripts.check_data --root data/speech_commands_v0.02
```
Expected: 12 classes in every split, sample shape `(1, 40, 98)`, plots in `results/`.

## Noisy test set (used later)
```python
from src.dataset import KWSDataset
test_10db = KWSDataset("data/speech_commands_v0.02", "test", eval_snr_db=10)
```
