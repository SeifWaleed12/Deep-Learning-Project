# DL-13: Voice Command Recognition for Smart Devices

Keyword spotting on Google Speech Commands V2 (12 classes). Baselines: res8 (Tang & Lin 2018), DS-CNN (Zhang et al. 2017), KWT-1 (Berg et al. 2021). Contribution: denoising autoencoder front-end, evaluated under noise.

## Structure
```
src/labels.py     12 classes (0=silence, 1=unknown, 2-11=keywords)
src/index.py      official train/val/test split + silence/unknown samples
src/dataset.py    PyTorch Dataset: MFCC (1x40x98), augmentation, noisy eval (SNR)
src/download.py   downloads Speech Commands V2
src/models.py     res8, DS-CNN, KWT-1
src/dae.py        denoising autoencoder
src/train.py      trains a baseline (original recipe)
src/evaluate.py   accuracy and loss
scripts/check_data.py   class counts + MFCC examples
scripts/train_dae.py    trains the denoising autoencoder
scripts/train_joint.py  noise training (--no-dae) or joint DAE + classifier
scripts/eval_noise.py   accuracy on clean and noisy test sets
scripts/run_seeds.py    final experiment: all runs + summary table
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

## Final experiment: original recipe vs noise training
```bash
python -m scripts.run_seeds             # train and test everything, then print the summary
python -m scripts.run_seeds --summary   # only print the summary
```
Needs an NVIDIA GPU and the dataset. It took about 2.5 hours on a GTX 1650. Finished runs are skipped,
so after an interruption run the same command again. If memory runs out, add `--workers 2`.

- **Original:** background noise at low volume; 25% of the training silence clips stay exactly zero.
- **Noise-trained:** noise mixed in at a random SNR of 0-20 dB; about 10% of clips stay clean.
- res8 trains for 26 epochs and DS-CNN for 30, each with seeds 0, 1 and 2.

### Results
Test accuracy (%), mean ± standard deviation over 3 seeds (`results/summary.csv`):

| Test | res8 original | res8 noise-trained | DS-CNN original | DS-CNN noise-trained |
|---|---|---|---|---|
| Clean | 96.18 ± 0.14 | 95.31 ± 0.26 | 94.09 ± 0.32 | 92.62 ± 0.44 |
| Seen, 20 dB | 94.86 ± 0.11 | 95.07 ± 0.19 | 91.62 ± 0.39 | 92.85 ± 0.16 |
| Seen, 10 dB | 92.54 ± 0.36 | 93.68 ± 0.20 | 87.59 ± 0.68 | 91.00 ± 0.05 |
| Seen, 5 dB | 89.57 ± 0.36 | 91.97 ± 0.27 | 82.23 ± 1.03 | 88.67 ± 0.38 |
| Seen, 0 dB | 80.58 ± 0.13 | 88.45 ± 0.45 | 70.04 ± 1.98 | 83.37 ± 0.37 |
| Unseen, 20 dB | 95.16 ± 0.05 | 94.68 ± 0.26 | 92.60 ± 0.06 | 91.69 ± 0.75 |
| Unseen, 10 dB | 93.20 ± 0.20 | 93.27 ± 0.33 | 89.26 ± 0.36 | 88.78 ± 1.63 |
| Unseen, 5 dB | 90.21 ± 0.23 | 91.51 ± 0.47 | 84.31 ± 1.56 | 85.73 ± 1.65 |
| Unseen, 0 dB | 82.40 ± 0.42 | 87.88 ± 0.58 | 72.15 ± 4.00 | 79.59 ± 1.46 |

- **Strong noise (0 dB):** noise training improves both models, on seen and unseen noise.
- **Clean audio:** noise training lowers accuracy by 0.9 points (res8) and 1.5 points (DS-CNN).
- **Mild unseen noise:** no benefit at 20 dB (slightly lower), and differences at 10 dB are within the spread.
- res8 is more accurate than DS-CNN in every test with the same recipe, but it is larger (110,927 vs 23,260 parameters).

### Notes
- Three of the four seed 0 runs (res8 original, res8 noise-trained, DS-CNN original) were measured on Colab;
  their accuracies are stored in `scripts/run_seeds.py`. The other nine runs were trained on one Windows PC.
- "Seen" noise is dishes, miaowing, pink and white noise. "Unseen" is exercise bike and running tap. These two are
  unseen only for the noise-trained models: the original recipe uses all six noise files at low volume.
- With only 3 seeds, small differences should be read with caution.
