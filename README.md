# DL-13: Voice Command Recognition for Smart Devices

Keyword spotting on Google Speech Commands V2 (10 commands + unknown + silence). We reproduce three papers, measure how much accuracy the models lose at controlled noise levels, and test two fixes.

| Paper | Model here |
|---|---|
| Tang & Lin 2018, arXiv:1710.10361 | `res8` (110,927 parameters) |
| Zhang et al. 2017, arXiv:1711.07128 | `dscnn` (23,260) |
| Berg et al. 2021, arXiv:2104.00769 | `kwt1` (609,692) |

## Main result (test accuracy %, mean ± standard deviation over 3 seeds)

| Test | res8 original | res8 noise-trained | DS-CNN original | DS-CNN noise-trained |
|---|---|---|---|---|
| Clean | 96.18 ± 0.14 | 95.31 ± 0.26 | 94.09 ± 0.32 | 92.62 ± 0.44 |
| Known noise, 20 dB | 94.86 ± 0.11 | 95.07 ± 0.19 | 91.62 ± 0.39 | 92.85 ± 0.16 |
| Known noise, 10 dB | 92.54 ± 0.36 | 93.68 ± 0.20 | 87.59 ± 0.68 | 91.00 ± 0.05 |
| Known noise, 5 dB | 89.57 ± 0.36 | 91.97 ± 0.27 | 82.23 ± 1.03 | 88.67 ± 0.38 |
| Known noise, 0 dB | 80.58 ± 0.13 | 88.45 ± 0.45 | 70.04 ± 1.98 | 83.37 ± 0.37 |
| New noise, 20 dB | 95.16 ± 0.05 | 94.68 ± 0.26 | 92.60 ± 0.06 | 91.69 ± 0.75 |
| New noise, 10 dB | 93.20 ± 0.20 | 93.27 ± 0.33 | 89.26 ± 0.36 | 88.78 ± 1.63 |
| New noise, 5 dB | 90.21 ± 0.23 | 91.51 ± 0.47 | 84.31 ± 1.56 | 85.73 ± 1.65 |
| New noise, 0 dB | 82.40 ± 0.42 | 87.88 ± 0.58 | 72.15 ± 4.00 | 79.59 ± 1.46 |

- **Noise training** mixes noise into the training audio at a random SNR of 0 to 20 dB. At 0 dB, every noise-trained run beat every original run, for both models and both kinds of noise. It adds no parameters and costs 0.9 (res8) and 1.5 (DS-CNN) points on clean audio.
- **Denoising autoencoder (one seed):** hurt every model when trained separately. Trained jointly, it helped DS-CNN on known noise only.
- **KWT-1 (one seed, original recipe):** 97.14 clean, 86.05 at 0 dB new noise.
- Known noise (`seen` in the files): dishes, miaowing, pink, white. New noise (`unseen`): exercise bike, running tap. The noise-trained models and the autoencoder never hear the new noise in training; the original recipe does hear it at low volume.
- Mild new noise (10 to 20 dB): no benefit. With only 3 seeds, read small differences with caution.
- Files: `results/summary.csv` (3 seeds), one JSON file per run, and `run_log.txt`. Autoencoder and KWT-1: `results/seed0_accuracy.csv`. In that file the noise-trained DS-CNN used 20 epochs; the 3-seed runs used 30.

## Structure

```
src/labels.py, index.py    12 classes; official train/val/test split
src/dataset.py             MFCC features (1x40x98), augmentation, noise mixing at a set SNR
src/models.py              res8, DS-CNN, KWT-1
src/dae.py                 denoising autoencoder
src/train.py               original recipes
src/evaluate.py            accuracy
src/download.py            dataset download
scripts/train_joint.py     noise training (--no-dae) and joint autoencoder training
scripts/train_dae.py       separate autoencoder
scripts/eval_noise.py      test on clean audio and at 20, 10, 5, 0 dB
scripts/run_seeds.py       final experiment over 3 seeds, with a summary table
scripts/check_data.py      class counts and example plots
tests/test_index.py        split test
```

## Setup

Run everything from the main folder of the repo. An NVIDIA GPU is recommended.

```
pip install -r requirements.txt
python -m src.download --out data/speech_commands_v0.02
python -m tests.test_index
python -m scripts.check_data
```

## Pipeline

```
download.py -> index.py (split) -> dataset.py (noise + MFCC) -> train.py or train_joint.py -> eval_noise.py
                                                                       `------ run_seeds.py runs both ------'
```

Training keeps the epoch with the best validation accuracy. The test set is used only at the end.

## Reproduce

```
# 1. Original recipes (add --silence-zero-prob 0.25 so training includes true silence)
python -m src.train --model res8  --silence-zero-prob 0.25
python -m src.train --model dscnn --silence-zero-prob 0.25
python -m src.train --model kwt1  --silence-zero-prob 0.25 --epochs 40

# 2. Noise training (our change)
python -m scripts.train_joint --model res8  --no-dae --epochs 26
python -m scripts.train_joint --model dscnn --no-dae --epochs 30

# 3. Autoencoder experiments: separate, then joint
python -m scripts.train_dae
python -m scripts.train_joint --model res8  --epochs 26
python -m scripts.train_joint --model dscnn --epochs 20

# 4. Noise tests
python -m scripts.eval_noise --ckpt checkpoints/res8_seed0_sz.pt
python -m scripts.eval_noise --ckpt checkpoints/res8_seed0_sz.pt --dae checkpoints/dae_ch8_seed0.pt
python -m scripts.eval_noise --ckpt checkpoints/res8_pairs_seed0.pt
python -m scripts.eval_noise --ckpt checkpoints/res8_joint_seed0.pt --dae checkpoints/dae_res8_joint_seed0.pt

# 5. The final experiment: 3 seeds and the results table. About 2.5 hours on a GTX 1650;
#    finished runs are skipped. If memory runs out, add --workers 2
python -m scripts.run_seeds
```

## Differences from the papers

- All models use Speech Commands V2; papers 1 and 2 used V1.
- All models use 40 MFCC values and input batch normalization; DS-CNN in the paper used 10.
- KWT-1 is trained for 40 epochs (about 1.5M examples instead of 12M), without distillation.
- Three of the four seed 0 runs were trained on Colab and their accuracies are stored in `scripts/run_seeds.py`; the other nine runs were trained on one Windows PC.
