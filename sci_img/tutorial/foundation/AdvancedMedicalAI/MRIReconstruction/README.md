# MRI Reconstruction from Scratch

An MRI scanner does not take a photo. It records the Fourier transform of the body (**k-space**) a little at a time, and a computer turns that into an image. This module builds that step from zero, then asks how to scan faster by measuring less.

No physics or biology is assumed. Everything runs on a CPU, with no data download for notebooks 01-10: images are synthetic phantoms drawn by the code, plus (notebook 09) the MNI152 brain template that ships with `nilearn`. Notebook 11 downloads one scan of raw brain k-space from [M4Raw](https://huggingface.co/datasets/mylyu/M4Raw_brain) (Lyu et al., *Scientific Data* 10, 264, 2023; CC BY 4.0).

| # | Notebook | Core question |
|---|---|---|
| 1 | `01_what_mri_measures.ipynb` | What does the scanner record? |
| 2 | `02_kspace.ipynb` | What does each part of k-space contribute? |
| 3 | `03_undersampling.ipynb` | What breaks when we measure less? |
| 4 | `04_compressed_sensing.ipynb` | Can we fill the gaps without deep learning? |
| 5 | `05_small_neural_network.ipynb` | Can a network learn to do it? |
| 6 | `06_noise.ipynb` | How do scan time, detail and noise trade off? |
| 7 | `07_parallel_imaging.ipynb` | What do many antennas buy us? (SENSE) |
| 8 | `08_when_scores_mislead.ipynb` | Can a high score hide a mistake? |
| 9 | `09_real_anatomy.ipynb` | Do the methods work on a real brain template? |
| 10 | `10_capstone_comparison.ipynb` | Which method wins, and where does it fail? |
| 11 | `11_real_scanner_data.ipynb` | What happens on raw data from a real scanner? |

Each notebook explains the idea first, runs experiments with "what you should see", shows common mistakes, and ends with exercises and an exit ticket with hidden answers. Each one is self-contained. Notebooks 05, 09, 10 and 11 use two small networks and cache them in `cache/`.

## Run
```bash
pip install -r requirements.txt
jupyter lab
```

## Measured results
Mean PSNR in dB (standard deviation) on 50 test phantoms. Higher is better. Networks were trained at 4x only. Network results can differ by about 1 dB between machines.

| Method | 3x | 4x | 6x |
|---|---|---|---|
| Zero-filled | 18.7 (0.6) | 17.2 (0.5) | 15.6 (0.5) |
| Compressed sensing | 28.4 (1.6) | 22.9 (1.0) | 17.6 (0.7) |
| CNN | 26.5 (1.2) | 25.6 (1.4) | 20.8 (1.5) |
| CNN + data consistency | 35.5 (1.5) | 33.7 (1.7) | 28.6 (2.5) |

On a small bright spot added to each test image (4x), mean absolute error inside the lesion was 0.12 (CNN + data consistency), 0.18 (compressed sensing), 0.27 (CNN) and 0.28 (zero-filled). The plain CNN beats compressed sensing on PSNR at 4x but is worse on the lesion.

## On real anatomy the ranking flips
16 slices of the MNI152 template at 4x, simulated k-space, networks trained on phantoms only:

| Zero-filled | Compressed sensing | CNN | CNN + data consistency |
|---|---|---|---|
| 22.5 | 27.4 | 22.3 | 23.9 |

## On real scanner data
One M4Raw T1-weighted scan, 7 slices, 84 of its 195 recorded rows kept (2.3x), networks trained on phantoms only:

| Zero-filled | Compressed sensing | CNN | CNN + data consistency |
|---|---|---|---|
| 28.9 | 30.3 | 16.5 | 29.4 |

The reference is the image from all recorded rows. The plain CNN fails on this data.

## Limits
Notebooks 01-10 use 64 x 64 images and simulated k-space. In all notebooks: no motion, one training seed. Compressed sensing runs for 200 iterations; more iterations improve it by about 1 dB at 3x and 4x. The template is an average of 152 people, smoother than a single scan. One real scan says nothing about clinical use.
