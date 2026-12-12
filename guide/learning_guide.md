Below is a good learning guide for the Xu Lab `edu` tutorials. I would treat the repo as a **hands-on notebook course** in scientific image analysis, biomedical AI, and cryo-EM. The repo’s top-level folders are `sci_img`, `cryoem`, and `guide`, and GitHub reports the repo as entirely Jupyter Notebook-based. ([GitHub][1])

## 0. How to study each notebook

Use this same workflow for every tutorial:

1. **Run the notebook once without changes.**
   Your first goal is to see the full pipeline, not to understand every detail.

2. **Rerun it section by section.**
   For each major section, write down: input data, method, output, and one assumption.

3. **Change one parameter.**
   Examples: kernel size, threshold, noise level, learning rate, number of epochs, registration method, segmentation setting.

4. **Write a short lab note.**
   For each notebook, answer: What problem does this solve? What are the inputs and outputs? What algorithm is used? What can go wrong?

The repo’s own tutorial guide says tutorials should be runnable on the Google Colab free tier, using at most a T4 GPU, and should include setup, hardware checks, dependencies, imports, data loading, theory-plus-code, and discussion/bonus questions. ([GitHub][2])

---

# Recommended learning path

## Phase 1 — Image-processing foundations

Start here:

| Order | Tutorial                         | What to learn                                                         |
| ----: | -------------------------------- | --------------------------------------------------------------------- |
|     1 | `basic_operations.ipynb`         | Images as arrays, pixels, channels, cropping, resizing, visualization |
|     2 | `11_filtering_and_histograms.ipynb` | Convolution, kernels, smoothing and noise suppression, local filters, intensity transforms |
|     3 | `14_edges_lines_and_curves.ipynb`   | Gradients, edge detection (Canny), line and curve detection (Hough)  |

`basic_operations.ipynb` is in `sci_img/tutorial/foundation/ComputationalSignalBase/PyTorchTensorBasic/`. The filtering and edge-detection material now lives in the **BiologyToBioimage** course (`sci_img/tutorial/BiologyToBioimage/notebooks/`), modules 11 and 14. ([GitHub][3])

**Goal after Phase 1:**
You should be able to explain what an image filter does, why convolution is useful, and why edge detection is sensitive to noise.

---

## Phase 2 — Features, geometry, and frequency

Then study:

| Order | Tutorial                                    | What to learn                                                    |
| ----: | ------------------------------------------- | ---------------------------------------------------------------- |
|     4 | `corner_detection_tutorial.ipynb`           | Detecting key points and local image structure                   |
|     5 | `12_frequency_domain_and_scale.ipynb`       | Multi-scale analysis, image pyramids, frequency-domain intuition |

`corner_detection_tutorial.ipynb` is in `sci_img/tutorial/foundation/ComputationalSignalBase/CornerDetection/`. Lines and curves are covered by module 14 above, and the frequency-domain notebook is module 12 of **BiologyToBioimage**. ([GitHub][3])

**Goal after Phase 2:**
You should understand how to move from raw pixels to higher-level structures: edges, corners, lines, curves, scales, and frequencies.

---

## Phase 3 — Image alignment and registration

Next:

| Order | Tutorial                              | What to learn                             |
| ----: | ------------------------------------- | ----------------------------------------- |
|     6 | `image_translation.ipynb`             | Simple image shifts and alignment         |
|     7 | `image_registration.ipynb`            | General image registration                |
|     8 | `multimodal_image_registration.ipynb` | Aligning images from different modalities |

These registration-related notebooks are listed in the scientific image tutorial folder. ([GitHub][3])

**Goal after Phase 3:**
You should be able to explain the difference between simple translation, general registration, and multimodal registration. This is important for biomedical imaging because different scans, channels, time points, or modalities often need to be aligned before analysis.

---

## Phase 4 — Segmentation, detection, and tracking

Then move to the core bioimage-analysis tasks:

| Order | Tutorial                          | What to learn                                    |
| ----: | --------------------------------- | ------------------------------------------------ |
|     9 | `18_segmentation_classical.ipynb` | Classical/geometric segmentation                 |
|    10 | `19_segmentation_deep.ipynb`      | Deep-learning segmentation                       |
|    11 | `object_detection.ipynb`          | Locating objects instead of labeling every pixel |
|    12 | `lap_laptrack.ipynb`              | Tracking objects across frames                   |

The two segmentation notebooks are modules 18 and 19 of **BiologyToBioimage** (`sci_img/tutorial/BiologyToBioimage/notebooks/`). The detection and tracking notebooks are in `sci_img/tutorial/foundation/SpatialPerceptionAnalysis/ObjectDetectTracking/`. ([GitHub][3])

**Goal after Phase 4:**
You should be able to design a simple bioimage pipeline:

**preprocess image → segment/detect objects → extract measurements → track objects over time → summarize results**

---

## Phase 5 — Machine learning for images

Now study the ML-focused notebooks:

| Order | Tutorial                                   | What to learn                               |
| ----: | ------------------------------------------ | ------------------------------------------- |
|    13 | `introduction_to_pytorch.ipynb`            | Tensors, models, training loops, GPU basics |
|    14 | `17_dimensionality_reduction_and_reconstruction.ipynb` | Latent spaces, compression, reconstruction  |
|    15 | `15_classical_feature_based_classification.ipynb` | Feature-based classification                |

`introduction_to_pytorch.ipynb` is in `sci_img/tutorial/foundation/ComputationalSignalBase/PyTorchTensorBasic/`. The dimension-reduction and feature-based classification notebooks are modules 17 and 15 of **BiologyToBioimage** (`sci_img/tutorial/BiologyToBioimage/notebooks/`). ([GitHub][3])

**Goal after Phase 5:**
You should be able to distinguish these tasks:

* **Classification:** assign a label to an image/object.
* **Segmentation:** label pixels or regions.
* **Detection:** locate objects.
* **Tracking:** connect objects across time.
* **Reconstruction:** recover or generate image structure.

---

## Phase 6 — Applied medical AI tutorials

Then do the more applied notebooks:

| Order | Tutorial                                        | What to learn                                 |
| ----: | ----------------------------------------------- | --------------------------------------------- |
|    16 | `ai_driven_clinical_diagnostic_assistant.ipynb` | Medical/clinical AI workflow                  |
|    17 | `sb_cfm_medical_synthesis.ipynb`                | Medical image synthesis / generative modeling |
|    18 | `diffusion models.ipynb`                        | Beginner diffusion models for medical imaging |
|    19 | `academic_approach_medical_imaging_ml.ipynb`    | Rigorous dataset splitting, baseline comparisons, and avoiding data leakage |

These notebooks are in `sci_img/tutorial/foundation/AdvancedMedicalAI/`. ([GitHub][3]) The repo’s tutorial guide also recommends clear educational/clinical disclaimers for medical tutorials, including that they are for research and education, not clinical diagnosis. ([GitHub][2])

**Goal after Phase 6:**
For each applied notebook, identify:

* What is the medical or imaging task?
* What is the input?
* What is the model?
* What is the output?
* What are the limitations?
* What would make this unsafe or insufficient for real clinical use?

---

## Phase 7 — Cryo-EM tutorials

Do the cryo-EM section after the image-processing and ML foundations:

| Order | Tutorial                               | What to learn                                                      |
| ----: | -------------------------------------- | ------------------------------------------------------------------ |
|    20 | `cryoem_low_snr_tutorial.ipynb`        | Low-SNR cryo-EM data, CTF simulation, and 2-D class averaging      |
|    21 | `lowdose_em_denoising_tutorial.ipynb`  | Self-supervised denoising (Noise2Void) on low-dose EM images       |
|    22 | `cryoem_reconstruction_tutorial.ipynb` | 3-D Fourier Slice Theorem, back-projection, and EM pose estimation |
|    23 | `build_and_diagnose_tomogram.md`       | Hands-on cryo-ET tilt-series alignment and tomogram reconstruction |
|    24 | `subtomogram_averaging_tutorial.ipynb` | 3-D sub-tomogram averaging and particle picking for cryo-ET        |
|    25 | `missing_wedge_wbp_sirt_tutorial.ipynb` | Weighted Backprojection vs SIRT reconstruction algorithms and missing wedge effects |
|    26 | `motion_correction_tutorial.ipynb`     | Beam-induced whole-frame and patch-based motion correction on movie frames |
|    27 | `local_resolution_tutorial.ipynb`      | Gold-standard FSC and sliding-window local resolution estimation (ResMap/Blocres) |
|    28 | `CryoDRGN_tutorial.ipynb`              | Continuous conformational heterogeneity reconstruction with coordinate VAEs |
|    29 | `ctf_estimation_tutorial.ipynb`        | Fitting defocus from real Thon rings and phase-flip CTF correction |
|    30 | `cryoet_ml_tutorial_PR.ipynb`          | Machine learning for cryo-ET: synthetic 3D subtomograms, missing-wedge masking, and 3D CNN particle classification |

The `cryoem/tutorial` folder contains these files. ([GitHub][4])

**Goal after Phase 7:**
You should understand why cryo-EM data are difficult, why low signal-to-noise ratio matters, and how image-processing concepts such as filtering, alignment, reconstruction, and frequency-domain thinking help.

---

## Phase 8 — Machine Learning for Scientists

For statistical learning theory, probabilistic parameter estimation, high-dimensional regularization, generative/discriminative classification, tree ensembles, and trustworthy uncertainty quantification:

| Order | Tutorial                                            | What to learn                                                                                         |
| ----: | --------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
|    31 | `fundamentals of Learning & Uncertainty.ipynb`      | Supervised vs. unsupervised paradigms, probabilistic modeling, MLE vs. MAP parameter estimation       |
|    32 | `Linear regression methods.ipynb`                   | OLS, Ridge ($L_2$), and Lasso ($L_1$) regression methods and regularization paths                     |
|    33 | `Ridge_and_Lasso_for_High_Dimensional_Genomics.ipynb` | Regularization, cross-validation, and coordinate descent when $p \gg n$ in genomic applications      |
|    34 | `ridge_lasso_genomic_prediction_tutorial.ipynb`     | From-scratch genotype-to-phenotype prediction on CIMMYT wheat markers using Ridge and Lasso regression |
|    35 | `8. ML classification KNN & NB.ipynb`               | Instance-based $k$-NN, generative Gaussian Naive Bayes, and decision boundary geometry                |
|    36 | `naive_bayes_vs_logreg_tutorial.ipynb`              | Generative vs. discriminative classification from scratch, calibration curves, and feature collinearity |
|    37 | `random_forest_driver_mutation_tutorial.ipynb`      | CART decision trees, Random Forest bagging and feature decorrelation from scratch, and TCGA driver mutation classification |
|    38 | `Conformal_Prediction_for_Trustworthy_Biomedical_Models.ipynb` | Distribution-free split conformal prediction, adaptive intervals, multiclass prediction sets, and clinical distribution shift |

These tutorials are in the `ml/tutorial` folder. ([GitHub][5])

**Starting from zero?** If you are a biology student without programming, calculus or statistics, take the **BiologyToML** course (`ml/tutorial/BiologyToML/`) first: Level 1 (notebooks 00–23) builds the foundations and teaches every lecture of CMU 02-620, from regression to neural networks and model selection; Level 2 (24–43) takes the same ideas to current computational-biology research, and the capstone (44) is a project studio. The tutorials in the table above are its deep dives.

**Goal after Phase 8:**
You should understand why ordinary least squares fails in high dimensions ($p \gg n$), how Gaussian and Laplace priors correspond to Ridge and Lasso penalties, how generative and discriminative models handle correlated biological measurements, how tree ensembles reduce variance for non-linear genomic prediction, and how conformal prediction provides distribution-free finite-sample guarantees for trustworthy biomedical AI.

---

# Suggested 7-week schedule

| Week | Focus                           | Tutorials                                                                                        |
| ---: | ------------------------------- | ------------------------------------------------------------------------------------------------ |
|    1 | Image basics                    | `basic_operations`, `11_filtering_and_histograms`, `14_edges_lines_and_curves`                      |
|    2 | Features and frequency          | `corner_detection_tutorial`, `12_frequency_domain_and_scale`                                      |
|    3 | Registration                    | `image_translation`, `image_registration`, `multimodal_image_registration`                       |
|    4 | Segmentation/detection/tracking | `18_segmentation_classical`, `19_segmentation_deep`, `object_detection`, `lap_laptrack`             |
|    5 | ML for images                   | `introduction_to_pytorch`, `17_dimensionality_reduction_and_reconstruction`, `15_classical_feature_based_classification` |
|    6 | Medical AI                      | `ai_driven_clinical_diagnostic_assistant`, `sb_cfm_medical_synthesis`, `diffusion models`, `academic_approach_medical_imaging_ml` |
|    7 | Cryo-EM                         | `cryoem_low_snr_tutorial`, `lowdose_em_denoising_tutorial`, `cryoem_reconstruction_tutorial`, `build_and_diagnose_tomogram`, `subtomogram_averaging_tutorial`, `missing_wedge_wbp_sirt_tutorial`, `motion_correction_tutorial`, `local_resolution_tutorial`, `CryoDRGN_tutorial`, `ctf_estimation_tutorial`, `cryoet_ml_tutorial_PR` |

---

# Background to review while learning

You do **not** need to master all of this before starting. Review each topic when it appears:

| Topic                               | Needed for                                |
| ----------------------------------- | ----------------------------------------- |
| Python, NumPy, Matplotlib           | All notebooks                             |
| Image arrays and coordinate systems | Basic operations, filtering, segmentation |
| Linear algebra                      | Convolution, registration, reconstruction |
| Fourier/frequency intuition         | Image pyramids, cryo-EM, filtering        |
| Optimization                        | Registration, PyTorch, deep segmentation  |
| Probability and noise               | Filtering, low-SNR cryo-EM                |
| PyTorch basics                      | Deep segmentation, clinical AI, synthesis |
| Biomedical imaging concepts         | Medical AI, multimodal registration       |
| Cryo-EM basics                      | Tomogram and low-SNR tutorials            |

---

# Best way to take notes

For every tutorial, use this template:

```text
Tutorial:
Main task:
Input:
Output:
Core method:
Important parameters:
What changed when I modified a parameter?
One failure mode:
How this applies to scientific/biomedical imaging:
```

Example:

```text
Tutorial: 14_edges_lines_and_curves.ipynb
Main task: detect edges in an image
Input: grayscale or color image
Output: edge map / gradient response
Core method: convolution with edge-detection kernels
Important parameters: kernel type, smoothing, threshold
Failure mode: noise creates false edges
Application: detecting cell boundaries or structural features
```

---

# Final project idea

After finishing the tutorials, build one small end-to-end project:

**Bioimage analysis project:**
Choose a microscopy or medical image, preprocess it, segment or detect objects, extract measurements, and write a short report with figures.

A good final report would include:

1. Original image
2. Preprocessed image
3. Segmentation or detection result
4. Quantitative measurements
5. One failure case
6. One improvement idea

For a cryo-EM-focused project, use the low-SNR cryo-EM tutorial and vary the noise or filtering settings, then summarize how the reconstruction or diagnostic quality changes.

[1]: https://github.com/xulabs/edu "GitHub - xulabs/edu · GitHub"
[2]: https://raw.githubusercontent.com/xulabs/edu/main/guide/Tutorial_Creation.md "raw.githubusercontent.com"
[3]: https://github.com/xulabs/edu/tree/main/sci_img/tutorial "edu/sci_img/tutorial at main · xulabs/edu · GitHub"
[4]: https://github.com/xulabs/edu/tree/main/cryoem/tutorial "edu/cryoem/tutorial at main · xulabs/edu · GitHub"
[5]: https://github.com/xulabs/edu/tree/main/ml/tutorial "edu/ml/tutorial at main · xulabs/edu · GitHub"
