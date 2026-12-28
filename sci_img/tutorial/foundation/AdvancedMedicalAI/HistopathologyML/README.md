# Machine Learning for Histopathology: From Tissue Biology to Foundation Models

**A tutorial-first course of 19 short notebooks, from what a pathologist does to UNI and Virchow 2.**

The destination is the pipeline behind every current computational-pathology paper: **tissue mask → tiles → frozen foundation encoder → attention-MIL head**, validated at a hospital the model has never seen. The course builds it from the biology up: what tissue is and how it becomes a stained glass slide, why a slide is cut into patches, the physics of the two dyes and how to unmix them, patch classifiers and their honest metrics, site shift and its remedies, multiple-instance learning from slide labels, and finally pathology foundation models (UNI, UNI2-h, Virchow 2) as frozen encoders.

- **19 self-contained Jupyter notebooks** in 8 concept folders, each 45–60 minutes with experiments, exercises and an exit ticket. Every notebook carries the functions it needs: no helper package and no `.py` files, so a single notebook can be uploaded to Google Colab on its own.
- **Real data:** 107,000 H&E patches of colorectal tissue from **two hospitals** (PathMNIST, built from NCT-CRC-HE-100K and CRC-VAL-HE-7K, Kather *et al.* 2019), one ≈ 206 MB download. A **synthetic fallback** keeps every cell running offline.
- **Everything from scratch and checked against a known truth:** Macenko stain deconvolution against planted stain vectors, stain augmentation with an exact identity test, attention-MIL against hidden instance labels.
- **CPU-friendly:** the whole course runs on a laptop CPU in about 40 minutes (the three CNN trainings are cached and reused). A Colab T4 trains on three times more data and embeds larger subsets with the foundation models.
- **Foundation models for real:** the exact `timm` loading calls from the UNI, UNI2-h and Virchow 2 model cards, with a public DINO ViT-S/16 fallback for readers without Hugging Face access, so that the code path is identical.

> **Research and education only.** The models are deliberately small and the patches tiny (28 × 28 px). Nothing in this course is a validated diagnostic tool. The foundation models are licensed for non-commercial research (CC BY-NC-ND 4.0) and must be accessed through their Hugging Face pages.

## Start in five minutes

```bash
pip install -r requirements.txt            # numpy, matplotlib, scikit-learn, medmnist, torch, jupyterlab (+ timm for Stage 06)
jupyter lab
```

Open `00_pathology_basics/01_what_is_pathology.ipynb` and run the cells from top to bottom. Three things happen on the way through:

1. The first notebook that needs data downloads PathMNIST into `data/` next to `COURSE_MAP.md`.
2. The first notebook that trains the CNN caches its weights in `cache/`.
3. Later notebooks reload both in seconds.

Both folders are git-ignored.

**Google Colab:** upload any single notebook, or clone the repository and open the notebooks in place. Each notebook installs what it is missing. Select a T4 runtime for Stages 03–06 if you want the larger training sets.

**Foundation models (Stage 06):** request access to [UNI](https://huggingface.co/MahmoodLab/UNI) or [Virchow 2](https://huggingface.co/paige-ai/Virchow2) with an institutional e-mail, then `huggingface-cli login` (or set `HF_TOKEN`) before starting the notebook. Without access the notebooks use a public ImageNet DINO ViT-S/16 and say so.

## Curriculum structure

| Stage | Folder | Notebooks | What you learn |
|---|---|---:|---|
| Pathology basics | `00_pathology_basics` | 3 | What pathology is. Tissue → slide → pixels. The four tissue types and the colon wall. What cancer is biologically. Reading an H&E image like a pathologist. The three kinds of label |
| Digital slides | `01_digital_slides` | 2 | Whole-slide images and pyramids. Tissue masks and tiling on a toy slide. Patient-level splits. Covariate vs label shift. The site-signature test |
| Stain physics | `02_stain_physics` | 3 | Beer–Lambert and optical density. Macenko stain deconvolution from scratch with a planted-truth check. Stain normalisation (with the right control) and stain augmentation (with an identity test) |
| Patch classification | `03_patch_classification` | 3 | A twelve-feature logistic-regression baseline. A small CNN with a hand-written training loop. Reading the confusion matrix with the biology. Decomposing the other-hospital drop |
| Site shift | `04_site_shift` | 2 | Measuring site shift three ways, including whether the CNN's own embeddings reveal the hospital. A four-arm controlled experiment: raw, test-only normalisation, full normalisation, stain augmentation |
| Multiple-instance learning | `05_multiple_instance_learning` | 2 | Bags of real patches with a hidden truth. Mean vs max pooling and the shrinking needle. Attention-MIL and the localisation check |
| Foundation models | `06_foundation_models` | 3 | Frozen encoders and probes. Loading and running UNI / Virchow 2 (or the public fallback), with probes and site signatures on their embeddings. Attention-MIL on foundation embeddings. The research frontier |
| Capstone | `07_capstone` | 1 | An external-validation report with bootstrap intervals, per-site tables and a limitations section, judged against clinical reporting guidelines |

See [COURSE_MAP.md](COURSE_MAP.md) for an ordered, clickable listing of all 19 notebooks with their core questions.

## What every notebook contains

1. The core question, concept and motivation, key vocabulary and the learning goal.
2. A setup cell and a **toolkit** cell with the functions the lesson uses (identical across the course).
3. Three **guided experiments**, each followed by *what you should see*.
4. Two **independent exercises** designed for modification and reflection.
5. An **exit ticket** checking conceptual understanding.
6. Further reading: the papers behind the lesson and the course map.

Exercise solutions are intentionally not filled in. The experiments run without the exercises being completed.

## Scientific centre of the course

An H&E pixel is an exponential of the dye amounts (Beer–Lambert). Its **optical density** is linear in them and lies on a plane spanned by the two stain vectors:

$$\mathrm{OD} = -\log\frac{I}{I_0}, \qquad \mathbf{od} = c_H\,\mathbf{s}_H + c_E\,\mathbf{s}_E = \mathbf{M}^\top\mathbf{c}.$$

The **Macenko method** estimates $\mathbf{M}$ from the image as the robust extreme angles of the OD cloud in its principal plane, which makes the lab's colours *measurable* (the angle between two hospitals' stain vectors), *removable* (normalisation) and *randomisable* (augmentation). A slide-level label is learned from a bag of patch embeddings by **attention-based MIL**,

$$a_i = \frac{\exp\big(\mathbf{w}^\top\tanh(\mathbf{V}\mathbf{h}_i)\big)}{\sum_j \exp\big(\mathbf{w}^\top\tanh(\mathbf{V}\mathbf{h}_j)\big)}, \qquad \mathbf{z} = \sum_i a_i\,\mathbf{h}_i,$$

whose weights are an *explanation of the decision, not an instance classifier*: the course checks them against a hidden truth, and shows when max pooling localises more sharply. The embeddings $\mathbf{h}_i$ come first from a CNN trained in the course and then from a **pathology foundation model**, which changes the economics of the field: an archive is embedded once, and scarce labels are spent on small heads.

## Measured results (CPU settings: 30 k training patches, 4 epochs, seed 0)

| Experiment | Result |
|---|---|
| Macenko recovers planted stain vectors | within 1° |
| Stain-augmentation identity test | exact (3 × 10⁻⁸) |
| Twelve-feature baseline, hospital A / B | accuracy 0.76 / 0.79, macro-F1 0.76 / 0.74 (label shift: accuracy up, macro-F1 down) |
| CNN, hospital A / B | accuracy 0.93 / 0.82 |
| Label-shift decomposition | reweighting hospital B to A's class mix *lowers* the CNN's accuracy (0.82 → 0.77): the whole gap is covariate shift |
| Site-signature AUROC, class-balanced (raw pixels / 12 features / CNN embedding) | 0.56 / 0.61 / 0.86: the trained network sharpens the hospital signature |
| Test-only normalisation (the common mistake) | 0.57 at hospital B |
| Train-and-test normalisation / stain augmentation | 0.81 / 0.85 at hospital B. Augmentation at no cost at home, normalisation costs 2 points at home |
| Attention-MIL on CNN embeddings, other-hospital bags | bag AUROC 0.99 (max pooling 1.00). Median instance-localisation AUROC 0.89 (max pooling 1.00) |
| Linear probe on a frozen public ViT-S/16 stand-in, hospital A / B | accuracy 0.91 / 0.88, versus 0.92 / 0.79 for the course CNN's embedding |

The foundation-model rows depend on which model you can access. The notebooks print them.

## Suggested checkpoints

- **After Stage 00:** name the four tissue types, place the nine classes among them, and explain what turns an adenoma into a carcinoma.
- **After Stage 02:** derive optical density, list the four Macenko steps, and explain why normalising only the test set is wrong.
- **After Stage 04:** report the CNN's A→B gap and the site-signature AUROC of its embeddings, and say which number worries you more.
- **After Stage 05:** write the attention-pooling formula and describe the hidden-truth check.
- **After Stage 06:** describe how a Virchow 2 tile embedding is assembled from the output tokens, and whether its embeddings reveal the hospital.
- **After the capstone:** list three claims your report supports and three it cannot.

## Dataset and model scope

| Artifact | Included? | What it supports |
|---|---|---|
| PathMNIST (28 px, two hospitals, 9 classes) | Downloaded at run time (CC BY 4.0) | every stage |
| Synthetic H&E-like patches | Yes (fallback generator) | every cell runs offline, figures then illustrative only |
| Toy whole-slide image (mosaic of real patches) | Yes | pyramid, tissue mask, tiling |
| CNN weights, embeddings | Cached locally, git-ignored | reuse across notebooks |
| UNI, UNI2-h, Virchow 2 | Gated on Hugging Face, loaded if you have access | Stage 06 |
| Public DINO ViT-S/16 (ImageNet) | Downloaded at run time | Stage 06 fallback, *not* a pathology model |
| Full-resolution NCT-CRC-HE-100K, CAMELYON, PANDA, TCGA | No | suggested as next steps in Stage 06 |

## Papers and references

- Kather, J. N. *et al.* (2019). Predicting survival from colorectal cancer histology slides using deep learning. *PLOS Medicine* 16(1), e1002730.
- Yang, J. *et al.* (2023). MedMNIST v2. *Scientific Data* 10, 41.
- Ruifrok, A. C. & Johnston, D. A. (2001). Quantification of histochemical staining by color deconvolution. *Anal. Quant. Cytol. Histol.* 23(4), 291–299.
- Macenko, M. *et al.* (2009). A method for normalizing histology slides for quantitative analysis. *IEEE ISBI*, 1107–1110.
- Tellez, D. *et al.* (2019). Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology. *Medical Image Analysis* 58, 101544.
- Howard, F. M. *et al.* (2021). The impact of site-specific digital histology signatures on deep learning model accuracy and bias. *Nature Communications* 12, 4423.
- Ilse, M., Tomczak, J. M. & Welling, M. (2018). Attention-based deep multiple instance learning. *ICML*.
- Campanella, G. *et al.* (2019). Clinical-grade computational pathology using weakly supervised deep learning on whole slide images. *Nature Medicine* 25, 1301–1309.
- Lu, M. Y. *et al.* (2021). Data-efficient and weakly supervised computational pathology on whole-slide images (CLAM). *Nature BME* 5, 555–570.
- Oquab, M. *et al.* (2023). DINOv2: learning robust visual features without supervision. *arXiv:2304.07193*.
- Chen, R. J. *et al.* (2024). Towards a general-purpose foundation model for computational pathology (UNI). *Nature Medicine* 30, 850–862.
- Zimmermann, E. *et al.* (2024). Virchow2: scaling self-supervised mixed-magnification models in pathology. *arXiv:2408.00738*.
- Xu, H. *et al.* (2024). A whole-slide foundation model for digital pathology from real-world data (Prov-GigaPath). *Nature* 630, 181–188.

## License and attribution

Teaching material written for the Xu Lab education portal. PathMNIST and the Kather *et al.* data are CC BY 4.0. UNI, UNI2-h and Virchow 2 are CC BY-NC-ND 4.0 and are not redistributed here. Cite the original papers when using the methods.
