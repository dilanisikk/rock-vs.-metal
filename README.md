# rock-vs.-metal

![Rock vs Metal: vintage gig posters and ticket stubs for Pearl Jam, Alice in Chains, Metallica, Dream Theater and Pantera](images/cover.jpg)

Music genre classification is a core task in Music Information Retrieval (MIR). By distinguishing two genres from the GTZAN collection, this project exercises the full DSP pipeline taught in EEE 4531: loading and inspecting audio, extracting time-frequency features, and comparing the discriminative power of different feature sets and classifiers.

**EEE 4531 Digital Signal Processing · Term Project · Fall 2026–2027**
Bora Çetin · Dilan Işık · Emre Dağlı

▶ **Code (Google Colab):** [rock_vs_metal_classification](https://colab.research.google.com/drive/1qiHHMOxl_DqoknqMaK8Yl75CyoUly4OI)

---

## Contents
1. [Goal and dataset](#1-goal-and-dataset)
2. [Pipeline](#2-pipeline)
3. [Stage 1: Preprocessing](#3-stage-1-preprocessing)
4. [Stage 1: Signal inspection](#4-stage-1-signal-inspection)
5. [Stage 2: Feature extraction](#5-stage-2-feature-extraction)
6. [Stage 2: Feature distributions](#6-stage-2-feature-distributions)
7. [Stage 3: Classification setup](#7-stage-3-classification-setup)
8. [Stage 3: Results](#8-stage-3-results)
9. [Why SVM + Set B wins](#9-why-svm--set-b-wins)
10. [Conclusion](#10-conclusion)
11. [How to run](#11-how-to-run)
12. [Limitations and future work](#12-limitations-and-future-work)

---

## 1. Goal and dataset

**Can DSP features separate two genres that sound alike?**

| | |
|---|---|
| **Dataset** | GTZAN, `rock` and `metal` folders |
| **Clips** | 200 (100 rock + 100 metal), balanced, so no resampling is needed |
| **Format** | 30 s per clip, mono `.wav`, 22,050 Hz → Nyquist frequency 11,025 Hz |
| **Difficulty** | Listed as a *hard* pair in the brief: same instruments, same tempo range, both guitar driven, low spectral contrast between the genres |

## 2. Pipeline

From audio to a genre label in five steps:

| Step | What happens |
|---|---|
| **1 · Load** | `librosa`, mono, 22,050 Hz |
| **2 · Preprocess** | DC removal, peak normalisation, 3 s frames |
| **3 · Features** | Set A: MFCC (39) · Set B: spectral (24) |
| **4 · Classify** | KNN (k = 5) and SVM (RBF) on each set |
| **5 · Evaluate** | Accuracy, precision, recall, F1, confusion matrix |

All feature extraction and classification runs in Python (`librosa`, `scikit-learn`) on Google Colab. Selected clips were also inspected visually in MATLAB Signal Analyzer.

## 3. Stage 1: Preprocessing

Every clip is centred, scaled and cut into 3 s frames:

1. **Load** each `.wav` with `librosa` (mono, 22,050 Hz).
2. **DC removal:** subtract the clip's mean. The mean is the DFT's 0 Hz bin (X[0] = Σ x[n]), so this removes the 0 Hz component before any spectrum is computed.
3. **Peak normalisation:** scale so that max |x[n]| = 1. This removes loudness differences from mastering. It only multiplies the signal by a constant, so the spectral shape does not change.
4. **Segmentation:** non-overlapping 3 s frames (3 s × 22,050 Hz = 66,150 samples). A 30 s clip gives 10 frames; an incomplete tail is dropped.

**Result: 1,999 frames** (1,000 metal, 999 rock). `rock.00038` is slightly shorter than 30 s, so its last frame was dropped.

Why 3 s frames? They give ten times more examples than whole clips, and they are long enough to capture rhythm and timbre while still describing short-time statistics.

## 4. Stage 1: Signal inspection

Three clips per genre were exported as `.wav` / `.mat` and inspected in MATLAB Signal Analyzer: full 30 s clip and its first 3 s frame.

### Waveforms

| Rock | Metal |
|---|---|
| ![Waveforms of rock.00003, rock.00014 and rock.00081: full clip and first 3 s frame](images/rock_waveforms.jpg) | ![Waveforms of metal.00031, metal.00035 and metal.00094: full clip and first 3 s frame](images/metal_waveforms.jpg) |

**Rock** is dynamic: individual drum hits show as sharp peaks with quieter gaps between them. **Metal** is a dense block that stays close to full scale almost all the time, a sign of heavy compression.

### Spectrograms

| Rock | Metal |
|---|---|
| ![Spectrograms of rock.00003, rock.00014 and rock.00081](images/rock_spectrograms.jpg) | ![Spectrograms of metal.00031, metal.00035 and metal.00094](images/metal_spectrograms.jpg) |

A spectrogram is the magnitude of the STFT in dB: time on the horizontal axis, frequency on the vertical axis (normalised, 1.0 = 11,025 Hz), colour = energy.

* **Rock:** drum hits appear as thin vertical stripes, with dark gaps between them; energy is concentrated at low frequencies.
* **Metal:** strong energy all the way up to high frequencies, with very few gaps. Distorted guitars add many harmonics and fill the spectrum.
* **But:** `metal.00094` has quiet, stop-start passages that look like rock. **A single 3 s frame does not always reveal the genre**, and this overlap shows up again in the confusion matrices.

## 5. Stage 2: Feature extraction

Two independent feature sets are computed for every 3 s frame.

**STFT settings (both sets):** 2,048-point Hann window (93 ms), hop 512 (23 ms, 75 % overlap), 130 windows per frame, bin spacing 22,050 / 2,048 ≈ 10.8 Hz. Each feature is averaged over the 130 windows, giving one vector per 3 s frame.

| Set | Features | Count |
|---|---|---|
| **A: MFCC** | 13 MFCCs + 13 delta + 13 delta-delta | **39** |
| **B: Spectral and energy** | spectral centroid, bandwidth, 85 % roll-off, zero-crossing rate, RMS energy, spectral contrast (7 bands), chroma (12 pitch classes) | **24** |

**MFCC chain:** FFT → 128 mel filters → log energy → DCT → first 13 coefficients. The low coefficients describe the spectral envelope (timbre). Deltas are computed by convolving each MFCC track with a 9-point FIR differentiator over time.

**Set B, briefly:**
* *Centroid*: energy-weighted mean frequency ("brightness").
* *Bandwidth*: spread of the spectrum around the centroid.
* *Roll-off*: frequency below which 85 % of the energy lies.
* *Zero-crossing rate*: how often the signal changes sign; high for noisy or distorted sound.
* *RMS*: average energy.
* *Spectral contrast*: dB difference between peaks and valleys in each octave band.
* *Chroma*: energy in each of the 12 pitch classes.

**Feature matrices:** 1,999 × 39 and 1,999 × 24 at frame level; 200 × 78 and 200 × 48 at clip level (mean + standard deviation of each feature).

## 6. Stage 2: Feature distributions

**The genres overlap, but their centres shift.**

![Feature Set A: box plots of the 13 MFCCs for rock vs metal frames](images/setA_mfcc_boxplots.png)

![Feature Set B: histograms of six spectral and energy features for rock vs metal frames](images/setB_spectral_histograms.jpg)

Effect size d = difference of the means divided by the pooled standard deviation; |d| > 1 is a large shift.

| Feature | Cohen's d | Meaning |
|---|---|---|
| Spectral contrast, band 5 | **−1.58** | Lower in metal: distortion fills the gaps between spectral peaks |
| MFCC 4 | **1.43** | The middle 50 % of rock and metal frames do not overlap |
| MFCC 12 | **1.38** | Same as MFCC 4 |
| Bandwidth, deltas | **≈ 0** | Carry almost no genre information |

Metal is also brighter: higher spectral centroid (≈ 2,606 Hz vs 2,246 Hz) and higher zero-crossing rate (0.146 vs 0.108). **No single feature separates the genres**, so the classifier has to combine several.

## 7. Stage 3: Classification setup

**2 classifiers × 2 feature sets, tested on songs the model has never heard.**

* **Split by clip, not by frame:** 80 / 20 stratified, `random_state = 42` → 160 training clips, 40 test clips (400 test frames). All frames of a song stay on the same side, so there is no leakage between training and test data.
* **Standardised features:** `StandardScaler` fitted on the training set only. KNN distances and the RBF kernel are scale sensitive; without scaling, the centroid (≈ 2,000 Hz) would swamp the ZCR (≈ 0.1).
* **KNN, k = 5:** majority label of the 5 nearest training frames, Euclidean distance.
* **SVM, RBF kernel:** non-linear maximum-margin boundary, C = 1, γ = `"scale"`.
* **Extras:** a song's label by majority vote of its 10 frames, and 5-fold cross-validation grouped by clip (every song is tested exactly once).

## 8. Stage 3: Results

**SVM + Set B is the best combination.**

| Classifier + feature set | Accuracy | Precision | Recall | F1 (macro) | Clip (vote) | 5-fold CV |
|---|---|---|---|---|---|---|
| KNN (k = 5) + Set A (MFCC) | 85.5 % | 85.6 % | 85.5 % | 85.5 % | 92.5 % | 82.5 ± 1.1 % |
| SVM (RBF) + Set A (MFCC) | 86.5 % | 87.5 % | 86.5 % | 86.4 % | 92.5 % | 89.8 ± 1.5 % |
| KNN (k = 5) + Set B (spectral) | 88.8 % | 89.3 % | 88.8 % | 88.7 % | 92.5 % | 87.4 ± 1.8 % |
| ⭐ **SVM (RBF) + Set B (spectral)** | **90.2 %** | **90.5 %** | **90.2 %** | **90.2 %** | **95.0 %** | **89.2 ± 1.0 %** |

Test set: 40 clips / 400 frames. Precision, recall and F1 are macro averaged. Results are identical across runs (`random_state = 42`). With majority voting, **38 of 40 test songs** are classified correctly.

![Test-set accuracy and macro F1 for the four classifier and feature-set combinations](images/accuracy_f1_chart.png)

### Confusion matrices

![Confusion matrices of the four combinations on the 400 test frames](images/confusion_matrices.png)

**Most errors are metal heard as rock.** With the best model, 28 metal frames are predicted as rock and only 11 rock frames as metal. These are the quiet, stop-start passages of metal songs, the same overlap seen in the spectrograms (`metal.00094`). Majority voting over a clip's 10 frames fixes most of them: 90.2 % per frame, 95 % per song.

## 9. Why SVM + Set B wins

* **SVM > KNN.** KNN weights every feature equally. In Set A, 26 of the 39 features (deltas and delta-deltas) are close to zero after averaging over 3 s, so they add noise to the distance. The RBF-SVM learns a non-linear boundary and is less affected by uninformative dimensions.
* **Set B > Set A on the test set.** Set B holds the strongest single features (spectral contrast bands 3–5, ZCR and centroid), which measure exactly the bright, dense, distorted sound of metal.
* **Caveat.** In 5-fold CV, SVM + Set A (89.8 %) and SVM + Set B (89.2 %) are within one standard deviation. With only 40 test songs the A vs B gap is small; SVM over KNN is the robust finding.

## 10. Conclusion

**A "hard" pair, separated at 95 % per song.**

* Metal is denser, brighter and less dynamic than rock, visible in the spectrograms and confirmed by the features.
* No single feature separates the genres; spectral contrast and mid-range MFCCs come closest.
* Best model: **SVM (RBF) + Set B**, 90.2 % F1 per frame and 95 % per song.
* Remaining errors: quiet metal passages that sound like rock.

## 11. How to run

1. Open the [Colab notebook](https://colab.research.google.com/drive/1qiHHMOxl_DqoknqMaK8Yl75CyoUly4OI).
2. *Optional, faster:* upload `frame_features.csv` (from the feature-extraction notebook) to the Colab Files panel. Without it, the notebook downloads GTZAN through `kagglehub` and extracts the features itself (about 10 minutes).
3. **Runtime → Run all.** The last cell (classify your own file) waits for an upload; cancel it if you do not need it.
4. **Live demo:** `demo_test_clip()` picks a random test song, plays it, predicts every 3 s frame and shows the majority vote. Pass a name to choose one, e.g. `demo_test_clip("metal.00035.wav")`.

Main libraries: `librosa`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `kagglehub`.

## 12. Limitations and future work

* **Small test set:** 40 songs, so one song changes accuracy by 2.5 points. Grouped 5-fold CV is reported to compensate.
* **GTZAN artefacts:** the dataset is known to contain repeated artists and some duplicated or mislabelled clips. We split by song, not by artist, which may make the results slightly optimistic.
* **Next steps:** combine Set A and Set B, summarise deltas by their standard deviation instead of their mean, tune k, C and γ with grouped cross-validation, split by artist, and try wavelet features for transients such as drum hits.

---

*AI assistance: parts of this project were developed with the help of an AI assistant, as allowed by the project brief. Details are given in the notebook's AI assistance statement.*
