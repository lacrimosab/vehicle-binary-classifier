# Car vs. Bus Audio Classification

A binary audio classification project that distinguishes cars from buses using environmental sound recordings. The project combines digital signal processing and classical machine learning to compare 18 model configurations and evaluate how well the best model generalizes to a separate collection of recordings from Tampere, Finland.

The best-performing configuration, an RBF-kernel Support Vector Machine (SVM) using MFCC features, achieved **94.34% validation accuracy** and **70.69% accuracy on an independent test set**.

## Dataset

The dataset consists of 343 recordings, combining locally collected vehicle sounds in Tampere with recordings shared by other students from Freesound. Original recordings are approximately 5–7 seconds long.

| Split | Cars | Buses | Total |
| --- | ---: | ---: | ---: |
| Training | 118 | 114 | 232 |
| Validation | 23 | 30 | 53 |
| Test | 35 | 23 | 58 |
| **Total** | **176** | **167** | **343** |

The data was split by recording contributor rather than randomly by recording: ten contributor groups for training, two for validation, and one separate collection for testing. This prevents recordings from the same contributor from appearing in multiple splits.

## Methodology

1. **Preprocessing:** Convert recordings to 16-bit mono WAV at 22,050 Hz using FFmpeg, extract the central five seconds, and apply peak amplitude normalization.
2. **Feature extraction:** Extract 34 acoustic features using librosa and NumPy. Frame-level features are summarized using their mean and standard deviation.
3. **Feature analysis:** Compare acoustic feature distributions and class separation using box plots, MFCC profiles, and Cohen's d effect sizes.
4. **Model comparison:** Evaluate six feature sets across three classifiers (SVM, k-nearest neighbors, and logistic regression), for a total of 18 configurations. Use a standard scaling pipeline and a majority-class baseline.
5. **Evaluation:** Select the configuration with the highest validation macro F1-score and evaluate it on the independent test set. Analyze misclassifications using MFCC profiles and spectrograms.

### Acoustic features

| Feature group | Dimensions |
| --- | ---: |
| Root mean square (RMS) energy | 2 |
| Zero-crossing rate | 2 |
| Autocorrelation-based periodicity | 2 |
| Low-frequency energy ratio (up to 300 Hz) | 2 |
| Mel-frequency cepstral coefficients (13 MFCCs, mean and standard deviation) | 26 |
| **Total** | **34** |

Spectral features use a 1,024-sample FFT and a 256-sample hop length.

## Results

The selected model uses 26 MFCC features and an SVM with an RBF kernel (C = 1, gamma = scale), preceded by standardization.

| Metric | Validation | Independent test |
| --- | ---: | ---: |
| Accuracy | 94.34% | 70.69% |
| Macro precision | 95.45% | 72.28% |
| Macro recall | 93.48% | 65.28% |
| Macro F1-score | 94.13% | 65.22% |

The MFCC-only SVM outperformed the SVM using all 34 features, which achieved 88.68% validation accuracy.

On the test set, the model correctly classified 41 of 58 recordings: 32 of 35 cars and 9 of 23 buses. The difference between validation and test performance highlights the difficulty of generalizing to new recording conditions and contributors.

## Project structure

| File | Purpose |
| --- | --- |
| preprocess.py | Convert and resample audio files |
| dataset_stats.py | Generate dataset metadata and summary statistics |
| feature_extraction.py | Extract 34 acoustic features per recording |
| feature_analysis.py | Analyze feature distributions and class separation |
| model_training.py | Compare 18 model configurations |
| model_evaluation.py | Evaluate and save the selected SVM |
| error_analysis.py | Analyze misclassified recordings |
| features.csv | Extracted acoustic features |
| model_comparison.csv | Validation results for all configurations |
| test_predictions.csv | Independent test predictions |

## Reproducing the results

Install the Python dependencies:

```bash
pip install numpy pandas librosa soundfile scikit-learn matplotlib seaborn joblib
```

FFmpeg must also be installed and available on the system PATH for audio conversion.

With the provided features.csv in the repository root, reproduce feature analysis, model selection, and test evaluation:

```bash
python feature_analysis.py
python model_training.py
python model_evaluation.py
```

To regenerate features from the original audio, place the recordings under data/<contributor>/<class>/, with class directories named cars and buses. Then run:

```bash
python preprocess.py
python dataset_stats.py
python feature_extraction.py
python feature_analysis.py
python model_training.py
python model_evaluation.py
python error_analysis.py
```

The full preprocessing and error analysis workflow requires the original recordings. Third-party audio should only be redistributed when permitted by its license.

## Technologies

Python, NumPy, pandas, librosa, scikit-learn, FFmpeg, Matplotlib, soundfile, joblib.

## Authors

Bexultan Balkybek and Aidana Issayeva

Developed as an audio signal processing course project at Tampere University.