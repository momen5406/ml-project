# Machine Learning Project

## Abstract

This project applies supervised machine learning to three different prediction
tasks: estimating used-car prices, classifying movie-review sentiment, and
recognizing fruit images. Each task has its own dataset, preprocessing
workflow, trained model artifacts, and evaluation results. A Streamlit
application brings the three models together in one interface so users can try
predictions interactively.

## Project objectives

- Prepare data and build machine-learning workflows for numerical, text, and
  image inputs.
- Train and compare suitable models for regression and classification.
- Evaluate model performance using metrics appropriate to each task.
- Save trained models and use them to make predictions in a simple GUI.

## Tasks and methods

### A. Used-car price prediction

The numerical task estimates a car's selling price from vehicle details. The
GUI accepts details such as brand, year, distance driven, fuel type, ownership,
engine size, and mileage. Inputs are converted to the feature format expected
by the saved models.

Two regression models are included:

- Linear Regression
- K-Nearest Neighbors (KNN) Regressor

The recorded results are:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 98,315.36 | 240,370.26 | 0.8161 |
| KNN Regressor | 109,807.04 | 263,974.35 | 0.7782 |

MAE and RMSE are in the target variable's units; R² indicates the proportion
of target variation explained by the model.

### B. Fruit image classification

The image task classifies an uploaded fruit image using the saved
Fruits-360 model artifact. The application validates the image, converts it to
RGB, resizes it to 64 × 64 pixels, and prepares it for the saved PCA and
classifier pipeline.

### C. Movie-review sentiment analysis

The text task predicts sentiment from a movie review using the saved
TF-IDF-based model pipeline. Preprocessing removes HTML and non-letter
characters and filters common stop words while retaining negations.
Logistic Regression and Linear SVM models are included.

Recorded test-set results:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Logistic Regression | 0.9004 | 0.9004 |
| Linear SVM | 0.9012 | 0.9011 |

## Application

The Streamlit GUI provides three sections:

1. **Numerical:** enter car details and get an estimated selling price.
2. **Text:** enter a movie review and get its predicted sentiment.
3. **Image:** upload a fruit image and view its predicted class.

The application loads the trained model artifacts already present in the
repository; training is not required to launch the GUI.

## Repository structure

```text
.
├── GUI/
│   ├── app.py
│   ├── main.py
│   ├── requirements.txt
│   └── modules/
│       ├── image.py
│       ├── model_loader.py
│       ├── numerical.py
│       └── text.py
├── part_a_numerical/
│   ├── data/
│   ├── notebooks/
│   └── results/
├── part_b_image/
│   ├── data/
│   └── notebooks/
└── part_c_text/
    ├── data/
    ├── notebooks/
    └── results/
```

The model files are stored under the corresponding `notebooks/models/` or
`notebooks/Models/` directories and are loaded by `GUI/modules/model_loader.py`.

## Setup and run

Run these commands from the project root. Python 3.10 or later is recommended.

### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r GUI/requirements.txt
python GUI/main.py
```

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r GUI\requirements.txt
python GUI\main.py
```

The GUI will open in a browser. Alternatively, start it directly with:

```bash
python -m streamlit run GUI/app.py
```

In VS Code, select the project's `.venv` interpreter if Python imports are
still reported as missing.

## Evaluation notes and limitations

- The metrics above summarize the results recorded in the repository; they
  should not be treated as a guarantee of performance on new data.
- Predictions depend on the quality and coverage of the training datasets.
- The image model was trained for Fruits-360-style images; photos with
  different backgrounds, lighting, or viewpoints may be harder to classify.
- Saved scikit-learn models can be sensitive to library-version changes. If a
  model fails to load, check the installed scikit-learn version and retrain or
  export the model with a compatible version.

## Technologies

- Python
- Streamlit
- scikit-learn
- NumPy and pandas
- Pillow
- joblib

## Acknowledgements

The project uses the datasets included in the repository for used-car details,
IMDB movie reviews, and Fruits-360 images. Add the original dataset links and
licenses here if required by the course or dataset providers.
