# 🎧 Emotion Recognition from Speech

## 📌 Project Overview
Emotion Recognition from Speech is an AI-powered application that analyzes audio recordings and predicts the emotional tone of the speaker using a Convolutional Neural Network (CNN).

The application provides an interactive dashboard built with Streamlit to visualize emotion predictions, probability scores, audio waveforms, and prediction history.

## ✨ Key Features
- 🎙️ Upload audio files for emotion analysis.
- 🤖 Predict emotions using a trained CNN model.
- 📊 Visualize emotion probability scores.
- 🌊 Display audio waveform.
- 📈 View emotion analytics and prediction statistics.
- 📁 Save and download prediction history as CSV.
- 🌙 Modern dark-themed dashboard.

## 🛠️ Technologies Used
- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Pandas
- Streamlit
- Matplotlib
- Scikit-learn

## 🧠 Model Information
- Model: Convolutional Neural Network (CNN)
- Feature Extraction: MFCC (Mel-Frequency Cepstral Coefficients)
- Dataset: RAVDESS Speech Audio
- Number of Audio Files: 1,440

*Note: Model predictions are experimental and may not always accurately reflect a speaker's actual emotion.*

## 📂 Project Structure
```text
Emotion Recognition from Speech/
│
├── app.py
├── data/
│   └── RAVDESS/
├── features/
│   └── mfcc_dataset.npz
├── models/
│   ├── speech_emotion_cnn.keras
│   ├── label_classes.npy
│   └── normalization_stats.npz
├── outputs/
│   ├── dataset_metadata.csv
│   └── prediction_history.csv
├── venv/
└── README.md
```

## ⚙️ Installation & Setup

1. Clone the repository:
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate to the project folder:
```bash
cd "Emotion Recognition from Speech"
```

3. Install dependencies:
```bash
pip install streamlit numpy pandas librosa tensorflow matplotlib scikit-learn
```

4. Run the application:
```bash
streamlit run app.py
```

## 📊 Application Output
The dashboard displays predicted emotions, confidence scores, probability charts, audio waveforms, and prediction analytics.

## 📸 Screenshots

### Main Dashboard
![Main Dashboard](screenshots/dashboard.png)

### Overview
![Overview](screenshots/overview.png)

### Audio Waveforms
![Audio Waveforms](screenshots/audio%20waveforms.png)

### Analytics
![Analytics](screenshots/analytics.png)

### Prediction
![Prediction](screenshots/prediction.png)

## 📜 Dataset Credits
Dataset: RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song).

Dataset license: CC BY-NC-SA 4.0. Follow the dataset's attribution and share-alike terms. Commercial use is not permitted under this license.

## 👩‍💻 Author
Developed as an Artificial Intelligence and Data Science project.
