
import streamlit as st
import numpy as np
import pandas as pd
import librosa
import librosa.display
import tensorflow as tf
import matplotlib.pyplot as plt
import io
import os
from datetime import datetime

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Emotion Recognition from Speech",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #090b13;
    color: #f5f5ff;
}

header, footer {
    visibility: hidden;
}

.block-container {
    padding: 2rem 3rem;
    max-width: 1500px;
}

.hero {
    background: linear-gradient(120deg, #17152b, #101a2b);
    border: 1px solid #343052;
    border-radius: 22px;
    padding: 35px;
    margin-bottom: 30px;
}

.hero-tag {
    color: #00e5ff;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: bold;
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    color: #ffffff;
    margin-top: 12px;
}

.hero-subtitle {
    color: #a7a9bd;
    font-size: 15px;
    margin-top: 10px;
}

.section-title {
    color: #ffffff;
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 15px;
}

.panel {
    background: #121522;
    border: 1px solid #292d42;
    border-radius: 18px;
    padding: 25px;
    min-height: 170px;
}

.result-panel {
    background: linear-gradient(135deg, #19152e, #10212c);
    border: 1px solid #514078;
    border-radius: 20px;
    padding: 28px;
    min-height: 210px;
}

.emotion-name {
    color: #00e5ff;
    font-size: 34px;
    font-weight: 800;
    text-transform: uppercase;
}

.confidence {
    color: #ffffff;
    font-size: 27px;
    font-weight: bold;
}

.small-label {
    color: #969bb2;
    font-size: 12px;
    letter-spacing: 1.5px;
}

div.stButton > button {
    background: linear-gradient(90deg, #783cff, #00bcd4);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    border: 1px solid #00e5ff;
    color: white;
}

div.stDownloadButton > button {
    background: linear-gradient(90deg, #783cff, #00bcd4);
    color: white;
    border: none;
    border-radius: 10px;
    height: 45px;
    font-weight: bold;
}

[data-testid="stFileUploader"] {
    background: #121522;
    border: 1px dashed #55517c;
    border-radius: 15px;
    padding: 15px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #343052;
    border-radius: 12px;
}

h1, h2, h3 {
    color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# FILE PATHS
# ==========================================

os.makedirs("outputs", exist_ok=True)

history_file = "outputs/prediction_history.csv"


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "models/speech_emotion_cnn.keras"
    )

    labels = np.load(
        "models/label_classes.npy",
        allow_pickle=True
    )

    stats = np.load(
        "models/normalization_stats.npz"
    )

    mean = stats["mean"].reshape(40, 1)
    std = stats["std"].reshape(40, 1)

    return model, labels, mean, std


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(audio_bytes, mean, std):

    audio_file = io.BytesIO(audio_bytes)

    y, sr = librosa.load(
        audio_file,
        sr=22050,
        mono=True
    )

    if len(y) == 0:
        raise ValueError("Audio file is empty.")

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=40,
        n_fft=2048,
        hop_length=512
    )

    if mfcc.shape[1] < 160:

        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, 160 - mfcc.shape[1])),
            mode="constant"
        )

    else:

        mfcc = mfcc[:, :160]

    mfcc = (mfcc - mean) / (std + 1e-8)

    mfcc = mfcc[np.newaxis, ..., np.newaxis]

    return mfcc, y, sr


# ==========================================
# SAVE PREDICTION HISTORY
# ==========================================

def save_history(filename, emotion, confidence):

    new_record = pd.DataFrame([{

        "Date & Time": datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        ),

        "Audio File": filename,

        "Predicted Emotion": emotion,

        "Confidence (%)": round(confidence, 2)

    }])

    if os.path.exists(history_file):

        new_record.to_csv(
            history_file,
            mode="a",
            header=False,
            index=False
        )

    else:

        new_record.to_csv(
            history_file,
            index=False
        )


# ==========================================
# HERO SECTION
# ==========================================

st.markdown("""
<div class="hero">

<div class="hero-tag">
AI POWERED AUDIO INTELLIGENCE
</div>

<div class="hero-title">
Emotion Recognition from Speech
</div>

<div class="hero-subtitle">
Analyze speech signals and identify emotional patterns
using a Convolutional Neural Network.
</div>

</div>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL STATUS
# ==========================================

try:

    model, labels, mean, std = load_model()

    model_status = True

except Exception as e:

    model_status = False

    st.error(f"Model loading error: {e}")


# ==========================================
# MAIN WORKSPACE
# ==========================================

left, right = st.columns(
    [1.05, 1],
    gap="large"
)

# LEFT - AUDIO INPUT

with left:

    st.markdown(
        '<div class="section-title">01 / AUDIO INPUT</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="panel">

    <h3>Upload your audio</h3>

    <p style="color:#9da2b8;">
    Import a speech recording to begin emotion analysis.
    </p>

    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "ogg", "flac"]
    )

    if uploaded_file:

        st.audio(uploaded_file)

        st.success("Audio file uploaded successfully.")

        st.caption(
            f"File: {uploaded_file.name} | "
            f"Size: {uploaded_file.size / 1024:.2f} KB"
        )

        analyze = st.button(
            "⚡ ANALYZE SPEECH",
            disabled=not model_status
        )

    else:

        analyze = False

        st.info(
            "Upload an audio file to start analysis."
        )


# RIGHT - MODEL STATUS

with right:

    st.markdown(
        '<div class="section-title">02 / ANALYSIS STATUS</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="panel">

    <h3>Neural Audio Engine</h3>

    <p style="color:#9da2b8;">
    CNN-based speech emotion classification
    </p>

    <hr style="border-color:#303349;">

    <p style="color:#00e5ff;">
    ● MODEL READY
    </p>

    <p style="color:#a7a9bd; font-size:13px;">
    Feature extraction: MFCC<br>
    Architecture: Convolutional Neural Network<br>
    Output: 8 Emotion Classes
    </p>

    </div>
    """, unsafe_allow_html=True)


# ==========================================
# PREDICTION
# ==========================================

if analyze and uploaded_file and model_status:

    try:

        with st.spinner("Analyzing speech signals..."):

            mfcc, y, sr = extract_features(
                uploaded_file.getvalue(),
                mean,
                std
            )

            predictions = model.predict(
                mfcc,
                verbose=0
            )[0]

            predicted_index = int(
                np.argmax(predictions)
            )

            predicted_emotion = str(
                labels[predicted_index]
            )

            confidence = float(
                predictions[predicted_index]
            ) * 100

            # SAVE HISTORY
            save_history(
                uploaded_file.name,
                predicted_emotion,
                confidence
            )

        st.markdown("---")

        st.markdown(
            '<div class="section-title">03 / EMOTION DETECTED</div>',
            unsafe_allow_html=True
        )

        result_left, result_right = st.columns(
            [1, 1],
            gap="large"
        )

        # LEFT - PROBABILITY CHART

        with result_left:

            st.markdown(
                '<div class="section-title">Emotion Probabilities</div>',
                unsafe_allow_html=True
            )

            fig, ax = plt.subplots(
                figsize=(7, 4)
            )

            fig.patch.set_facecolor("#121522")
            ax.set_facecolor("#121522")

            colors = [

                "#00e5ff"
                if i == predicted_index
                else "#7651d6"

                for i in range(len(labels))

            ]

            ax.barh(
                [str(x) for x in labels],
                predictions * 100,
                color=colors
            )

            ax.set_xlabel(
                "Probability (%)",
                color="white"
            )

            ax.tick_params(
                colors="#c5c8d8"
            )

            ax.invert_yaxis()

            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.grid(
                axis="x",
                alpha=0.15
            )

            st.pyplot(fig)
            plt.close(fig)

        # RIGHT - PREDICTION RESULT

        with result_right:

            st.markdown(f"""
            <div class="result-panel">

            <div class="small-label">
            PREDICTED EMOTION
            </div>

            <div class="emotion-name">
            {predicted_emotion}
            </div>

            <br>

            <div class="small-label">
            MODEL CONFIDENCE
            </div>

            <div class="confidence">
            {confidence:.2f}%
            </div>

            </div>
            """, unsafe_allow_html=True)

            if confidence < 40:

                st.warning(
                    "Low confidence: prediction may be uncertain."
                )

            else:

                st.success(
                    "Emotion prediction generated."
                )

        # ==================================
        # AUDIO WAVEFORM
        # ==================================

        st.markdown("---")

        st.markdown(
            '<div class="section-title">04 / AUDIO WAVEFORM</div>',
            unsafe_allow_html=True
        )

        fig2, ax2 = plt.subplots(
            figsize=(12, 2.5)
        )

        fig2.patch.set_facecolor("#121522")
        ax2.set_facecolor("#121522")

        librosa.display.waveshow(
            y,
            sr=sr,
            ax=ax2,
            color="#00e5ff"
        )

        ax2.set_xlabel(
            "Time (seconds)",
            color="white"
        )

        ax2.set_ylabel(
            "Amplitude",
            color="white"
        )

        ax2.tick_params(
            colors="#a7a9bd"
        )

        for spine in ax2.spines.values():
            spine.set_visible(False)

        st.pyplot(fig2)
        plt.close(fig2)

        st.success(
            "Speech analysis completed successfully!"
        )

    except Exception as e:

        st.error(
            f"Prediction error: {e}"
        )


# ==========================================
# DASHBOARD ANALYTICS
# ==========================================

st.markdown("---")

st.markdown("""
<div class="section-title">
05 / EMOTION ANALYTICS
</div>
<p style="color:#969bb2;">
Overall speech emotion analysis insights.
</p>
""", unsafe_allow_html=True)

if os.path.exists(history_file):

    analytics_df = pd.read_csv(history_file)

    if not analytics_df.empty:

        total_predictions = len(analytics_df)

        emotion_counts = analytics_df[
            "Predicted Emotion"
        ].value_counts()

        most_common_emotion = emotion_counts.idxmax()

        average_confidence = analytics_df[
            "Confidence (%)"
        ].mean()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "TOTAL ANALYZED",
                total_predictions
            )

        with col2:
            st.metric(
                "MOST DETECTED",
                most_common_emotion.upper()
            )

        with col3:
            st.metric(
                "AVERAGE CONFIDENCE",
                f"{average_confidence:.2f}%"
            )

        st.markdown("### Emotion Distribution")

        fig3, ax3 = plt.subplots(figsize=(10, 4))

        fig3.patch.set_facecolor("#121522")
        ax3.set_facecolor("#121522")

        emotion_colors = [
            "#783cff",
            "#00e5ff",
            "#7651d6",
            "#00bcd4",
            "#9b59b6",
            "#3498db",
            "#5dade2",
            "#8e44ad"
        ]

        emotion_counts.plot(
            kind="bar",
            ax=ax3,
            color=emotion_colors[:len(emotion_counts)]
        )

        ax3.set_xlabel("Emotion", color="white")
        ax3.set_ylabel("Number of Predictions", color="white")
        ax3.tick_params(colors="#c5c8d8")

        for spine in ax3.spines.values():
            spine.set_visible(False)

        ax3.grid(axis="y", alpha=0.15)

        st.pyplot(fig3)
        plt.close(fig3)

    else:
        st.info("Analyze audio files to view analytics.")

else:
    st.info("Analytics will appear after your first prediction.")



# ==========================================
# PREDICTION HISTORY
# ==========================================

st.markdown("---")

st.markdown("""
<div class="section-title">
05 / ANALYSIS HISTORY
</div>

<p style="color:#969bb2;">
Previously analyzed audio predictions.
</p>
""", unsafe_allow_html=True)

if os.path.exists(history_file):

    history_df = pd.read_csv(history_file)

    if not history_df.empty:

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇ DOWNLOAD PREDICTION HISTORY",
            data=csv_data,
            file_name="speech_emotion_history.csv",
            mime="text/csv"
        )

        if st.button("🗑 CLEAR HISTORY"):

            os.remove(history_file)

            st.success(
                "Prediction history cleared."
            )

            st.rerun()

    else:

        st.info(
            "No prediction history available yet."
        )

else:

    st.info(
        "No prediction history available yet. "
        "Analyze an audio file to create your first record."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<br><br>

<hr style="border-color:#25283b;">

<p style="text-align:center; color:#777d95; font-size:12px;">

EMOTION RECOGNITION FROM SPEECH

<br>

AI & DS PROJECT | POWERED BY DEEP LEARNING

</p>
""", unsafe_allow_html=True)
