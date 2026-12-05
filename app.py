
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import json
import time

from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).parent

st.set_page_config(
    page_title="Urdu Podcast Emotion Analyzer",
    page_icon="🎙️",
    layout="wide"
)

@st.cache_resource
def load_model():

    with open(BASE / 'config.json') as f:
        config = json.load(f)

    encoder = SentenceTransformer(
        config['encoder'],
        device='cpu'
    )

    weights = np.load(BASE / 'model.npz')

    return encoder, weights, config


st.title("Urdu Podcast Emotion Analyzer")

st.markdown(
    "Analyze emotions and emotional trends "
    "in Urdu podcast transcripts."
)

with st.sidebar:

    st.header("Model Information")

    st.write("Encoder: Multilingual MiniLM")
    st.write("Classifier: Weighted Logistic Regression")
    st.write("Input: Urdu transcripts")
    st.write("Training clips: 814")
    st.write("Learned emotions: 11")

    st.info(
        "Academic research prototype. "
        "Predictions may contain errors, especially "
        "for rare emotions. Excited is not supported "
        "by the available training labels."
    )

uploaded = st.file_uploader(
    "Upload a podcast CSV",
    type=['csv']
)

if uploaded is not None:

    try:
        df = pd.read_csv(uploaded)

    except Exception:
        st.error("Unable to read the CSV file.")
        st.stop()

    required = ['start_s', 'transcript']

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:

        st.error(
            "Missing required columns: "
            + ", ".join(missing)
        )

        st.stop()

    if df.empty:

        st.error("The uploaded CSV is empty.")
        st.stop()

    df['start_s'] = pd.to_numeric(
        df['start_s'],
        errors='coerce'
    )

    if (
        df['start_s'].isna().any()
        or not np.isfinite(df['start_s']).all()
        or (df['start_s'] < 0).any()
    ):

        st.error(
            "start_s must contain valid "
            "non-negative timestamps."
        )

        st.stop()

    if (
        df['transcript'].fillna('')
        .astype(str).str.strip().eq('').any()
    ):

        st.error("Some transcripts are empty.")
        st.stop()

    df = df.sort_values(
        'start_s'
    ).reset_index(drop=True)

    start = time.time()

    with st.spinner("Loading model..."):
        encoder, weights, config = load_model()

    texts = df['transcript'].astype(str).tolist()

    progress = st.progress(0)

    predictions = []

    for i in range(0, len(texts), 16):

        batch = texts[i:i+16]

        X = encoder.encode(
            batch,
            normalize_embeddings=True
        )

        logits = (
            X @ weights['coefficients'].T
            + weights['intercept']
        )

        labels = weights['classes'][
            np.argmax(logits, axis=1)
        ]

        predictions.extend(labels.tolist())

        progress.progress(
            min((i + 16) / len(texts), 1.0)
        )

    df['predicted_emotion'] = predictions

    elapsed = time.time() - start

    df['minute'] = df['start_s'] / 60

    df['time_bin'] = (
        df['minute'] // 5
    ).astype(int) * 5

    st.success("Emotion analysis completed.")

    a, b, c, d = st.columns(4)

    a.metric("Total Clips", len(df))

    b.metric(
        "Detected Emotions",
        df['predicted_emotion'].nunique()
    )

    c.metric(
        "Dominant Emotion",
        df['predicted_emotion'].mode()[0].title()
    )

    d.metric(
        "Processing Time",
        f"{elapsed:.2f} s"
    )

    st.subheader("Emotion Distribution")

    counts = df[
        'predicted_emotion'
    ].value_counts().reset_index()

    counts.columns = ['Emotion', 'Clips']

    distribution_chart = alt.Chart(counts).mark_bar().encode(
        x=alt.X('Emotion:N', sort='-y'),
        y='Clips:Q',
        color='Emotion:N',
        tooltip=['Emotion', 'Clips']
    )

    st.altair_chart(
        distribution_chart,
        use_container_width=True
    )

    st.subheader("Emotion Trends Over Time")

    trends = pd.crosstab(
        df['time_bin'],
        df['predicted_emotion'],
        normalize='index'
    )

    trends.index.name = 'Minute'

    st.line_chart(trends)

    st.caption(
        "Emotion proportions within each "
        "five-minute time bin."
    )

    st.subheader("Per-Clip Emotion Timeline")

    timeline = alt.Chart(df).mark_circle(
        size=55
    ).encode(

        x=alt.X(
            'minute:Q',
            title='Podcast Time (Minutes)'
        ),

        y=alt.Y(
            'predicted_emotion:N',
            title='Predicted Emotion'
        ),

        color='predicted_emotion:N',

        tooltip=[
            'minute',
            'predicted_emotion'
        ]

    ).interactive()

    st.altair_chart(
        timeline,
        use_container_width=True
    )

    st.subheader("Prediction Results")

    st.dataframe(
        df[
            ['start_s', 'transcript',
             'predicted_emotion']
        ],
        use_container_width=True
    )

    st.download_button(
        "Download Predictions CSV",
        df.to_csv(index=False).encode('utf-8-sig'),
        file_name='predictions.csv',
        mime='text/csv'
    )

else:

    st.info(
        "Upload a CSV containing start_s "
        "and transcript columns to begin."
    )
