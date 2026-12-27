"""DeliveryIQ Streamlit app: single-order and batch late-risk scoring.

Run (after train.py): streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from pipeline import SAFE_FEATURES
from predict import ARTIFACT_PATH, score_frame, score_order

st.set_page_config(page_title="DeliveryIQ", layout="wide")
st.title("DeliveryIQ: QuickBite Late-Delivery Warning App")
st.caption("Every order is validated before it reaches the model.")

if not ARTIFACT_PATH.exists():
    st.error("Model not found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load_model():
    """Load the saved pipeline once."""
    return joblib.load(ARTIFACT_PATH)


model = load_model()
threshold = st.slider("Warning probability cutoff", 0.10, 0.90, 0.35, 0.05)

st.subheader("Single order")
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    distance_km = st.number_input("Distance (km)", 0.5, 30.0, 6.5, 0.5)
with col2:
    item_count = st.number_input("Items", 1, 20, 3, 1)
with col3:
    estimated_prep_mins = st.number_input("Est. prep (min)", 2, 60, 11, 1)
with col4:
    is_rainy = st.selectbox("Rainy?", [0, 1], index=1)
with col5:
    is_peak_hour = st.selectbox("Peak hour?", [0, 1], index=1)

result = score_order(
    {
        "distance_km": distance_km,
        "item_count": item_count,
        "estimated_prep_mins": estimated_prep_mins,
        "is_rainy": is_rainy,
        "is_peak_hour": is_peak_hour,
    },
    threshold=threshold,
    model=model,
)

m1, m2 = st.columns(2)
m1.metric("Predicted late probability", f"{result['prob_late']:.1%}")
m2.metric(f"Decision (cutoff {threshold:.0%})",
          "WARN: High late risk" if result["warn_late"] else "On time (no warning)")

st.divider()
st.subheader("Batch scoring")
uploaded = st.file_uploader(f"Upload a CSV with columns: {', '.join(SAFE_FEATURES)}", type="csv")
if uploaded is not None:
    try:
        scored = score_frame(pd.read_csv(uploaded), threshold=threshold, model=model)
    except ValueError as err:  # missing columns or unreadable file
        st.error(str(err))
    else:
        ok = scored["status"] == "OK"
        st.write(f"Scored {ok.sum()} rows, rejected {(~ok).sum()}.")
        st.dataframe(scored)
        st.download_button("Download results", scored.to_csv(index=False),
                           "scored_orders.csv", "text/csv")

st.divider()
with st.expander("View Model Card"):
    card = Path(__file__).resolve().parent / "MODEL_CARD.md"
    st.markdown(card.read_text(encoding="utf-8"))