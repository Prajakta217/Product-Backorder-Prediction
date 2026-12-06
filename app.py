import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Product Backorder Risk Predictor",
    page_icon="📦",
    layout="wide",
)

MODEL_PATH = Path(__file__).parent / "backorder_decision_tree.pkl"

# These are the exact model input columns found in the supplied training notebook.
FEATURE_ORDER = [
    "national_inv",
    "lead_time",
    "in_transit_qty",
    "forecast_3_month",
    "forecast_6_month",
    "forecast_9_month",
    "sales_1_month",
    "sales_3_month",
    "sales_6_month",
    "sales_9_month",
    "min_bank",
    "potential_issue",
    "pieces_past_due",
    "perf_6_month_avg",
    "perf_12_month_avg",
    "deck_risk",
    "oe_constraint",
    "ppap_risk",
    "stop_auto_buy",
    "rev_stop",
    "lead_time_missing",
]

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Keep backorder_decision_tree.pkl "
            "in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)

st.markdown(
    """
    <style>
    .main .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1180px;}
    .hero {
        padding: 1.35rem 1.6rem; border-radius: 16px;
        background: linear-gradient(115deg, #102a43 0%, #1d5575 100%);
        color: white; margin-bottom: 1.1rem;
    }
    .hero h1 {color: white; margin: 0 0 .35rem 0; font-size: 2rem;}
    .hero p {color: #e5eef5; margin: 0; font-size: 1rem;}
    .small-note {color: #64748b; font-size: .88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>📦 Product Backorder Risk Predictor</h1>
      <p>Estimate whether a product may go on backorder using inventory,
      demand forecasts, sales history and operational risk indicators.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("About this project")
    st.write(
        "This application uses a tuned Decision Tree classification "
        "pipeline trained for product backorder prediction."
    )
    st.divider()
    st.subheader("Model performance")
    st.metric("Test accuracy", "88.59%")
    st.metric("Test precision", "63.96%")
    st.metric("Test recall", "86.59%")
    st.metric("Test F1-score", "73.58%")
    st.caption(
        "Metrics are from the test evaluation recorded in the project notebook. "
        "They are not a guarantee for an individual prediction."
    )

try:
    model = load_model()
except Exception as exc:
    st.error(f"Unable to load the model: {exc}")
    st.stop()

st.subheader("Enter product details")
st.caption(
    "Enter values for one product. Use the product's inventory and demand "
    "information as of the same reporting date."
)

with st.form("backorder_prediction_form"):
    tab_inventory, tab_demand, tab_operations = st.tabs(
        ["📊 Inventory", "📈 Demand & sales", "⚙️ Operational indicators"]
    )

    with tab_inventory:
        c1, c2, c3 = st.columns(3)
        with c1:
            national_inv = st.number_input(
                "Current national inventory", min_value=0.0, value=10.0, step=1.0,
                help="Current inventory available nationally."
            )
        with c2:
            in_transit_qty = st.number_input(
                "Quantity in transit", min_value=0.0, value=0.0, step=1.0
            )
        with c3:
            min_bank = st.number_input(
                "Minimum required bank stock", min_value=0.0, value=0.0, step=1.0
            )
        c4, c5 = st.columns(2)
        with c4:
            pieces_past_due = st.number_input(
                "Pieces past due", min_value=0.0, value=0.0, step=1.0
            )
        with c5:
            lead_time_missing = st.checkbox(
                "Lead-time information is missing",
                value=False,
                help="The training notebook created this indicator from missing lead_time values."
            )
            lead_time = st.number_input(
                "Lead time (days)", min_value=0.0, value=7.0, step=1.0,
                disabled=lead_time_missing
            )

    with tab_demand:
        st.markdown("**Forecasted demand**")
        f1, f2, f3 = st.columns(3)
        with f1:
            forecast_3_month = st.number_input("3-month forecast", min_value=0.0, value=0.0, step=1.0)
        with f2:
            forecast_6_month = st.number_input("6-month forecast", min_value=0.0, value=0.0, step=1.0)
        with f3:
            forecast_9_month = st.number_input("9-month forecast", min_value=0.0, value=0.0, step=1.0)

        st.markdown("**Recent sales**")
        s1, s2, s3 = st.columns(3)
        with s1:
            sales_1_month = st.number_input("Sales – last 1 month", min_value=0.0, value=0.0, step=1.0)
        with s2:
            sales_3_month = st.number_input("Sales – last 3 months", min_value=0.0, value=0.0, step=1.0)
        with s3:
            sales_6_month = st.number_input("Sales – last 6 months", min_value=0.0, value=0.0, step=1.0)
        sales_9_month = st.number_input("Sales – last 9 months", min_value=0.0, value=0.0, step=1.0)

    with tab_operations:
        st.markdown("**Operational and product risk indicators**")
        r1, r2, r3 = st.columns(3)
        with r1:
            potential_issue = st.selectbox("Potential issue", ["No", "Yes"])
            deck_risk = st.selectbox("Deck risk", ["No", "Yes"])
        with r2:
            oe_constraint = st.selectbox("OE constraint", ["No", "Yes"])
            ppap_risk = st.selectbox("PPAP risk", ["No", "Yes"])
        with r3:
            stop_auto_buy = st.selectbox("Stop auto-buy", ["No", "Yes"])
            rev_stop = st.selectbox("Revision stop", ["No", "Yes"])

        st.markdown("**Performance averages**")
        p1, p2 = st.columns(2)
        with p1:
            perf_6_month_avg = st.number_input(
                "6-month performance average", min_value=-1.0, max_value=1.0,
                value=0.9, step=0.01, format="%.2f",
                help="The source dataset represents performance averages on a -1 to 1 scale."
            )
        with p2:
            perf_12_month_avg = st.number_input(
                "12-month performance average", min_value=-1.0, max_value=1.0,
                value=0.9, step=0.01, format="%.2f",
                help="The source dataset represents performance averages on a -1 to 1 scale."
            )

    submitted = st.form_submit_button(
        "🔍 Predict Backorder Risk", type="primary", use_container_width=True
    )

if submitted:
    row = {
        "national_inv": national_inv,
        "lead_time": 0.0 if lead_time_missing else lead_time,
        "in_transit_qty": in_transit_qty,
        "forecast_3_month": forecast_3_month,
        "forecast_6_month": forecast_6_month,
        "forecast_9_month": forecast_9_month,
        "sales_1_month": sales_1_month,
        "sales_3_month": sales_3_month,
        "sales_6_month": sales_6_month,
        "sales_9_month": sales_9_month,
        "min_bank": min_bank,
        "potential_issue": potential_issue,
        "pieces_past_due": pieces_past_due,
        "perf_6_month_avg": perf_6_month_avg,
        "perf_12_month_avg": perf_12_month_avg,
        "deck_risk": deck_risk,
        "oe_constraint": oe_constraint,
        "ppap_risk": ppap_risk,
        "stop_auto_buy": stop_auto_buy,
        "rev_stop": rev_stop,
        "lead_time_missing": int(lead_time_missing),
    }
    input_df = pd.DataFrame([row], columns=FEATURE_ORDER)

    try:
        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]
        classes = list(model.classes_)
        backorder_probability = float(probabilities[classes.index(1)]) * 100

        st.divider()
        st.subheader("Prediction result")
        left, right = st.columns([1.25, 1])
        with left:
            if prediction == 1:
                st.error("⚠️ Backorder risk predicted")
                st.write(
                    "The model classifies this product as likely to go on backorder. "
                    "Review inventory, incoming stock and demand planning."
                )
            else:
                st.success("✅ No backorder predicted")
                st.write(
                    "The model classifies this product as not likely to go on backorder "
                    "based on the information entered."
                )
        with right:
            st.metric("Estimated backorder probability", f"{backorder_probability:.1f}%")
            st.progress(min(max(backorder_probability / 100, 0.0), 1.0))
            st.caption("Model probability for the Backorder class")

        with st.expander("Review submitted product information"):
            st.dataframe(input_df, use_container_width=True, hide_index=True)

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
st.markdown(
    '<p class="small-note">Academic machine-learning demonstration. '
    'Predictions are estimates from the trained model and should support, '
    'not replace, operational inventory decisions.</p>',
    unsafe_allow_html=True,
)
