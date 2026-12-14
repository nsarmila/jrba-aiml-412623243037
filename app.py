
import streamlit as st
import pandas as pd
from pathlib import Path

from tickets import build_text_model, predict_ticket


# Page configuration
st.set_page_config(
    page_title="AI Support Ticket Classifier",
    page_icon="🎫",
    layout="centered"
)


# Load and train the ML model
@st.cache_resource
def load_model():

    csv_path = Path(__file__).parent / "data" / "tickets.csv"

    df = pd.read_csv(csv_path)

    model = build_text_model()
    model.fit(df["text"], df["category"])

    return model


model = load_model()


# Website heading
st.title("🎫 AI Support Ticket Classifier")

st.write(
    "Enter your customer complaint below. "
    "Our Machine Learning model will predict the ticket category."
)

st.divider()


# Customer complaint input
st.subheader("Enter Customer Complaint")

ticket_text = st.text_area(
    "Describe your problem:",
    placeholder="Example: My internet is not working since morning..."
)


# Predict button
if st.button("Predict Category", type="primary"):

    if ticket_text.strip() == "":
        st.warning("Please enter a customer complaint.")

    else:
        category, confidence = predict_ticket(
            model,
            ticket_text
        )

        st.subheader("Prediction Result")

        if category == "needs_human":
            st.warning("This complaint needs human support.")
        else:
            st.success(f"Predicted Category: {category}")

        st.info(f"Confidence Score: {confidence * 100:.1f}%")


st.divider()

st.caption("AI-powered Customer Support Ticket Classification System")
