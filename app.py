import streamlit as st
import joblib
import os
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from openai import OpenAI


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Complaint Intelligence",
    page_icon="🤖"
)


# --------------------------------------------------
# LOAD TRAINED MODEL AND VECTORIZER
# --------------------------------------------------

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


# --------------------------------------------------
# SENTIMENT ANALYZER
# --------------------------------------------------

sentiment_analyzer = SentimentIntensityAnalyzer()


# --------------------------------------------------
# OPENAI CLIENT
# --------------------------------------------------

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# --------------------------------------------------
# DEPARTMENT ROUTING
# --------------------------------------------------

department_map = {
    "Payment Issue": "Billing Team",
    "Delivery Issue": "Logistics Team",
    "Technical Issue": "Technical Support Team",
    "Refund Issue": "Refund Team",
    "Account Issue": "Account Support Team"
}


# --------------------------------------------------
# PRIORITY MAPPING
# --------------------------------------------------

priority_map = {
    "Payment Issue": "High",
    "Delivery Issue": "Medium",
    "Technical Issue": "High",
    "Refund Issue": "High",
    "Account Issue": "Medium"
}


# --------------------------------------------------
# FALLBACK RESPONSES
# --------------------------------------------------

response_map = {
    "Payment Issue":
        "We apologize for the payment inconvenience. "
        "Your complaint has been assigned to the Billing Team for review.",

    "Delivery Issue":
        "We apologize for the delivery inconvenience. "
        "Your complaint has been assigned to the Logistics Team.",

    "Technical Issue":
        "We apologize for the technical difficulty. "
        "Your complaint has been assigned to the Technical Support Team.",

    "Refund Issue":
        "We apologize for the refund inconvenience. "
        "Your complaint has been assigned to the Refund Team.",

    "Account Issue":
        "We apologize for the account access issue. "
        "Your complaint has been assigned to the Account Support Team."
}


# --------------------------------------------------
# APPLICATION UI
# --------------------------------------------------

st.title("🤖 AI Customer Complaint Intelligence System")

st.write(
    "Enter a customer complaint below to automatically "
    "analyze and classify it."
)


# Customer complaint input
complaint = st.text_area(
    "Customer Complaint",
    placeholder="Example: My payment was deducted but the order was not confirmed."
)


# Analyze button
analyze_button = st.button("Analyze Complaint")


# --------------------------------------------------
# COMPLAINT ANALYSIS
# --------------------------------------------------

if analyze_button:

    # Check whether complaint is entered
    if complaint.strip():

        # ------------------------------------------
        # 1. TEXT → TF-IDF FEATURES
        # ------------------------------------------

        complaint_tfidf = vectorizer.transform([complaint])


        # ------------------------------------------
        # 2. CATEGORY PREDICTION
        # ------------------------------------------

        prediction = model.predict(complaint_tfidf)[0]


        # ------------------------------------------
        # 3. CONFIDENCE SCORE
        # ------------------------------------------

        probabilities = model.predict_proba(complaint_tfidf)[0]

        confidence = max(probabilities) * 100


        # ------------------------------------------
        # 4. DEPARTMENT AND PRIORITY
        # ------------------------------------------

        department = department_map[prediction]

        priority = priority_map[prediction]


        # ------------------------------------------
        # 5. SENTIMENT ANALYSIS
        # ------------------------------------------

        sentiment_scores = sentiment_analyzer.polarity_scores(
            complaint
        )

        compound_score = sentiment_scores["compound"]

        if compound_score >= 0.05:
            sentiment = "Positive"

        elif compound_score <= -0.05:
            sentiment = "Negative"

        else:
            sentiment = "Neutral"


        # ------------------------------------------
        # 6. AI-GENERATED SUGGESTED RESPONSE
        # ------------------------------------------

        try:

            ai_response = client.responses.create(
                model="gpt-4.1-mini",

                input=f"""
You are a customer support assistant.

Customer complaint: {complaint}
Predicted category: {prediction}
Sentiment: {sentiment}
Priority: {priority}
Assigned department: {department}

Write a short, polite and professional customer support response.

Do not promise a refund, payment, delivery date,
or resolution unless that information is explicitly known.
"""
            )

            suggested_response = ai_response.output_text


        # If AI API is unavailable,
        # use predefined fallback response
        except Exception:

            suggested_response = response_map[prediction]


        # ------------------------------------------
        # 7. DISPLAY RESULTS
        # ------------------------------------------

        st.success(
            f"Category: {prediction}"
        )

        st.info(
            f"Confidence: {confidence:.2f}%"
        )

        st.write(
            f"**Sentiment:** {sentiment}"
        )

        st.write(
            f"**Priority:** {priority}"
        )

        st.write(
            f"**Assigned Department:** {department}"
        )

        st.subheader(
            "Suggested Response"
        )

        st.write(
            suggested_response
        )


    else:

        st.warning(
            "Please enter a complaint."
        )