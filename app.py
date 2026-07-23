import textwrap

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datetime import datetime


def render_html(html: str) -> None:
    """Render HTML (avoids Markdown code-block escaping from indentation)."""
    st.html(textwrap.dedent(html).strip())

# =========================================================
# PAGE SETTINGS
# =========================================================
st.set_page_config(
    page_title="Kurdish News Classification",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# MODEL LOCATION
# Change this only when your model folder has another name.
# =========================================================
MODEL_PATH = "model_b_kubert"

# =========================================================
# CATEGORY NAMES
# Change these names/order according to your dataset labels.
# =========================================================
CATEGORY_NAMES = {
    0: "Economic ",
    1: "Health",
    2: "Science & Technology",
    3: "Social",
    4: "Sport",
}

# Example Sorani names:
CATEGORY_NAMES_SORANI = {
     0: "ئابووری",
    1: "تەندروستی",
    2: "زانست و تەکنەلۆجیا",
    3: "کۆمەڵایەتی",
    4: "وەرزش",
}

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown(
    """
    <style>
    /* Main page background */
    .stApp {
        background:
            radial-gradient(circle at top right, #fff0f6 0%, transparent 35%),
            linear-gradient(135deg, #ffffff 0%, #fbfaff 55%, #fff4fa 100%);
    }

    /* Hide Streamlit default items */
    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    header {
        background: transparent !important;
    }

    /* Main content width */
    .block-container {
        max-width: 1120px;
        padding-top: 3rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #3423c5 0%,
            #3c4edb 45%,
            #8c28d1 100%
        );
        border-radius: 0 0 18px 0;
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 2rem;
    }

    section[data-testid="stSidebar"] * {
        color: white;
    }

    .sidebar-logo {
        font-size: 52px;
        margin-top: 20px;
        margin-bottom: 30px;
    }

    .sidebar-title {
        color: white;
        font-size: 20px;
        font-weight: 800;
        line-height: 1.6;
        margin-bottom: 12px;
    }

    .sidebar-description {
        color: #d9ddff;
        font-size: 13px;
        line-height: 1.7;
        margin-bottom: 35px;
    }

    .sidebar-line {
        height: 1px;
        background: rgba(255, 255, 255, 0.15);
        margin: 25px 0;
    }

    .sidebar-menu {
        color: white;
        font-size: 14px;
        line-height: 3.9;
    }

    /* Main title */
    .main-title {
        color: #09153d;
        font-size: 47px;
        font-weight: 900;
        margin-bottom: 8px;
        letter-spacing: -1px;
    }

    .main-subtitle {
        color: #27324f;
        font-size: 15px;
        margin-bottom: 35px;
    }

    .section-title {
        color: #101848;
        font-size: 27px;
        font-weight: 850;
        margin-top: 30px;
        margin-bottom: 14px;
    }

    .horizontal-line {
        height: 1px;
        background: #d7d7df;
        margin: 25px 0 32px 0;
    }

    /* Text area */
    div[data-testid="stTextArea"] {
        border: 1px solid #d0d0dc;
        border-radius: 10px;
        padding: 14px;
        background: rgba(255, 255, 255, 0.65);
        box-shadow: 0 5px 18px rgba(56, 45, 120, 0.04);
    }

    div[data-testid="stTextArea"] textarea {
        min-height: 180px;
        border: 2px solid #a68cff !important;
        border-radius: 16px !important;
        direction: rtl;
        text-align: right;
        font-size: 18px;
        padding: 20px;
        background: white;
        color: #121736;
    }

    div[data-testid="stTextArea"] textarea:focus {
        border-color: #713cff !important;
        box-shadow: 0 0 0 2px rgba(113, 60, 255, 0.15);
    }

    /* Prediction button */
    div[data-testid="stButton"] button {
        width: 100%;
        min-height: 58px;
        border: none;
        border-radius: 15px;
        color: white;
        font-size: 16px;
        font-weight: 750;
        background: linear-gradient(
            90deg,
            #5834ff 0%,
            #ab27dc 45%,
            #ec2d8c 72%,
            #ff7132 100%
        );
        box-shadow: 0 8px 20px rgba(159, 47, 217, 0.20);
        transition: all 0.2s ease-in-out;
    }

    div[data-testid="stButton"] button:hover {
        color: white;
        border: none;
        transform: translateY(-2px);
        box-shadow: 0 11px 25px rgba(159, 47, 217, 0.30);
    }

    div[data-testid="stButton"] button:active {
        transform: translateY(0);
    }

    /* Result card */
    .result-card {
        background: linear-gradient(135deg, #f1ecff, #fff2f8);
        border: 1px solid #d8c9ff;
        border-radius: 18px;
        padding: 25px;
        margin-top: 25px;
        margin-bottom: 20px;
        box-shadow: 0 8px 25px rgba(84, 51, 170, 0.10);
        text-align: center;
    }

    .result-small-title {
        color: #6c4acb;
        font-size: 15px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .result-category {
        color: #131b4c;
        font-size: 31px;
        font-weight: 900;
        margin: 5px 0 15px 0;
    }

    .probability-label {
        color: #545b78;
        font-size: 15px;
        font-weight: 650;
    }

    .probability-value {
        color: #7a27cf;
        font-size: 43px;
        font-weight: 900;
        margin: 3px 0;
    }

    /* Probability progress bar */
    .probability-background {
        width: 100%;
        height: 17px;
        background: #e1def0;
        border-radius: 20px;
        overflow: hidden;
        margin-top: 12px;
    }

    .probability-fill {
        height: 100%;
        border-radius: 20px;
        background: linear-gradient(
            90deg,
            #5737ff,
            #b32add,
            #ed338c,
            #ff7533
        );
    }

    /* Feature cards */
    .feature-card {
        min-height: 137px;
        border-radius: 10px;
        padding: 21px 17px;
        margin-top: 5px;
    }

    .feature-card h3 {
        color: #14205a;
        font-size: 24px;
        font-weight: 850;
        margin: 0 0 14px 0;
    }

    .feature-card p {
        font-size: 14px;
        line-height: 1.65;
        margin: 0;
    }

    .blue-card {
        background: #e2ebff;
    }

    .blue-card p {
        color: #0756a4;
    }

    .green-card {
        background: #e3f5ee;
    }

    .green-card p {
        color: #16834b;
    }

    .yellow-card {
        background: #fffbe4;
    }

    .yellow-card p {
        color: #a57708;
    }

    .pink-card {
        background: #ffe5ea;
    }

    .pink-card p {
        color: #d83b47;
    }

    /* Probability table */
    .probability-row {
        background: white;
        border: 1px solid #ebe7f5;
        border-radius: 12px;
        padding: 12px 15px;
        margin-bottom: 8px;
    }

    .probability-row-title {
        color: #17204c;
        font-size: 15px;
        font-weight: 750;
    }

    .probability-row-value {
        color: #8128cf;
        float: right;
        font-size: 15px;
        font-weight: 800;
    }

    /* History cards */
    .history-card {
        background: white;
        border: 1px solid #e4dff2;
        border-left: 6px solid #7b36e8;
        border-radius: 12px;
        padding: 15px;
        margin-bottom: 10px;
    }

    .history-headline {
        color: #121a43;
        direction: rtl;
        text-align: right;
        font-size: 16px;
        margin-bottom: 8px;
    }

    .history-result {
        color: #6e31cb;
        font-weight: 750;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# LOAD MODEL
# =========================================================
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# =========================================================
# PREDICTION FUNCTION
# =========================================================
def predict_news(text, tokenizer, model, device):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256,
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    # Convert model output into probabilities
    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )[0]

    # Find class with highest probability
    predicted_id = int(
        torch.argmax(probabilities).item()
    )

    # Probability of the predicted class
    predicted_probability = float(
        probabilities[predicted_id].item()
    )

    # Convert all probabilities into a Python list
    all_probabilities = probabilities.cpu().tolist()

    return (
        predicted_id,
        predicted_probability,
        all_probabilities,
    )


# =========================================================
# SESSION STATE
# =========================================================
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Predict"

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown(
        '<div class="sidebar-logo">📰</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-title">
            Kurdish News<br>
            Classification
        </div>

        <div class="sidebar-description">
            AI-powered Sorani Kurdish news
            classification system
        </div>

        <div class="sidebar-line"></div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "🪄 Predict",
            "📊 Results History",
            "📚 Dataset",
            "🧠 Model Information",
            "📈 Performance",
            "ℹ️ About",
        ],
        label_visibility="collapsed",
    )

    st.markdown(
        '<div class="sidebar-line"></div>',
        unsafe_allow_html=True,
    )

# Remove emoji from page name
selected_page = (
    page.replace("🏠 ", "")
    .replace("🪄 ", "")
    .replace("📊 ", "")
    .replace("📚 ", "")
    .replace("🧠 ", "")
    .replace("📈 ", "")
    .replace("ℹ️ ", "")
)

# =========================================================
# HOME / PREDICT PAGE
# =========================================================
if selected_page in ["Home", "Predict"]:

    st.markdown(
        """
        <div class="main-title">
            📰 Kurdish News Classification
        </div>

        <div class="main-subtitle">
            Enter a Sorani Kurdish news headline below and
            the AI model will predict its category and probability.
        </div>

        <div class="horizontal-line"></div>

        <div class="section-title">
            📝 Kurdish News Headline
        </div>
        """,
        unsafe_allow_html=True,
    )

    news_text = st.text_area(
        "Kurdish news headline",
        placeholder="... لێرە هەواڵێکی کوردی بنووسە",
        label_visibility="collapsed",
        height=180,
    )

    predict_button = st.button(
        "🚀 Predict",
        use_container_width=True,
    )

    # =====================================================
    # PREDICTION RESULT
    # =====================================================
    if predict_button:
        if not news_text.strip():
            st.warning(
                "Please enter a Sorani Kurdish news headline first."
            )

        else:
            try:
                with st.spinner("The model is analysing the headline..."):
                    tokenizer, model, device = load_model()

                    (
                        predicted_id,
                        predicted_probability,
                        all_probabilities,
                    ) = predict_news(
                        news_text,
                        tokenizer,
                        model,
                        device,
                    )

                predicted_category = CATEGORY_NAMES.get(
                    predicted_id,
                    f"Category {predicted_id}",
                )

                predicted_category_sorani = (
                    CATEGORY_NAMES_SORANI.get(
                        predicted_id,
                        "",
                    )
                )

                probability_percentage = (
                    predicted_probability * 100
                )

                # Main result and probability
                render_html(
                    f"""
                    <div class="result-card">
                        <div class="result-small-title">
                            AI Prediction Result
                        </div>
                        <div class="result-category">
                            {predicted_category}
                            &nbsp; | &nbsp;
                            {predicted_category_sorani}
                        </div>
                        <div class="probability-label">
                            Prediction Probability
                        </div>
                        <div class="probability-value">
                            {probability_percentage:.2f}%
                        </div>
                        <div class="probability-background">
                            <div class="probability-fill"
                                 style="width:{probability_percentage:.2f}%;">
                            </div>
                        </div>
                    </div>
                    """
                )

                # Save result in history
                st.session_state.prediction_history.insert(
                    0,
                    {
                        "headline": news_text,
                        "category": predicted_category,
                        "category_sorani": predicted_category_sorani,
                        "probability": probability_percentage,
                        "time": datetime.now().strftime(
                            "%Y-%m-%d %H:%M"
                        ),
                    },
                )

                # Show all category probabilities
                with st.expander(
                    "📊 View probability for every category"
                ):
                    probability_data = []

                    for class_id, probability in enumerate(
                        all_probabilities
                    ):
                        class_name = CATEGORY_NAMES.get(
                            class_id,
                            f"Category {class_id}",
                        )

                        class_name_sorani = (
                            CATEGORY_NAMES_SORANI.get(
                                class_id,
                                "",
                            )
                        )

                        probability_data.append(
                            {
                                "Category": (
                                    f"{class_name} - "
                                    f"{class_name_sorani}"
                                ),
                                "Probability": (
                                    probability * 100
                                ),
                            }
                        )

                    # Highest probability first
                    probability_data = sorted(
                        probability_data,
                        key=lambda item: item["Probability"],
                        reverse=True,
                    )

                    for item in probability_data:
                        value = item["Probability"]

                        render_html(
                            f"""
                            <div class="probability-row">
                                <span class="probability-row-title">
                                    {item["Category"]}
                                </span>
                                <span class="probability-row-value">
                                    {value:.2f}%
                                </span>
                                <div class="probability-background">
                                    <div class="probability-fill"
                                         style="width:{value:.2f}%;">
                                    </div>
                                </div>
                            </div>
                            """
                        )

            except Exception as error:
                st.error(
                    "The model could not be loaded or used."
                )

                st.code(str(error))

                st.info(
                    f"Make sure the folder named '{MODEL_PATH}' is beside "
                    "app.py and contains the model and tokenizer files."
                )

    # =====================================================
    # FEATURE CARDS
    # =====================================================
    st.markdown(
        '<div class="horizontal-line"></div>',
        unsafe_allow_html=True,
    )

    column1, column2, column3, column4 = st.columns(4)

    with column1:
        st.markdown(
            """
            <div class="feature-card blue-card">
                <h3>🎯 Accurate</h3>
                <p>
                    Classifies Kurdish headlines using
                    an advanced language model.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with column2:
        st.markdown(
            """
            <div class="feature-card green-card">
                <h3>⚡ Fast</h3>
                <p>
                    Produces the predicted category
                    and probability within seconds.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with column3:
        st.markdown(
            """
            <div class="feature-card yellow-card">
                <h3>🛡️ Reliable</h3>
                <p>
                    Trained and evaluated using a
                    Sorani Kurdish news dataset.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with column4:
        st.markdown(
            """
            <div class="feature-card pink-card">
                <h3>📊 Insightful</h3>
                <p>
                    Displays the probability for
                    every available news category.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# =========================================================
# RESULTS HISTORY PAGE
# =========================================================
elif selected_page == "Results History":

    st.markdown(
        """
        <div class="main-title">
            📊 Results History
        </div>

        <div class="main-subtitle">
            Review headlines previously classified during
            this application session.
        </div>

        <div class="horizontal-line"></div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.prediction_history:
        st.info(
            "There are no prediction results yet. "
            "Open the Predict page and classify a headline."
        )

    else:
        clear_button = st.button(
            "🗑️ Clear Results History"
        )

        if clear_button:
            st.session_state.prediction_history = []
            st.rerun()

        for result in st.session_state.prediction_history:
            st.markdown(
                f"""
                <div class="history-card">
                    <div class="history-headline">
                        {result["headline"]}
                    </div>

                    <div class="history-result">
                        Category:
                        {result["category"]} |
                        {result["category_sorani"]}
                    </div>

                    <div class="history-result">
                        Probability:
                        {result["probability"]:.2f}%
                    </div>

                    <div style="
                        color:#777;
                        font-size:12px;
                        margin-top:6px;
                    ">
                        {result["time"]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# =========================================================
# DATASET PAGE
# =========================================================
elif selected_page == "Dataset":

    st.markdown(
        """
        <div class="main-title">
            📚 Dataset
        </div>

        <div class="main-subtitle">
            Information about the Sorani Kurdish news
            classification dataset.
        </div>

        <div class="horizontal-line"></div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("News Categories")

    for category_id, category_name in CATEGORY_NAMES.items():
        sorani_name = CATEGORY_NAMES_SORANI.get(
            category_id,
            ""
        )

        st.write(
            f"**Category {category_id}:** "
            f"{category_name} — {sorani_name}"
        )

# =========================================================
# MODEL INFORMATION PAGE
# =========================================================
elif selected_page == "Model Information":

    st.markdown(
        """
        <div class="main-title">
            🧠 Model Information
        </div>

        <div class="main-subtitle">
            Technical information about the Kurdish
            news classification model.
        </div>

        <div class="horizontal-line"></div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        ### Model task

        The model receives a Sorani Kurdish news headline
        and predicts the most likely news category.

        ### Input length

        The application uses a maximum input length of
        **256 tokens**.

        ### Probability calculation

        The raw model outputs are converted to probabilities
        using the **Softmax function**. The category with the
        highest probability becomes the final prediction.
        """
    )

# =========================================================
# PERFORMANCE PAGE
# =========================================================
elif selected_page == "Performance":

    st.markdown(
        """
        <div class="main-title">
            📈 Model Performance
        </div>

        <div class="main-subtitle">
            Add your final model accuracy, precision,
            recall and F1-score here.
        </div>

        <div class="horizontal-line"></div>
        """,
        unsafe_allow_html=True,
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("Test Accuracy", "Add value")
    metric2.metric("Precision", "Add value")
    metric3.metric("Recall", "Add value")
    metric4.metric("F1-score", "Add value")

# =========================================================
# ABOUT PAGE
# =========================================================
elif selected_page == "About":

    st.markdown(
        """
        <div class="main-title">
            ℹ️ About
        </div>

        <div class="main-subtitle">
            About the Kurdish News Classification system.
        </div>

        <div class="horizontal-line"></div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        This application uses artificial intelligence to
        classify Sorani Kurdish news headlines.

        The result includes:

        - The predicted news category
        - The Sorani category name
        - The prediction probability
        - The probabilities of all categories
        - A temporary prediction history
        """
    )