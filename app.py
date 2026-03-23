import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="MediBrief AI",
    page_icon="🩺",
    layout="wide"
)

# -----------------------------
# SIDEBAR (CONTROL PANEL)
# -----------------------------
st.sidebar.title("⚙️ Settings")

theme = st.sidebar.selectbox("Theme", ["Light", "Dark"])
max_len = st.sidebar.slider("Summary Length", 30, 150, 60)
min_len = st.sidebar.slider("Min Length", 10, 50, 20)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 Example Notes")

example = st.sidebar.selectbox(
    "Try an example:",
    ["None",
     "Hip Fracture Case",
     "Heart Attack Case",
     "Kidney Disease Case"]
)

example_texts = {
    "Hip Fracture Case": """Patient is a 65-year-old male admitted after a fall. Right hip fracture and mild head trauma. Surgery performed. Stable recovery.""",

    "Heart Attack Case": """58-year-old female with diabetes presented with chest pain. Diagnosed with myocardial infarction. Angioplasty performed successfully.""",

    "Kidney Disease Case": """72-year-old male with chronic kidney disease admitted for weakness. Dialysis initiated. Advised renal diet."""
}

# -----------------------------
# THEME STYLING
# -----------------------------
if theme == "Dark":
    st.markdown("""
        <style>
        .stApp { background-color: #0e1117; color: white; }
        </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
        <style>
        .stApp { background-color: #f4f6f9; }
        </style>
    """, unsafe_allow_html=True)

# -----------------------------
# HEADER
# -----------------------------
st.markdown("""
    <h1 style='text-align:center; color:#2E86C1;'>🩺 MediBrief AI</h1>
    <p style='text-align:center; font-size:18px;'>
    AI-powered Clinical Note Summarization with Explainability
    </p>
""", unsafe_allow_html=True)

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("t5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
    return tokenizer, model

tokenizer, model = load_model()

# -----------------------------
# XAI FUNCTION
# -----------------------------
def extract_keywords(text):
    stop_words = set(stopwords.words('english'))
    words = text.split()

    keywords = [
        word for word in words
        if word.lower() not in stop_words and len(word) > 4
    ]

    return list(set(keywords))[:10]

# -----------------------------
# INPUT SECTION
# -----------------------------
st.markdown("### 📝 Clinical Note Input")

if example != "None":
    clinical_note = st.text_area(
        "Input",
        value=example_texts[example],
        height=200
    )
else:
    clinical_note = st.text_area(
        "Input",
        placeholder="Paste clinical notes here...",
        height=200
    )

# -----------------------------
# GENERATE BUTTON
# -----------------------------
if st.button("🚀 Generate Summary"):

    if clinical_note.strip() == "":
        st.warning("⚠️ Please enter a clinical note.")
    else:
        with st.spinner("Analyzing clinical data..."):

            inputs = tokenizer(
                "summarize: " + clinical_note,
                return_tensors="pt",
                truncation=True
            )

            summary_ids = model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=max_len,
                min_length=min_len,
                do_sample=True,
                temperature=0.7,
                top_k=50,
                top_p=0.9
            )

            summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

        # -----------------------------
        # OUTPUT LAYOUT
        # -----------------------------
        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("### 📝 Summary")
            st.success(summary)

            # Download button
            st.download_button(
                label="⬇️ Download Summary",
                data=summary,
                file_name="summary.txt",
                mime="text/plain"
            )

        with col2:
            st.markdown("### 🔍 Key Insights")
            keywords = extract_keywords(clinical_note)
            st.info(", ".join(keywords))

            st.markdown("### 📊 Stats")
            st.metric("Input Length", len(clinical_note.split()))
            st.metric("Summary Length", len(summary.split()))

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center;'>🚀 Built for AI Healthcare Innovation</p>",
    unsafe_allow_html=True
)
