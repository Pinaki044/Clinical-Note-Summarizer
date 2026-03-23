# 🩺 Clinical Notes Summarizer (BioBERT + T5)

## 📌 Overview

This project is an AI-powered clinical note summarization system designed to assist healthcare professionals by converting lengthy medical notes into concise summaries.

It leverages transformer-based NLP models to generate meaningful summaries and provide basic explainability through keyword extraction.

---

## 🚀 Features

* 🧠 **Abstractive Summarization** using T5 Transformer
* 🔍 **Explainable AI (XAI)** via keyword highlighting
* 📊 Clean and interactive **Streamlit UI**
* ⚡ Fast inference with cached models
* 🎨 Startup-style UI with medical-themed design

---

## 🏗️ Tech Stack

* Python
* Streamlit
* Hugging Face Transformers
* PyTorch
* NLTK

---

## 🧪 How It Works

1. User inputs a clinical note
2. The model processes the text using:

   * T5 (Text-to-Text Transformer)
3. Generates a concise summary
4. Extracts key medical terms for explainability

---

## 📷 Demo

<img width="800" alt="App Screenshot" src="your_image_here.png">

---

## ⚙️ Installation

```bash
git clone https://github.com/YOUR_USERNAME/Clinical-Notes-Summarizer.git
cd Clinical-Notes-Summarizer
pip install -r requirements.txt
```

---

## ▶️ Run the App

```bash
streamlit run app.py
```

---

## 📂 Project Structure

```
├── app.py                  # Streamlit UI
├── medical_data.csv        # Dataset (optional)
├── Biobert.ipynb          # Model experimentation
├── 01_data_exploration.ipynb  # Data analysis
├── README.md
```

---

## 📊 Example

**Input:**

```
Patient presented with chest pain radiating to the left arm...
```

**Output:**

```
67-year-old patient with chest pain underwent angioplasty with stent placement.
```

---

## ⚠️ Limitations

* Uses **t5-small**, so summaries may sometimes copy input text
* Not fine-tuned on large clinical datasets
* Basic XAI (keyword-based)

---

## 🔮 Future Improvements

* Fine-tune BioBERT/T5 on clinical datasets
* Add attention visualization (true XAI)
* Improve UI with charts and analytics
* Deploy on cloud (Streamlit Cloud / AWS)

---




