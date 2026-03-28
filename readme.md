# 🧠 Duplicate Question Detection using NLP

This project is a Machine Learning-based web application that detects whether two questions are duplicates or not.

Built using NLP techniques, feature engineering, and a Random Forest model, the app allows users to input two questions and get a prediction with confidence.

---

## 🚀 Features

- Text preprocessing (cleaning, normalization)
- Token-based similarity features
- Fuzzy matching features
- Length-based features
- Real-time prediction using Streamlit UI
- Confidence score output

---

## 🛠️ Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- NLTK
- RapidFuzz
- Streamlit

---

## 📂 Project Structure

---

## ⚙️ Installation

1. Clone the repository:

```bash
git clone https://github.com/your-username/duplicate-question-detector.git
cd duplicate-question-detector

python -c "import nltk; nltk.download('stopwords')"

streamlit run app.py

🧪 Example
Question 1	Question 2	Result
What is AI?	What is artificial intelligence?	✅ Duplicate
What is Python?	What is Java?	❌ Not Duplicate

📊 Model Details
Algorithm: Random Forest Classifier
Features Used:
Word overlap features
Token features (stopwords, common words)
Length-based features
Fuzzy similarity scores

🚀 Future Improvements
Use Sentence Transformers / BERT
Add TF-IDF features
Improve UI/UX
Deploy on cloud (Streamlit Cloud / AWS)
🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first.