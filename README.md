# ✈️ WanderLust AI: Hybrid Travel Recommender

**WanderLust AI** is a sophisticated recommendation engine developed for the BSc Hons in Artificial Intelligence program at the University of Moratuwa. It solves the "Information Overload" and "Cold Start" problems in travel by blending Collaborative Filtering with AI-driven Content Analysis.

---

## 🚀 Features

* **Hybrid Engine:** Combines **SVD (Singular Value Decomposition)** for social-based filtering and **Sentence-BERT** for semantic content understanding.
* **Cold Start Support:** A dedicated module for new users to get recommendations based on natural language preferences.
* **Interactive UI:** A fully functional dashboard built with **Streamlit** for real-time interaction.
* **Dynamic Weighting:** Adjustable Alpha ($\alpha$) slider to prioritize either AI similarity or user-behavior patterns.

---

## 🛠️ Tech Stack & Libraries

The project is built using **Python 3.10+** and the following specialized AI libraries:

| Library | Purpose |
| :--- | :--- |
| **Streamlit** | Web interface and interactive dashboard. |
| **Sentence-Transformers** | Generating LLM-based embeddings (`all-MiniLM-L6-v2`). |
| **Surprise** | Scikit-learn based library for Matrix Factorization (SVD). |
| **Scikit-learn** | Calculating Cosine Similarity and evaluation metrics. |
| **Pandas / NumPy** | Data manipulation and vector math. |

---

## 📋 Installation & Setup

1. **Create a Virtual Environment::**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
   
2. **Install Dependencies::**
   ```bash
   pip install streamlit pandas numpy sentence-transformers scikit-surprise scikit-learn
   ```
   
3. **Data Placement: Ensure your data/ folder contains:**
   - Expanded_Destinations.csv 
   - Final_Updated_Expanded_UserHistory.csv

## 🏃 How to Run
**To launch the interactive dashboard, run:**
   ```bash
   streamlit run app.py
   ```


---

## 📊 Expected Output & Evaluation

The model is evaluated based on its ability to minimize prediction error and maximize relevance:

* **Accuracy:** Measured using **RMSE (Root Mean Square Error)**. The SVD model achieves a significantly lower error (~1.43) compared to the Random Baseline (~1.81).
* **Ranking:** Evaluated via **Precision@10**, ensuring the top recommendations are actually relevant to the user’s tastes.
* **Semantic Matching:** Cold-start recommendations utilize **vector space similarity** to find destinations that match the "vibe" of user input, even if keywords don't match exactly.