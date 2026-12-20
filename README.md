# 🎬 Movie Hybrid Recommender Engine (TMDB 5000)

An industry-style **Hybrid Movie Recommendation System** built with **Scikit-Learn (TF-IDF + Cosine Similarity)**, **IMDB Weighted Rating Formula**, **FastAPI**, and **Streamlit + Plotly**.

Unlike basic keyword matchers, this engine combines **NLP Content-Based Filtering** with a **Popularity/Quality Bayesian Prior** to solve quality skew and cold-start ranking issues.

---

## 🏗️ System Architecture

```text
Kaggle TMDB 5000 CSVs (movies + credits)
          │
          ▼
  src/train.py (Offline Pipeline)
   ├── JSON Parsing (genres, keywords, top 3 cast, director)
   ├── Text Tag Engineering & Normalization
   ├── TF-IDF Vectorization (max_features=5000, stop_words='english')
   ├── Cosine Similarity Matrix Computation (N × N)
   └── IMDB Weighted Rating (Bayesian Smoothing)
          │
          ▼
  models/ (movies_clean.pkl, similarity_matrix.pkl)
          │
          ▼
  api/main.py (FastAPI Serving Layer)
   └── Hybrid Scoring: α × Similarity + (1 − α) × Normalized Weighted Rating
          │
          ▼
  frontend/app.py (Streamlit + Plotly Interactive Dashboard)
```

---

## 🧮 Mathematical Foundations (How It Works)

### 1. TF-IDF Vectorization
Each movie is converted into a 5,000-dimensional sparse vector using Term Frequency–Inverse Document Frequency:
$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \log\left(\frac{N}{\text{DF}(t)}\right)$$
This down-weights generic words (e.g., "movie", "life") and boosts distinctive terms (e.g., director names, niche genres, sci-fi keywords).

### 2. Cosine Similarity
To measure similarity between movie vector $A$ and movie vector $B$ regardless of overview length:
$$\cos(\theta) = \frac{A \cdot B}{\Vert{}A\Vert{} \Vert{}B\Vert{}}$$
Values range from `0.0` (completely unrelated) to `1.0` (identical tag profile).

### 3. IMDB Weighted Rating (Bayesian Average)
Prevents movies with 1 five-star vote from outranking classics with 5,000 votes:
$$WR = \left(\frac{v}{v + m} \cdot R\right) + \left(\frac{m}{v + m} \cdot C\right)$$
- $v$: vote count for the movie  
- $m$: 75th percentile minimum votes threshold  
- $R$: average rating of the movie  
- $C$: mean vote across the entire dataset  

### 4. Hybrid Ranking Score
$$\text{Score} = \alpha \cdot \text{CosineSim} + (1 - \alpha) \cdot \text{WR}_{\text{norm}}$$
Users can tune $\alpha \in [0, 1]$ live in the dashboard.

---

## ⚙️ Optimization & Engineering Decisions

- **Name Concatenation (`"James Cameron"` → `"JamesCameron"`):** Prevents token collisions between different people sharing a first or last name (e.g., *James Cameron* vs. *James Wan*).
- **Dimensionality Control (`max_features=5000`):** Caps vocabulary size to keep the TF-IDF matrix compact and fast during inference.
- **Top-3 Cast Extraction:** Focuses similarity on lead actors instead of noisy minor roles.
- **Model Caching:** Precomputed matrices are serialized via `joblib` so FastAPI serves recommendations in milliseconds without retraining.

---

## 🚀 Setup & Run (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place Kaggle datasets inside data/
#    - data/tmdb_5000_movies.csv
#    - data/tmdb_5000_credits.csv

# 4. Train & serialize the model
python src/train.py

# 5. Start FastAPI backend (Terminal 1)
uvicorn api.main:app --reload

# 6. Start Streamlit frontend (Terminal 2)
streamlit run frontend/app.py
```

---

## 🎤 Key Interview Questions & Answers

1. **Why Cosine Similarity instead of Euclidean Distance?**  
   Text vectors are high-dimensional and sparse. Euclidean distance is sensitive to vector magnitude (longer plot descriptions look farther apart), whereas Cosine Similarity measures the *angle* between vectors, focusing purely on shared direction/meaning.

2. **How do you handle the Cold-Start Problem?**  
   New movies have no user ratings or watch history. Because this system uses **Content-Based TF-IDF** (plot, cast, director, genres) combined with a **Bayesian global mean ($C$)**, it can immediately recommend brand-new items without needing prior user interactions.

3. **Why use TF-IDF over CountVectorizer?**  
   `CountVectorizer` treats frequent words equally, while `TF-IDF` penalizes words appearing in almost every movie, making rare identifiers (like a specific director or sub-genre) far more informative.

4. **How would you scale this to 10 million movies?**  
   Precomputing an $N \times N$ similarity matrix is $O(N^2)$ in memory and impractical at 10M scale. In production, we would switch to **Approximate Nearest Neighbors (ANN)** using **FAISS**, **ScaNN**, or **Milvus**, paired with dense embeddings from Sentence-Transformers or a Two-Tower Neural Network.