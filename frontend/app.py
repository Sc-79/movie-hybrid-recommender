import ast
import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATA_DIR = "data"
MOVIES_FILE = os.path.join(DATA_DIR, "tmdb_5000_movies.csv")
CREDITS_FILE = os.path.join(DATA_DIR, "tmdb_5000_credits.csv")

st.set_page_config(page_title="Movie Hybrid Recommender", layout="wide")


# -----------------------------------------------------------------------------
# Helper Functions (JSON Parsing)
# -----------------------------------------------------------------------------
def parse_names(text, limit=None):
    """Extract 'name' fields from JSON-like strings and remove spaces."""
    try:
        items = ast.literal_eval(text)
        names = [item["name"].replace(" ", "") for item in items]
        return names[:limit] if limit else names
    except (ValueError, SyntaxError, TypeError):
        return []


def get_director(text):
    """Extract the Director's name from the crew JSON string."""
    try:
        items = ast.literal_eval(text)
        for item in items:
            if item.get("job") == "Director":
                return [item["name"].replace(" ", "")]
        return []
    except (ValueError, SyntaxError, TypeError):
        return []


# -----------------------------------------------------------------------------
# Data Loading & Model Training (Cached for Fast Performance)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading TMDB dataset and training hybrid model...")
def load_and_train():
    if not os.path.exists(MOVIES_FILE) or not os.path.exists(CREDITS_FILE):
        return None, None

    movies = pd.read_csv(MOVIES_FILE)
    credits = pd.read_csv(CREDITS_FILE)

    # Merge datasets on title
    df = movies.merge(credits, on="title")
    df = df[
        [
            "movie_id",
            "title",
            "overview",
            "genres",
            "keywords",
            "cast",
            "crew",
            "vote_average",
            "vote_count",
            "popularity",
            "release_date",
        ]
    ].copy()

    df.dropna(subset=["overview", "title"], inplace=True)
    df.drop_duplicates(subset=["title"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Feature engineering
    df["genres_list"] = df["genres"].apply(parse_names)
    df["keywords_list"] = df["keywords"].apply(parse_names)
    df["cast_list"] = df["cast"].apply(lambda x: parse_names(x, limit=3))
    df["director_list"] = df["crew"].apply(get_director)
    df["overview_list"] = df["overview"].apply(lambda x: x.split())

    df["tags"] = (
        df["overview_list"]
        + df["genres_list"]
        + df["keywords_list"]
        + df["cast_list"]
        + df["director_list"]
    )
    df["tags_str"] = df["tags"].apply(lambda x: " ".join(x).lower())

    # TF-IDF Vectorization & Cosine Similarity
    tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["tags_str"])
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # Clean dataframe for display
    movies_clean = df[
        [
            "movie_id",
            "title",
            "overview",
            "genres_list",
            "director_list",
            "vote_average",
            "vote_count",
            "popularity",
            "release_date",
        ]
    ].copy()
    movies_clean["genres_display"] = movies_clean["genres_list"].apply(lambda x: ", ".join(x))
    movies_clean["director_display"] = movies_clean["director_list"].apply(lambda x: ", ".join(x))

    # IMDB Weighted Rating (Bayesian Smoothing)
    C = movies_clean["vote_average"].mean()
    m = movies_clean["vote_count"].quantile(0.75)

    def weighted_rating(row):
        v = row["vote_count"]
        R = row["vote_average"]
        if v == 0:
            return C
        return (v / (v + m) * R) + (m / (v + m) * C)

    movies_clean["weighted_score"] = movies_clean.apply(weighted_rating, axis=1)

    return movies_clean, similarity_matrix


def get_recommendations(movies_df, similarity_matrix, title, top_k=6, content_weight=0.75):
    matches = movies_df[movies_df["title"].str.lower() == title.lower()]
    if matches.empty:
        return []

    idx = matches.index[0]
    sim_scores = similarity_matrix[idx]

    max_wr = movies_df["weighted_score"].max()
    min_wr = movies_df["weighted_score"].min()
    wr_norm = (movies_df["weighted_score"].values - min_wr) / (max_wr - min_wr + 1e-9)

    hybrid_scores = content_weight * sim_scores + (1.0 - content_weight) * wr_norm
    sorted_indices = np.argsort(hybrid_scores)[::-1]

    recs = []
    for i in sorted_indices:
        if i == idx:
            continue
        row = movies_df.iloc[i]
        recs.append(
            {
                "movie_id": int(row["movie_id"]),
                "title": row["title"],
                "genres": row["genres_display"],
                "director": row["director_display"],
                "vote_average": round(float(row["vote_average"]), 2),
                "weighted_score": round(float(row["weighted_score"]), 2),
                "similarity_score": round(float(sim_scores[i]), 4),
                "hybrid_score": round(float(hybrid_scores[i]), 4),
                "overview": row["overview"],
            }
        )
        if len(recs) >= top_k:
            break

    return recs


# -----------------------------------------------------------------------------
# Streamlit UI
# -----------------------------------------------------------------------------
st.title("Movie Hybrid Recommender Engine")
st.caption("Single-File Edition • TF-IDF + Cosine Similarity + IMDB Weighted Rating (TMDB 5000)")

movies_df, similarity_matrix = load_and_train()

if movies_df is None:
    st.error(
        f"Dataset files not found! Please place `tmdb_5000_movies.csv` and "
        f"`tmdb_5000_credits.csv` inside the `{DATA_DIR}/` folder."
    )
    st.stop()

titles = sorted(movies_df["title"].tolist())

with st.sidebar:
    st.header("Controls")
    default_idx = titles.index("Avatar") if "Avatar" in titles else 0
    selected_movie = st.selectbox("Select a Movie", titles, index=default_idx)
    top_k = st.slider("Number of Recommendations", 3, 15, 6)
    content_weight = st.slider(
        "Content Similarity Weight (α)",
        min_value=0.0,
        max_value=1.0,
        value=0.75,
        step=0.05,
        help="1.0 = pure plot/cast similarity. 0.0 = pure IMDB weighted rating.",
    )
    st.markdown("---")
    st.metric("Total Movies Indexed", len(movies_df))

recs = get_recommendations(movies_df, similarity_matrix, selected_movie, top_k, content_weight)

if recs:
    df_recs = pd.DataFrame(recs)
    st.subheader(f"Top {top_k} Recommendations for: {selected_movie}")

    fig = px.bar(
        df_recs,
        x="title",
        y=["similarity_score", "hybrid_score"],
        barmode="group",
        title="Similarity Score vs Hybrid Score",
        labels={"value": "Score", "title": "Movie", "variable": "Metric"},
    )
    st.plotly_chart(fig, use_container_width=True)

    cols = st.columns(2)
    for idx, rec in enumerate(recs):
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"### {idx + 1}. {rec['title']}")
                st.markdown(
                    f"**Director:** {rec['director'] or 'N/A'} | "
                    f"**Genres:** {rec['genres'] or 'N/A'}"
                )
                st.markdown(
                    f"**Rating:** {rec['vote_average']}/10 | "
                    f"**Similarity:** `{rec['similarity_score']}` | "
                    f"**Hybrid Score:** `{rec['hybrid_score']}`"
                )
                st.write(rec["overview"][:220] + "...")