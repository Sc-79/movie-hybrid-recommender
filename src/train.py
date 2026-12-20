import ast
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def parse_names(text, limit=None):
    """JSON স্ট্রিং থেকে 'name' ফিল্ড বের করে স্পেস বাদ দিয়ে লিস্ট বানায়।"""
    try:
        items = ast.literal_eval(text)
        names = [item["name"].replace(" ", "") for item in items]
        return names[:limit] if limit else names
    except (ValueError, SyntaxError, TypeError):
        return []


def get_director(text):
    """crew কলাম থেকে শুধুমাত্র Director-এর নাম বের করে।"""
    try:
        items = ast.literal_eval(text)
        for item in items:
            if item.get("job") == "Director":
                return [item["name"].replace(" ", "")]
        return []
    except (ValueError, SyntaxError, TypeError):
        return []


def train_model():
    print("Loading Kaggle TMDB datasets...")
    movies = pd.read_csv(os.path.join(DATA_DIR, "tmdb_5000_movies.csv"))
    credits = pd.read_csv(os.path.join(DATA_DIR, "tmdb_5000_credits.csv"))

    # title দিয়ে মার্জ করা
    df = movies.merge(credits, on="title")

    # প্রয়োজনীয় কলাম রাখা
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

    print("Extracting JSON features (genres, keywords, top 3 cast, director)...")
    df["genres_list"] = df["genres"].apply(parse_names)
    df["keywords_list"] = df["keywords"].apply(parse_names)
    df["cast_list"] = df["cast"].apply(lambda x: parse_names(x, limit=3))
    df["director_list"] = df["crew"].apply(get_director)
    df["overview_list"] = df["overview"].apply(lambda x: x.split())

    # সব টেক্সট মিলিয়ে একটি 'tags' কলাম তৈরি
    df["tags"] = (
        df["overview_list"]
        + df["genres_list"]
        + df["keywords_list"]
        + df["cast_list"]
        + df["director_list"]
    )
    df["tags_str"] = df["tags"].apply(lambda x: " ".join(x).lower())

    print("Vectorizing tags with TF-IDF...")
    # max_features=5000 দিয়ে ডাইমেনশনালিটি ও মেমোরি অপ্টিমাইজেশন
    tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["tags_str"])

    print(f"TF-IDF Matrix Shape: {tfidf_matrix.shape}")
    print("Computing Cosine Similarity matrix...")
    similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # ড্যাশবোর্ডে দেখানোর জন্য ক্লিন ডেটাফ্রেম
    movies_clean = df[
        ["movie_id", "title", "overview", "genres_list", "director_list", "vote_average", "vote_count", "popularity", "release_date"]
    ].copy()
    movies_clean["genres_display"] = movies_clean["genres_list"].apply(lambda x: ", ".join(x))
    movies_clean["director_display"] = movies_clean["director_list"].apply(lambda x: ", ".join(x))

    # Weighted Rating (IMDB Formula) - Cold Start এবং জনপ্রিয়তা ব্যালেন্স করার জন্য
    C = movies_clean["vote_average"].mean()
    m = movies_clean["vote_count"].quantile(0.75)

    def weighted_rating(row):
        v = row["vote_count"]
        R = row["vote_average"]
        if v == 0:
            return C
        return (v / (v + m) * R) + (m / (v + m) * C)

    movies_clean["weighted_score"] = movies_clean.apply(weighted_rating, axis=1)

    # মডেল ও ডেটা সেভ করা
    joblib.dump(movies_clean, os.path.join(MODEL_DIR, "movies_clean.pkl"))
    joblib.dump(similarity, os.path.join(MODEL_DIR, "similarity_matrix.pkl"))
    print("Training complete! Saved models/movies_clean.pkl and models/similarity_matrix.pkl")


if __name__ == "__main__":
    train_model()