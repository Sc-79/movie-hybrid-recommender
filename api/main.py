import os
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query

app = FastAPI(title="Movie Hybrid Recommender API", version="1.0.0")

MODEL_DIR = "models"
movies_df = joblib.load(os.path.join(MODEL_DIR, "movies_clean.pkl"))
similarity_matrix = joblib.load(os.path.join(MODEL_DIR, "similarity_matrix.pkl"))

# ম্যাক্স ওয়েটেড স্কোর নরমালাইজ করার জন্য
max_wr = movies_df["weighted_score"].max()
min_wr = movies_df["weighted_score"].min()


@app.get("/health")
def health_check():
    return {"status": "ok", "total_movies": int(len(movies_df))}


@app.get("/movies")
def list_movies():
    return {"titles": sorted(movies_df["title"].tolist())}


@app.get("/recommend")
def recommend(
    title: str = Query(..., description="Exact movie title"),
    top_k: int = Query(5, ge=1, le=20),
    content_weight: float = Query(0.75, ge=0.0, le=1.0),
):
    matches = movies_df[movies_df["title"].str.lower() == title.lower()]
    if matches.empty:
        raise HTTPException(status_code=404, detail=f"Movie '{title}' not found.")

    idx = matches.index[0]
    sim_scores = similarity_matrix[idx]

    # Hybrid Score: alpha * similarity + (1 - alpha) * normalized_weighted_rating
    wr_norm = (movies_df["weighted_score"].values - min_wr) / (max_wr - min_wr + 1e-9)
    hybrid_scores = content_weight * sim_scores + (1.0 - content_weight) * wr_norm

    # নিজের মুভি বাদ দিয়ে টপ K বের করা
    sorted_indices = np.argsort(hybrid_scores)[::-1]
    recommendations = []
    for i in sorted_indices:
        if i == idx:
            continue
        row = movies_df.iloc[i]
        recommendations.append(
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
        if len(recommendations) >= top_k:
            break

    return {
        "query_movie": matches.iloc[0]["title"],
        "content_weight": content_weight,
        "recommendations": recommendations,
    }