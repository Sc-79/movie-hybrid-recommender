import os
import shutil
import kagglehub

# 1. Download latest version of the TMDB 5000 Movie Dataset
print("Downloading TMDB 5000 dataset from Kaggle...")
path = kagglehub.dataset_download("tmdb/tmdb-movie-metadata")
print("Downloaded to cache:", path)

# 2. Ensure local 'data/' folder exists
target_dir = "data"
os.makedirs(target_dir, exist_ok=True)

# 3. Copy the two CSV files into 'data/'
for filename in ["tmdb_5000_movies.csv", "tmdb_5000_credits.csv"]:
    src = os.path.join(path, filename)
    dst = os.path.join(target_dir, filename)
    if os.path.exists(src):
        shutil.copy2(src, dst)
        print(f"Copied: {filename} -> {dst}")
    else:
        print(f"Not found in cache: {filename}")

print("Done! You can now run: streamlit run app.py")