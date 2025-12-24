#Movie recommender project 
import pandas as pd
import numpy as np
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Data Load
movies = pd.read_csv('tmdb_5000_movies.csv')
credits = pd.read_csv('tmdb_5000_credits.csv')

# Merge Datasets
movies = movies.merge(credits, on='title')

# Keep Useful Columns
movies = movies[['movie_id','title','overview','genres','keywords','cast','crew']]

# Helper Function
def convert(text):
    L = []
    for i in ast.literal_eval(text):
        L.append(i['name'])
    return L

movies.dropna(inplace=True)

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)
movies['cast'] = movies['cast'].apply(lambda x: convert(x)[:3])

def fetch_director(text):
    for i in ast.literal_eval(text):
        if i['job'] == 'Director':
            return [i['name']]
    return []

movies['crew'] = movies['crew'].apply(fetch_director)

# Combine All Features
movies['tags'] = movies['overview'] + ' ' + \
                 movies['genres'].apply(lambda x: " ".join(x)) + ' ' + \
                 movies['keywords'].apply(lambda x: " ".join(x)) + ' ' + \
                 movies['cast'].apply(lambda x: " ".join(x)) + ' ' + \
                 movies['crew'].apply(lambda x: " ".join(x))

new_df = movies[['movie_id','title','tags']]
new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())

# Vectorization
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()

similarity = cosine_similarity(vectors)

# Recommendation Function
def recommend(movie):
    movie_index = new_df[new_df['title'] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)),
                          reverse=True,
                          key=lambda x: x[1])[1:6]
    return [new_df.iloc[i[0]].title for i in movies_list]
