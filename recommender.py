import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

def load_data(file_path='books.csv'):
    """
    Load data and handle missing values for critical columns used in recommendations.
    """
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        return pd.DataFrame()

    # Fill NaNs for text columns
    df['description'] = df['description'].fillna('')
    df['genres'] = df['genres'].fillna('')
    df['author'] = df['author'].fillna('Unknown')
    df['title'] = df['title'].fillna('Unknown Title')
    
    # Clean up genres field (since it might look like "['Fantasy', 'Magic']" string)
    def clean_genres(g):
        if not isinstance(g, str):
            return ""
        g = g.replace('[', '').replace(']', '').replace("'", '').replace('"', '')
        return g.replace(',', ' ')
    
    df['cleaned_genres'] = df['genres'].apply(clean_genres)
    
    # Create a combined feature for recommendations
    df['combined_features'] = df['cleaned_genres'] + " " + df['description']
    
    return df

def build_similarity_matrix(df):
    """
    Build TF-IDF vectors and compute cosine similarity matrix.
    """
    if df.empty:
        return None, None
        
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['combined_features'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    return cosine_sim, tfidf

def recommend_by_title(title, df, cosine_sim, top_n=10):
    """
    Recommend books based on a given book title.
    """
    if df.empty or cosine_sim is None:
        return pd.DataFrame()
        
    # Make case-insensitive match
    idx_list = df[df['title'].str.lower().str.contains(title.lower(), na=False)].index.tolist()
    
    if not idx_list:
        return pd.DataFrame() # No match found
        
    idx = idx_list[0] # Take the first match
    
    # Get pairwise similarity scores for all books relative to this book
    sim_scores = list(enumerate(cosine_sim[idx]))
    
    # Sort books based on similarity scores
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Get indices of top similar books (excluding the book itself)
    top_indices = [i[0] for i in sim_scores[1:top_n+1]]
    
    return df.iloc[top_indices]

def recommend_by_tropes(tropes_list, df, tfidf, top_n=10):
    """
    Recommend books based on a list of selected tropes/genres.
    The TF-IDF model is used to transform the tropes and find the closest matches.
    """
    if df.empty or tfidf is None or not tropes_list:
        return pd.DataFrame()
        
    # Combine selected tropes into a single query string
    query_str = " ".join(tropes_list)
    
    # Transform query
    query_vec = tfidf.transform([query_str])
    
    # Transform dataset
    tfidf_matrix = tfidf.transform(df['combined_features'])
    
    # Compute similarity between query and all books
    sim_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    
    # Get top n indices
    top_indices = sim_scores.argsort()[-top_n:][::-1]
    
    # Return matched books, only if similarity is greater than 0
    valid_indices = [i for i in top_indices if sim_scores[i] > 0]
    
    return df.iloc[valid_indices]
