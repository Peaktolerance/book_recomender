import streamlit as st
import pandas as pd
from recommender import load_data, build_similarity_matrix, recommend_by_title, recommend_by_tropes
import re

# -------------
# PAGE CONFIG
# -------------
st.set_page_config(
    page_title="BookTok",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------
# CACHE DATA & ML MODEL
# -------------
@st.cache_data
def get_data():
    return load_data('books.csv')

@st.cache_resource
def get_similarity_matrix(df):
    return build_similarity_matrix(df)

# -------------
# HELPERS
# -------------
def render_book_card(col, row):
    """
    Renders a single book card inside a Streamlit column
    """
    with col:
        # Image Fallback Handling
        cover_img = row.get('coverImg', '')
        if pd.isna(cover_img) or str(cover_img).strip() == '':
            # Fallback placeholder image
            cover_img = "https://placehold.co/150x200/png?text=No+Cover"
            
        try:
            if str(cover_img).startswith('http'):
                st.image(str(cover_img), use_column_width=True)
            else:
                # Load local file as bytes
                import os
                
                # Base directory is the directory containing app.py
                base_dir = os.path.dirname(os.path.abspath(__file__))
                local_path = os.path.join(base_dir, str(cover_img))
                
                if os.path.exists(local_path):
                    with open(local_path, "rb") as f:
                        img_bytes = f.read()
                    st.image(img_bytes, use_column_width=True)
                else:
                    st.image("https://placehold.co/150x200/png?text=Image+Missing", use_column_width=True)
        except Exception:
            st.image("https://placehold.co/150x200/png?text=Image+Error", use_column_width=True)
        st.markdown(f"**{row['title']}**")
        st.markdown(f"*{row['author']}*")
        st.markdown(f"⭐ {row.get('rating', 'N/A')}")
        
def render_book_row(section_title, df_subset):
    """
    Renders a row of books (Netflix style)
    """
    st.subheader(section_title)
    
    if df_subset is None or df_subset.empty:
        st.write("No books found for this section.")
        return
        
    # We display up to 10 books per row. Creating 5 columns per row, max 2 rows.
    # To mimic horizontal scroll in Streamlit without custom CSS, we just display wrapping columns.
    
    num_books = len(df_subset)
    cols = st.columns(5)
    
    for i in range(num_books):
        col_idx = i % 5
        render_book_card(cols[col_idx], df_subset.iloc[i])
        
    st.markdown("---")


# -------------
# MAIN APP
# -------------
def main():
    # Header
    st.title("📚 BookTok")
    st.markdown("### Your personalized library.")
    st.markdown("---")
    
    # Load Data
    with st.spinner("Loading library..."):
        df = get_data()
        
    if df.empty:
        st.error("Failed to load dataset. Please ensure `books.csv` is present.")
        st.stop()
        
    # Build Similarity Matrix
    with st.spinner("Building recommendation engine..."):
        cosine_sim, tfidf = get_similarity_matrix(df)

    # Sidebar Search
    st.sidebar.title("Search & Filter")
    search_query = st.sidebar.text_input("🔍 Search by Title")
    author_query = st.sidebar.text_input("✍️ Search by Author")
    
    # Mood / Trope Selector
    all_genres = set()
    for genres in df['cleaned_genres'].dropna():
        # Extracted genres (simple split, assumes space-separated clean_genres)
        words = str(genres).split()
        all_genres.update(words)
        
    # Common genres/tropes for a quick list
    common_tropes = ['Fantasy', 'Romance', 'Mystery', 'Adventure', 'Dark', 'Magic', 'Thriller', 'Contemporary', 'Sci-Fi']
    available_tropes = sorted(list(all_genres.intersection(set(common_tropes)) | set(common_tropes)))
    
    selected_tropes = st.sidebar.multiselect("🎭 Explore by Mood / Tropes", available_tropes)

    # 1. SEARCH RESULTS
    if search_query or author_query:
        st.subheader("🔍 Search Results")
        filtered_df = df.copy()
        
        if search_query:
            filtered_df = filtered_df[filtered_df['title'].str.contains(search_query, case=False, na=False)]
        if author_query:
            filtered_df = filtered_df[filtered_df['author'].str.contains(author_query, case=False, na=False)]
            
        render_book_row("", filtered_df.head(10))
        
        # 2. RECOMMENDED BASED ON SEARCH
        if search_query and not filtered_df.empty:
            # We take the first match to recommend
            first_match_title = filtered_df.iloc[0]['title']
            st.markdown(f"**Because you searched for '{first_match_title}'...**")
            
            with st.spinner("Finding similar books..."):
                recs = recommend_by_title(first_match_title, df, cosine_sim, top_n=5)
                render_book_row("📖 Recommended For You", recs)
            
    # 3. MOOD / TROPE RECOMMENDATIONS
    elif selected_tropes:
        with st.spinner("Generating recommendations for your mood..."):
            recs = recommend_by_tropes(selected_tropes, df, tfidf, top_n=10)
            render_book_row(f"🎭 Top Picks for: {', '.join(selected_tropes)}", recs)
            
    # 4. DEFAULT SECTIONS (When no search or mood is selected)
    else:
        # Trending Now (Sorted by numRatings)
        trending_df = df.sort_values(by='numRatings', ascending=False, na_position='last').head(10)
        render_book_row("🔥 Trending Now", trending_df)
        
        # Top Rated Books (Sorted by rating)
        top_rated_df = df.sort_values(by='rating', ascending=False, na_position='last').head(10)
        render_book_row("⭐ Top Rated Books", top_rated_df)
        
        # Random Recommendations (Because you might like)
        # We can just pick a random highly rated book and recommend based on it
        if not top_rated_df.empty:
            # Pick the top book
            seed_title = top_rated_df.iloc[0]['title']
            recs = recommend_by_title(seed_title, df, cosine_sim, top_n=10)
            render_book_row(f"📖 Because you might like {seed_title}", recs)

if __name__ == "__main__":
    main()
