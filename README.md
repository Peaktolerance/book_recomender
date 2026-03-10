# BookTok Recommendation Engine

A Netflix-style book recommendation engine built with Python, Streamlit, and scikit-learn. The application recommends books based on user mood, tropes, and search queries using a content-based machine learning model.

## Features

- **Netflix-Style UI**: Horizontal scrollable rows of book cards.
- **Content-Based Recommendations**: Uses TF-IDF vectorization and cosine similarity on book descriptions and genres to find similar books.
- **Search & Filter**: Search by title or author, or explore by mood and tropes.
- **Dynamic Sections**:
  - 🔥 Trending Now (Top books by number of ratings)
  - ⭐ Top Rated Books (Top books by average rating)
  - 🎭 Explore by Mood / Tropes
  - 📖 Recommended For You
- **Robust Image Handling**: Fallback placeholder for missing or invalid cover images.

## Project Structure

```
booktok-recommender/
│
├── app.py                # Streamlit UI
├── recommender.py        # ML model and recommendation logic
├── books.csv             # Dataset (You need to supply the full dataset here)
├── requirements.txt      # Project dependencies
└── README.md             # This file
```

## Installation

1. Clone or download this repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Ensure your `books.csv` dataset is present in the `booktok-recommender` directory. *A mock dataset is provided by default for testing.*

## Usage

Run the Streamlit app locally:
```bash
streamlit run app.py
```

## Deployment

This app is ready to be deployed on **Streamlit Community Cloud**.
1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and deploy the app by linking your repository and pointing the main file path to `app.py`.

## Technologies Used
- Streamlit
- Pandas
- Scikit-learn
- NumPy
