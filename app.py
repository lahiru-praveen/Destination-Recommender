import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from surprise import SVD, Dataset, Reader

# --- Page Config ---
st.set_page_config(page_title="Destination Recommender", page_icon="✈️", layout="wide")

# Custom CSS for a cleaner look
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stDataFrame { border: 1px solid #e6e9ef; border-radius: 10px; }
    </style>
    """, unsafe_allow_html=True)

st.title("✈️ Travel Recommender")
st.caption("Praveen W.A.L. | 215567U")


# --- 1. Load Data (Cached) ---
@st.cache_data
def load_data():
    destinations = pd.read_csv('data/Expanded_Destinations.csv')
    history = pd.read_csv('data/Final_Updated_Expanded_UserHistory.csv')

    ratings_df = history[['UserID', 'DestinationID', 'ExperienceRating']].copy()
    ratings_df.columns = ['UserID', 'DestinationID', 'Rating']
    ratings_df = ratings_df.groupby(['UserID', 'DestinationID'])['Rating'].mean().reset_index()

    def create_soup(row):
        return f"{row['Name']} is a {row['Type']} destination in {row['State']}. Best: {row['BestTimeToVisit']}."

    destinations['Content_Description'] = destinations.apply(create_soup, axis=1)
    return destinations, ratings_df


# --- 2. Load Models (Cached) ---
@st.cache_resource
def load_ai_model(descriptions):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(descriptions)
    return model, embeddings


@st.cache_resource
def train_svd_model(ratings):
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings[['UserID', 'DestinationID', 'Rating']], reader)
    trainset = data.build_full_trainset()
    svd = SVD(n_factors=50, n_epochs=20, random_state=42)
    svd.fit(trainset)
    return svd


with st.spinner("Initializing AI Engines..."):
    destinations, ratings_df = load_data()
    sbert_model, destination_embeddings = load_ai_model(destinations['Content_Description'].tolist())
    svd_model = train_svd_model(ratings_df)


# --- 3. Recommendation Logic ---
def get_hybrid_recommendations(user_id, alpha=0.5, top_n=5):
    all_dest_ids = destinations['DestinationID'].unique()
    visited_ids = ratings_df[ratings_df['UserID'] == user_id]['DestinationID'].tolist()

    user_history = ratings_df[ratings_df['UserID'] == user_id]
    liked_places = user_history[user_history['Rating'] >= 3]

    user_profile_vector = None
    if not liked_places.empty:
        # Find the row indices for the destinations the user actually liked
        liked_indices = destinations[destinations['DestinationID'].isin(liked_places['DestinationID'])].index
        if len(liked_indices) > 0:
            user_profile_vector = np.mean(destination_embeddings[liked_indices], axis=0).reshape(1, -1)

    candidates = []
    for dest_id in all_dest_ids:
        if dest_id in visited_ids: continue

        cf_raw = svd_model.predict(user_id, dest_id).est
        content_raw = 0

        if user_profile_vector is not None:
            # Safer lookup: find row index where DestinationID matches
            match = destinations[destinations['DestinationID'] == dest_id].index
            if not match.empty:
                dest_idx = match[0]
                dest_vector = destination_embeddings[dest_idx].reshape(1, -1)
                content_raw = cosine_similarity(user_profile_vector, dest_vector)[0][0]

        row = destinations[destinations['DestinationID'] == dest_id].iloc[0]
        candidates.append({
            'Name': row['Name'], 'Type': row['Type'], 'State': row['State'],
            'CF_Raw': cf_raw, 'Content_Raw': content_raw
        })

    df = pd.DataFrame(candidates)
    if df.empty: return df

    # Normalization
    for col in ['CF_Raw', 'Content_Raw']:
        if df[col].max() != df[col].min():
            df[col + '_Norm'] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())
        else:
            df[col + '_Norm'] = 0.5

    df['Score'] = (alpha * df['CF_Raw_Norm']) + ((1 - alpha) * df['Content_Raw_Norm'])
    df = df.sort_values(by='Score', ascending=False).drop_duplicates(subset=['Name'])

    return df[['Name', 'Type', 'State', 'Score']].head(top_n)


# --- 4. Streamlit UI Layout ---
st.sidebar.header("Navigation")
mode = st.sidebar.radio("Select Mode:", ["👤 Existing User", "✨ New User"])

if mode == "👤 Existing User":
    st.header("Hybrid Engine (SVD + AI)")

    col1, col2 = st.columns([1, 1.5])
    with col1:
        selected_user = st.number_input("Enter User ID:", 1, 999, 1)
        alpha_val = st.slider("Alpha (Collaborative vs Content)", 0.0, 1.0, 0.5)

        if st.button("Generate Picks", type="primary"):
            recs = get_hybrid_recommendations(selected_user, alpha=alpha_val)
            st.write("### Recommended for You")
            st.dataframe(recs, use_container_width=True, hide_index=True)

    with col2:
        st.write(f"### User {selected_user}'s History")
        history_ids = ratings_df[(ratings_df['UserID'] == selected_user) & (ratings_df['Rating'] >= 3)]['DestinationID']
        history_df = destinations[destinations['DestinationID'].isin(history_ids)]
        if not history_df.empty:
            st.dataframe(history_df[['Name', 'Type', 'State']], use_container_width=True, hide_index=True)
        else:
            st.info("No ratings history found for this user.")

else:
    st.header("Cold Start (AI Semantic Search)")
    pref_input = st.text_input("What are you looking for?", "Historical temples in cold states")

    if st.button("Search Destinations", type="primary"):
        # Your existing cold start logic works perfectly here
        from sklearn.metrics.pairwise import cosine_similarity

        # Fancy semantic search for Cold Start
        query_vec = sbert_model.encode([pref_input])
        sims = cosine_similarity(query_vec, destination_embeddings)[0]
        destinations['Search_Score'] = sims

        results = destinations.sort_values(by='Search_Score', ascending=False).drop_duplicates(subset=['Name'])
        st.dataframe(results[['Name', 'Type', 'State', 'BestTimeToVisit']].head(5), hide_index=True,
                     use_container_width=True)