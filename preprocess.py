import pandas as pd
from textblob import TextBlob

def load_data(filepath):
    df = pd.read_csv(filepath)
    df = df[['Text', 'Score']]  # Columns in the Fine Food dataset
    df = df.dropna()

    # Simulate fake reviews: mark 5-star and 1-star as potentially fake
    df['label'] = df['Score'].apply(lambda x: 1 if x == 5 or x == 1 else 0)
    df.rename(columns={'Text': 'reviewText'}, inplace=True)
    return df

def extract_features(df):
    df['length'] = df['reviewText'].apply(len)
    df['sentiment'] = df['reviewText'].apply(lambda x: TextBlob(x).sentiment.polarity)
    df['exaggerated'] = df['reviewText'].str.contains(
        r'best|worst|amazing|terrible|awesome', case=False, na=False).astype(int)
    return df
