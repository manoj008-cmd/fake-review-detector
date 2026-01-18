def predict_reviews(model, df):
    features = df[['length', 'sentiment', 'exaggerated']]
    df['prediction'] = model.predict(features)
    df['confidence'] = model.predict_proba(features)[:, 1]  # probability it's fake
    flagged = df[df['confidence'] > 0.8]
    return flagged[['reviewText', 'confidence', 'prediction']]
