import pandas as pd
import numpy as np
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import os
from preprocessing import TextPreprocessor, preprocess_job_posting

# Load fake job postings dataset
def load_dataset():
    try:
        df = pd.read_csv('fake_job_postings.csv')
        # Combine text fields for analysis
        df['text'] = df['company_profile'] + ' ' + df['description'] + ' ' + df['benefits']
        df['label'] = df['fraudulent']
        return df[['text', 'label']].rename(columns={'text': 'review'})
    except:
        # Fallback to sample data if CSV not found
        return create_sample_data()

def create_sample_data():
    fake_reviews = [
        "Amazing company! Best job ever! 100% recommend! No downsides at all! Perfect workplace unlimited benefits zero stress!",
        "Perfect workplace unlimited benefits zero stress dream job incredible pay amazing colleagues outstanding culture!",
        "Dream job incredible pay amazing colleagues outstanding company culture perfect work life balance exceptional opportunity!",
        "Outstanding company culture perfect work life balance exceptional opportunity fantastic management team incredible benefits!",
        "Exceptional opportunity fantastic management team incredible benefits package amazing growth opportunities perfect job!"
    ]
    
    genuine_reviews = [
        "Good company overall, but management could improve communication. Work life balance varies by department.",
        "Decent workplace with some challenges in project management. Fair compensation though career advancement slow.",
        "Fair compensation, though work life balance varies by department. Solid company room for growth limited remote.",
        "Solid company with room for growth, but limited remote options. Reasonable benefits package career advancement slow.",
        "Reasonable benefits package, but career advancement is slow. Good team environment workload can be overwhelming."
    ]
    
    data = []
    for review in fake_reviews:
        data.append({'review': review, 'label': 1})
    for review in genuine_reviews:
        data.append({'review': review, 'label': 0})
    
    return pd.DataFrame(data)

def preprocess_text(text):
    return preprocess_job_posting(text)

def train_model():
    # Create directories
    os.makedirs('model', exist_ok=True)
    
    # Load CSV dataset
    df = load_dataset()
    print(f"Loaded {len(df)} samples from dataset")
    
    # Preprocess text
    df['processed_review'] = df['review'].apply(preprocess_text)
    
    # Split data
    X = df['processed_review']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Vectorize text with better parameters
    vectorizer = TfidfVectorizer(max_features=500, stop_words='english', ngram_range=(1,2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Train model
    model = LogisticRegression(random_state=42)
    model.fit(X_train_vec, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.2f}")
    
    # Save model and vectorizer
    with open('model/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('model/vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    
    print("Model and vectorizer saved successfully!")

if __name__ == "__main__":
    train_model()