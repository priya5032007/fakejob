import re
import string
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import LabelEncoder

class TextPreprocessor:
    def __init__(self):
        self.vectorizer = None
        self.label_encoder = None
    
    def clean_text(self, text):
        """Clean and normalize text data"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove phone numbers
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def remove_stopwords(self, text):
        """Remove common stopwords"""
        stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should'
        }
        
        words = text.split()
        filtered_words = [word for word in words if word not in stopwords and len(word) > 2]
        return ' '.join(filtered_words)
    
    def extract_features(self, texts, method='tfidf', max_features=1000):
        """Extract features from text using TF-IDF or Count Vectorizer"""
        if method == 'tfidf':
            self.vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=(1, 2),
                stop_words='english'
            )
        else:
            self.vectorizer = CountVectorizer(
                max_features=max_features,
                ngram_range=(1, 2),
                stop_words='english'
            )
        
        return self.vectorizer.fit_transform(texts)
    
    def transform_text(self, texts):
        """Transform new texts using fitted vectorizer"""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call extract_features first.")
        return self.vectorizer.transform(texts)
    
    def preprocess_dataset(self, df, text_columns, label_column=None):
        """Preprocess entire dataset"""
        processed_df = df.copy()
        
        # Combine text columns if multiple
        if isinstance(text_columns, list):
            processed_df['combined_text'] = processed_df[text_columns].fillna('').agg(' '.join, axis=1)
            text_col = 'combined_text'
        else:
            text_col = text_columns
        
        # Clean text
        processed_df['cleaned_text'] = processed_df[text_col].apply(self.clean_text)
        
        # Remove stopwords
        processed_df['processed_text'] = processed_df['cleaned_text'].apply(self.remove_stopwords)
        
        # Encode labels if provided
        if label_column:
            self.label_encoder = LabelEncoder()
            processed_df['encoded_label'] = self.label_encoder.fit_transform(processed_df[label_column])
        
        return processed_df
    
    def get_feature_names(self):
        """Get feature names from vectorizer"""
        if self.vectorizer is None:
            return []
        return self.vectorizer.get_feature_names_out()
    
    def save_vectorizer(self, filepath):
        """Save fitted vectorizer"""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(self.vectorizer, f)
    
    def load_vectorizer(self, filepath):
        """Load fitted vectorizer"""
        import pickle
        with open(filepath, 'rb') as f:
            self.vectorizer = pickle.load(f)

def preprocess_job_posting(text):
    """Quick preprocessing for single job posting"""
    preprocessor = TextPreprocessor()
    cleaned = preprocessor.clean_text(text)
    processed = preprocessor.remove_stopwords(cleaned)
    return processed

def detect_fake_patterns(text):
    """Detect common fake job posting patterns"""
    text_lower = text.lower()
    
    fake_indicators = {
        'excessive_superlatives': ['amazing', 'incredible', 'outstanding', 'perfect', 'fantastic'],
        'unrealistic_promises': ['unlimited', 'guaranteed', 'no experience needed', 'easy money'],
        'vague_descriptions': ['great opportunity', 'exciting role', 'dynamic environment'],
        'urgency_words': ['urgent', 'immediate', 'asap', 'quick start']
    }
    
    scores = {}
    for category, words in fake_indicators.items():
        score = sum(1 for word in words if word in text_lower)
        scores[category] = score
    
    total_score = sum(scores.values())
    return scores, total_score

if __name__ == "__main__":
    # Example usage
    sample_texts = [
        "Amazing company with incredible opportunities! Perfect job with unlimited benefits!",
        "Software development position requiring 3+ years Python experience. Competitive salary and standard benefits."
    ]
    
    preprocessor = TextPreprocessor()
    
    # Clean texts
    cleaned_texts = [preprocessor.clean_text(text) for text in sample_texts]
    print("Cleaned texts:", cleaned_texts)
    
    # Extract features
    features = preprocessor.extract_features(cleaned_texts)
    print("Feature matrix shape:", features.shape)
    
    # Detect fake patterns
    for text in sample_texts:
        patterns, score = detect_fake_patterns(text)
        print(f"Text: {text[:50]}...")
        print(f"Fake score: {score}, Patterns: {patterns}")
        print()