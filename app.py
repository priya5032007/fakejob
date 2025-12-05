from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import sqlite3
import pickle
import pandas as pd
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from werkzeug.security import generate_password_hash, check_password_hash
import os
from preprocessing import preprocess_job_posting, detect_fake_patterns

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

# Initialize database
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  email TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL)''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS predictions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  user_id INTEGER,
                  review_text TEXT,
                  prediction TEXT,
                  confidence REAL,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                  FOREIGN KEY (user_id) REFERENCES users (id))''')
    conn.commit()
    conn.close()

# Load ML model and vectorizer
def load_model():
    try:
        with open('model/model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('model/vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except:
        return None, None

# Text preprocessing using preprocessing module
def preprocess_text(text):
    return preprocess_job_posting(text)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute('SELECT * FROM users WHERE username = ?', (username,))
        user = c.fetchone()
        conn.close()
        
        if user and check_password_hash(user[3], password):
            session['user_id'] = user[0]
            session['username'] = user[1]
            flash('Login successful!', 'success')
            return redirect(url_for('predict_page'))
        else:
            flash('Invalid credentials!', 'error')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        try:
            c.execute('INSERT INTO users (username, email, password) VALUES (?, ?, ?)',
                     (username, email, generate_password_hash(password)))
            conn.commit()
            flash('Registration successful!', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists!', 'error')
        finally:
            conn.close()
    
    return render_template('register.html')

@app.route('/predict_page')
def predict_page():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('predict.html')

# Rule-based detector as backup
def rule_based_detector(text):
    text_lower = text.lower()
    
    # Strong fake indicators
    fake_patterns = [
        'perfect', 'amazing', 'incredible', 'outstanding', 'fantastic', 'exceptional',
        'best ever', '100%', 'no downsides', 'unlimited', 'zero stress', 'flawless',
        'absolutely perfect', 'no complaints', 'highly recommend', 'best decision',
        'no negatives', 'zero issues', 'no problems'
    ]
    
    # Genuine review indicators
    genuine_patterns = [
        'but', 'however', 'though', 'could improve', 'some challenges', 'limited',
        'decent', 'fair', 'reasonable', 'good overall', 'room for improvement',
        'varies by', 'can be', 'sometimes', 'issues with', 'needs better'
    ]
    
    fake_score = sum(2 if pattern in text_lower else 0 for pattern in fake_patterns)
    genuine_score = sum(1 if pattern in text_lower else 0 for pattern in genuine_patterns)
    
    # Check for excessive superlatives
    superlatives = ['best', 'perfect', 'amazing', 'incredible', 'outstanding', 'fantastic']
    superlative_count = sum(1 for word in superlatives if text_lower.count(word) > 0)
    
    if superlative_count >= 3:
        fake_score += 5
    
    # Determine prediction
    if fake_score > genuine_score + 2:
        return True, min(75 + fake_score * 3, 95)
    else:
        return False, min(65 + genuine_score * 4, 90)

@app.route('/predict', methods=['POST'])
def predict():
    if 'user_id' not in session:
        return jsonify({'error': 'Please login first'}), 401
    
    data = request.get_json()
    review_text = data.get('review', '')
    
    if not review_text:
        return jsonify({'error': 'Please enter a review'}), 400
    
    model, vectorizer = load_model()
    
    if model is not None:
        try:
            # Use ML model
            processed_text = preprocess_text(review_text)
            text_vector = vectorizer.transform([processed_text])
            prediction = model.predict(text_vector)[0]
            confidence = max(model.predict_proba(text_vector)[0]) * 100
            is_fake = bool(prediction)
        except:
            # Fallback to rule-based
            is_fake, confidence = rule_based_detector(review_text)
    else:
        # Use rule-based detector
        is_fake, confidence = rule_based_detector(review_text)
    
    result = {
        'prediction': 'Fake Review' if is_fake else 'Genuine Review',
        'confidence': round(confidence, 2),
        'is_fake': is_fake
    }
    
    # Store prediction in database
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('INSERT INTO predictions (user_id, review_text, prediction, confidence) VALUES (?, ?, ?, ?)',
             (session['user_id'], review_text[:500], result['prediction'], result['confidence']))
    conn.commit()
    conn.close()
    
    return jsonify(result)

@app.route('/result')
def result():
    return render_template('result.html')

@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('SELECT review_text, prediction, confidence, timestamp FROM predictions WHERE user_id = ? ORDER BY timestamp DESC LIMIT 20',
             (session['user_id'],))
    predictions = c.fetchall()
    conn.close()
    
    return render_template('history.html', predictions=predictions)

@app.route('/analytics')
def analytics():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    
    # Get user stats
    c.execute('SELECT COUNT(*) FROM predictions WHERE user_id = ?', (session['user_id'],))
    total_predictions = c.fetchone()[0]
    
    c.execute('SELECT COUNT(*) FROM predictions WHERE user_id = ? AND prediction = "Fake Review"', (session['user_id'],))
    fake_count = c.fetchone()[0]
    
    c.execute('SELECT AVG(confidence) FROM predictions WHERE user_id = ?', (session['user_id'],))
    avg_confidence = c.fetchone()[0] or 0
    
    conn.close()
    
    stats = {
        'total': total_predictions,
        'fake': fake_count,
        'genuine': total_predictions - fake_count,
        'avg_confidence': round(avg_confidence, 2)
    }
    
    return render_template('analytics.html', stats=stats)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully!', 'success')
    return redirect(url_for('home'))

if __name__ == '__main__':
    init_db()
    app.run(debug=True)