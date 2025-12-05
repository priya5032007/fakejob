from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import sqlite3
import re
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  email TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL)''')
    conn.commit()
    conn.close()

def simple_fake_detector(text):
    fake_keywords = ['amazing', 'perfect', 'incredible', 'outstanding', 'fantastic', 'best ever', '100%', 'no downsides', 'unlimited', 'zero stress']
    genuine_keywords = ['good', 'decent', 'fair', 'reasonable', 'some challenges', 'could improve', 'but', 'however', 'limited', 'sometimes']
    
    text_lower = text.lower()
    fake_score = sum(1 for word in fake_keywords if word in text_lower)
    genuine_score = sum(1 for word in genuine_keywords if word in text_lower)
    
    if fake_score > genuine_score:
        return True, min(70 + fake_score * 5, 95)
    else:
        return False, min(60 + genuine_score * 5, 90)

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

@app.route('/predict', methods=['POST'])
def predict():
    if 'user_id' not in session:
        return jsonify({'error': 'Please login first'}), 401
    
    data = request.get_json()
    review_text = data.get('review', '')
    
    if not review_text:
        return jsonify({'error': 'Please enter a review'}), 400
    
    is_fake, confidence = simple_fake_detector(review_text)
    
    result = {
        'prediction': 'Fake Review' if is_fake else 'Genuine Review',
        'confidence': confidence,
        'is_fake': is_fake
    }
    
    return jsonify(result)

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