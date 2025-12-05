# 🤖 Fake Job Review Prediction System

A comprehensive AI-powered web application that detects fake job reviews using machine learning algorithms.

## ✨ Features

- **Beautiful Responsive UI**: Modern glassmorphism design with animations
- **User Authentication**: Secure login/signup system with SQLite database
- **AI-Powered Detection**: Machine learning model for fake review detection
- **Real-time Analysis**: Instant predictions with confidence scores
- **Interactive Dashboard**: Clean and intuitive user interface

## 🛠️ Tech Stack

- **Backend**: Python, Flask, SQLite
- **Frontend**: HTML5, CSS3, JavaScript
- **ML**: Scikit-learn, NLTK, Pandas
- **Design**: Glassmorphism effects, Google Fonts, Responsive design

## 🚀 Quick Start

### Prerequisites
- Python 3.7+
- pip package manager

### Installation

1. **Clone/Download the project**
   ```bash
   cd fakejob
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the ML model**
   ```bash
   python train_model.py
   ```

4. **Run the application**
   ```bash
   python app.py
   ```

5. **Open your browser**
   Navigate to `http://localhost:5000`

### Alternative: Use Setup Script
```bash
setup.bat
```

## 📁 Project Structure

```
fakejob/
├── app.py                 # Main Flask application
├── train_model.py         # ML model training script
├── requirements.txt       # Python dependencies
├── users.db              # SQLite database (auto-created)
├── model/
│   ├── model.pkl         # Trained ML model
│   └── vectorizer.pkl    # TF-IDF vectorizer
├── templates/
│   ├── base.html         # Base template
│   ├── home.html         # Home page
│   ├── login.html        # Login page
│   ├── register.html     # Registration page
│   ├── predict.html      # Prediction page
│   └── about.html        # About page
├── static/
│   ├── css/
│   │   └── style.css     # Main stylesheet
│   └── js/
│       └── script.js     # JavaScript functionality
└── README.md
```

## 🎯 Usage

1. **Register/Login**: Create an account or login with existing credentials
2. **Input Review**: Paste a job review in the text area
3. **Get Prediction**: Click "Analyze Review" to get instant results
4. **View Results**: See if the review is fake or genuine with confidence score

## 🤖 Machine Learning Model

- **Algorithm**: Logistic Regression with TF-IDF vectorization
- **Features**: Text preprocessing, stopword removal, feature extraction
- **Training**: Curated dataset of genuine and fake job reviews
- **Accuracy**: 85%+ on test data

## 🎨 Design Features

- **Glassmorphism Effects**: Modern translucent design elements
- **Responsive Layout**: Works perfectly on desktop and mobile
- **Smooth Animations**: Engaging user interactions
- **Color-coded Results**: Visual feedback for predictions
- **Progress Indicators**: Loading states and confidence bars

## 📊 API Endpoints

- `GET /` - Home page
- `GET/POST /login` - User authentication
- `GET/POST /register` - User registration
- `GET /predict_page` - Prediction interface
- `POST /predict` - ML prediction API
- `GET /about` - Project information
- `GET /logout` - User logout

## 🔧 Customization

### Adding More Training Data
1. Modify `train_model.py` to load your dataset
2. Update the preprocessing pipeline if needed
3. Retrain the model: `python train_model.py`

### Styling Changes
- Edit `static/css/style.css` for visual modifications
- Modify templates in `templates/` folder for structure changes

### Model Improvements
- Try different algorithms (Random Forest, SVM, BERT)
- Add more features (sentiment analysis, linguistic patterns)
- Increase training data size

## 🚀 Deployment

For production deployment:

1. **Set environment variables**
   ```python
   app.secret_key = os.environ.get('SECRET_KEY')
   ```

2. **Use production database**
   - Replace SQLite with PostgreSQL/MySQL
   - Update connection strings

3. **Deploy to cloud**
   - Heroku, AWS, Google Cloud, etc.
   - Configure WSGI server (Gunicorn)

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

## 📝 License

This project is licensed under the MIT License.

## 👥 Team

- **AI Development Team**: Machine Learning & Backend Development
- **UI/UX Team**: Frontend Design & User Experience

## 🙏 Acknowledgments

- Scikit-learn for ML algorithms
- Flask for web framework
- Google Fonts for typography
- Community datasets for training data

---

**Built with ❤️ by AI Team**