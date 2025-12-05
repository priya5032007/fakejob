@echo off
echo Installing dependencies...
pip install -r requirements.txt

echo Training ML model...
python train_model.py

echo Starting Flask application...
python app.py

pause