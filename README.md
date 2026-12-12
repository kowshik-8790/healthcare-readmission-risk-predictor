# Hospital Readmission Risk Predictor

End-to-end **Machine Learning & Full-Stack Analytics Web Application** that predicts 30-day hospital readmission risk for discharged patients using clinical, demographic, and utilization features, backed by a Flask REST API, SQLite persistence, and an interactive web dashboard.

## Tech Stack
- **Machine Learning & Data Science:** Python, Pandas, NumPy, Scikit-Learn
- **Backend & Database:** Flask, SQLite, RESTful APIs
- **Frontend:** HTML5, CSS3, JavaScript
- **Tools & Testing:** Git, GitHub, VS Code, Postman, `unittest`

## Project Structure
```
healthcare-readmission-risk-predictor/
├── app.py                     # Flask application & REST API endpoints
├── models/                    # Serialized ML pipeline & evaluation metrics
├── postman/                   # Postman API collection for endpoint testing
├── src/
│   └── train_model.py         # Data preprocessing, feature engineering & model training
├── static/
│   ├── app.js                 # Frontend form submission & history rendering
│   └── style.css              # Responsive dashboard styling
├── templates/
│   └── index.html             # Interactive risk prediction UI
├── tests/
│   └── test_app.py            # Model & API integration tests
└── requirements.txt
```

## API Endpoints
- `GET /api/health` — Service and model readiness check
- `POST /api/predict` — Predict 30-day readmission probability & risk tier (`Low`, `Moderate`, `High`)
- `GET /api/predictions` — Retrieve recent SQLite-logged patient assessments

## How to Run
```bash
pip install -r requirements.txt
python src/train_model.py
python app.py
# Run tests:
python -m unittest discover -s tests -v
```
