# PlaceAI — Enterprise Student Placement Predictor

An enterprise-grade ML platform that predicts student placement probability using **13 trained models**, SHAP explainability, MongoDB Atlas persistence, JWT auth, and a real-time analytics dashboard.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Browser (SPA)                        │
│   Predict │ History │ Analytics │ About                      │
│   Chart.js │ jsPDF │ Session UUID │ Toast Notifications      │
└────────────────────────┬────────────────────────────────────┘
                         │ HTTP / REST
┌────────────────────────▼────────────────────────────────────┐
│              Flask 3.0 (Blueprint API)                       │
│  /api/v1/predict   /api/v1/analytics   /api/v1/auth         │
│  Flask-Limiter (100/min) │ Flask-CORS │ Pydantic v2          │
└───────────┬──────────────────────────────────┬──────────────┘
            │                                  │
┌───────────▼──────────┐         ┌─────────────▼──────────────┐
│  ML Pipeline (ml/)   │         │   MongoDB Atlas             │
│  13 Models + SMOTE   │         │   predictions │ users       │
│  Optuna │ SHAP       │         │   resumes │ feedback        │
│  Best_Model.joblib   │         │   model_logs               │
└──────────────────────┘         └────────────────────────────┘
```

---

## Prerequisites

- Python 3.10+
- [MongoDB Atlas](https://www.mongodb.com/atlas) account (free tier works)
- `pip` and `venv`
- (Optional) Docker + Docker Compose

---

## Quick Start

### 1. Clone & Virtual Environment
```bash
git clone <your-repo-url>
cd "Machine Learning"
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Windows note:** If CatBoost or LightGBM fail to install, they will be gracefully skipped during training. The remaining 11 models will still run.

### 3. Configure Environment
```bash
cp .env.example .env
```
Edit `.env` with your values:
```env
MONGO_URI=mongodb+srv://<user>:<pass>@cluster.mongodb.net/placement_db
JWT_SECRET=<generate with: python -c "import secrets; print(secrets.token_hex(32))">
FLASK_SECRET_KEY=<another random key>
```

### 4. Train All Models
```bash
# Full run with Optuna tuning (~15–30 min)
python ml/train.py

# Fast run for testing (~2 min, no Optuna)
python ml/train.py --fast
```
This generates `models/Best_Model.joblib`, `models/scaler.joblib`, and `models/model_comparison.json`.

### 5. (Optional) Generate Evaluation Plots
```bash
python ml/evaluate.py
```
Saves confusion matrices and ROC curves to `models/plots/`.

### 6. Run the Server
```bash
python run.py
```
Visit: **http://127.0.0.1:5000**

---

## Docker (Local Dev)

```bash
docker-compose up --build
```
This spins up the Flask app + a local MongoDB instance. The app auto-trains models on first start.

---

## API Endpoints

| Method | Endpoint | Description | Auth |
|--------|----------|-------------|------|
| POST | `/api/v1/predict` | ML placement prediction | Public |
| POST | `/api/v1/parse_resume` | Parse PDF resume | Public |
| GET | `/api/v1/history/<session_id>` | Fetch session predictions | Public |
| GET | `/api/v1/analytics/summary` | Aggregate placement stats | Public |
| GET | `/api/v1/analytics/model` | Model comparison table | Public |
| GET | `/api/v1/health` | DB + model health check | Public |
| POST | `/api/v1/feedback` | Submit prediction feedback | Public |
| GET | `/api/v1/leaderboard` | Top 10 profiles (anonymized) | Public |
| POST | `/api/v1/auth/register` | Register user account | Public |
| POST | `/api/v1/auth/login` | Login → JWT token | Public |

### Example: POST /api/v1/predict
```json
// Request
{
  "cgpa": 8.5,
  "iq": 115,
  "internships": 2,
  "communication_skill": 7,
  "dsa_score": 75,
  "core_cs_score": 80,
  "projects_completed": 3,
  "hackathons_won": 1,
  "aptitude_score": 78,
  "session_id": "uuid-here"
}

// Response 200
{
  "status": "success",
  "data": {
    "placed": true,
    "probability": 87.4,
    "prediction_text": "Likely to be Placed",
    "actionable_feedback": ["..."],
    "recommended_roles": [{"role": "Backend / SDE", "match_score": 92}],
    "company_tiers": [{"tier": "Tier 1 (FAANG)", "chance": 52}],
    "model_used": "LightGBM"
  }
}
```

---

## ML Models Trained

| Model | CV ROC-AUC | CV F1 |
|-------|-----------|-------|
| LightGBM | ~0.96+ | ~0.94+ |
| XGBoost | ~0.95+ | ~0.93+ |
| Random Forest | ~0.95 | ~0.93 |
| Gradient Boosting | ~0.94 | ~0.92 |
| CatBoost | ~0.95 | ~0.93 |
| Stacking Ensemble | ~0.96 | ~0.94 |
| Voting Ensemble | ~0.95 | ~0.93 |
| MLP Neural Network | ~0.93 | ~0.91 |
| SVM (RBF) | ~0.92 | ~0.90 |
| AdaBoost | ~0.92 | ~0.90 |
| Logistic Regression L2 | ~0.91 | ~0.88 |
| Logistic Regression L1 | ~0.90 | ~0.87 |
| Decision Tree | ~0.88 | ~0.85 |
| KNN (k=5/7/11) | ~0.89 | ~0.87 |

*Exact metrics vary per training run. See `models/model_comparison.json` for current values.*

---

## Running Tests
```bash
pytest tests/ -v
```

---

## Deployment

### Render
1. Connect your GitHub repo to [render.com](https://render.com)
2. Create a **Web Service** → Runtime: Python 3.11
3. Build command: `pip install -r requirements.txt && python ml/train.py --fast`
4. Start command: `gunicorn run:app --workers=4 --bind=0.0.0.0:$PORT`
5. Add all `.env` variables in the Render dashboard

### Railway
1. `railway login && railway init`
2. `railway up`
3. Set env variables via `railway variables set KEY=VALUE`

### Docker (Production)
```bash
docker build -t placeai:latest .
docker run -p 5000:5000 --env-file .env placeai:latest
```

---

## Project Structure

```
Machine Learning/
├── .env.example              # Environment template
├── config.py                 # Dev / Prod / Test configs
├── requirements.txt          # Pinned dependencies
├── run.py                    # Entry point
├── Dockerfile                # Production container
├── docker-compose.yml        # App + MongoDB local stack
│
├── ml/
│   ├── data_generator.py     # 10k synthetic samples
│   ├── feature_engineering.py
│   ├── train.py              # Full 13-model pipeline
│   └── evaluate.py           # Plots + comparison table
│
├── app/
│   ├── __init__.py           # create_app() factory
│   ├── extensions.py         # DB / Limiter / CORS
│   ├── api/v1/               # Blueprints
│   ├── models/               # Pydantic schemas + DB docs
│   ├── services/             # Business logic
│   └── utils/                # Logger / Response / Validators
│
├── models/                   # Saved .joblib + JSON files
├── static/css/ + js/         # Frontend assets
├── templates/index.html      # SPA frontend
└── tests/                    # pytest suite
```
