import pandas as pd
import numpy as np
import os
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

def generate_synthetic_data(num_samples=2500):
    np.random.seed(42)
    
    cgpa = np.random.normal(7.2, 1.2, num_samples).clip(4.0, 10.0)
    iq = np.random.normal(105, 15, num_samples).clip(70, 160)
    internships = np.random.randint(0, 5, num_samples)
    communication_skill = np.random.randint(3, 11, num_samples)
    
    # New specific metrics
    dsa_score = np.random.normal(65, 20, num_samples).clip(0, 100)
    core_cs_score = np.random.normal(70, 18, num_samples).clip(0, 100)
    projects_completed = np.random.randint(0, 8, num_samples)
    hackathons_won = np.random.randint(0, 4, num_samples)
    aptitude_score = np.random.normal(70, 15, num_samples).clip(0, 100)
    
    data = pd.DataFrame({
        'cgpa': cgpa,
        'iq': iq,
        'internships': internships,
        'communication_skill': communication_skill,
        'dsa_score': dsa_score,
        'core_cs_score': core_cs_score,
        'projects_completed': projects_completed,
        'hackathons_won': hackathons_won,
        'aptitude_score': aptitude_score,
    })
    
    # Calculate more complex base probability with new metrics
    prob = (
        (cgpa - 4) / 6 * 0.20 + 
        (dsa_score / 100) * 0.25 + 
        (core_cs_score / 100) * 0.15 + 
        (projects_completed / 7) * 0.15 + 
        (internships / 4) * 0.10 + 
        (hackathons_won / 3) * 0.05 +
        (communication_skill - 3) / 7 * 0.05 +
        (aptitude_score / 100) * 0.05
    )
    
    noise = np.random.normal(0, 0.08, num_samples)
    prob_with_noise = prob + noise
    
    # Threshold for placement
    data['placed'] = (prob_with_noise > 0.60).astype(int)
    
    return data

def train_and_evaluate_models(data):
    X = data.drop(columns=['placed'])
    y = data['placed']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'Logistic_Regression': LogisticRegression(max_iter=1000),
        'Random_Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, use_label_encoder=False, eval_metric='logloss')
    }
    
    trained_models = {}
    best_model_name = None
    best_auc = 0
    
    print("--- Model Evaluation ---")
    for name, model in models.items():
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        acc = accuracy_score(y_test, y_pred)
        print(f"\n{name} Accuracy: {acc:.4f}")
        
        if y_prob is not None:
            auc = roc_auc_score(y_test, y_prob)
            print(f"{name} ROC-AUC: {auc:.4f}")
            if auc > best_auc:
                best_auc = auc
                best_model_name = name
            
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        
        trained_models[name] = model
        
    print(f"\nBest Model by AUC: {best_model_name} ({best_auc:.4f})")
    # Save a symlink or a generic name for the best model to easily load it in app.py
    joblib.dump(trained_models[best_model_name], os.path.join('models', 'Best_Model.joblib'))
    print(f"Saved {best_model_name} as 'Best_Model.joblib'")
        
    return trained_models

def calculate_baseline_metrics(data):
    """Calculates the average feature values for students who were placed."""
    placed_students = data[data['placed'] == 1]
    
    baseline = {
        'cgpa': float(placed_students['cgpa'].mean()),
        'iq': float(placed_students['iq'].mean()),
        'internships': float(placed_students['internships'].mean()),
        'communication_skill': float(placed_students['communication_skill'].mean()),
        'dsa_score': float(placed_students['dsa_score'].mean()),
        'core_cs_score': float(placed_students['core_cs_score'].mean()),
        'projects_completed': float(placed_students['projects_completed'].mean()),
        'hackathons_won': float(placed_students['hackathons_won'].mean()),
        'aptitude_score': float(placed_students['aptitude_score'].mean())
    }
    
    with open(os.path.join('models', 'baseline_metrics.json'), 'w') as f:
        json.dump(baseline, f, indent=4)
        
    print("Exported baseline metrics for Placed students.")

def main():
    print("Generating Synthetic Student Data with Advanced Features...")
    data = generate_synthetic_data(2500)
    print(f"Data shape: {data.shape}")
    print(f"Class distribution:\n{data['placed'].value_counts(normalize=True)}")
    
    os.makedirs('models', exist_ok=True)
    
    calculate_baseline_metrics(data)
    
    print("\nTraining and Evaluating Models...")
    trained_models = train_and_evaluate_models(data)
    
    print("\nExporting All Models to `models/` directory...")
    
    for name, model in trained_models.items():
        filepath = os.path.join('models', f'{name}.joblib')
        joblib.dump(model, filepath)
        print(f"Saved {name} at '{filepath}'")

if __name__ == "__main__":
    main()

