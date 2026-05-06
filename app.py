from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import json
import os
import pandas as pd
import pdfplumber
import re

app = Flask(__name__)
CORS(app)

# Load Models
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
best_model = None
baseline_metrics = None

try:
    best_model = joblib.load(os.path.join(MODEL_DIR, 'Best_Model.joblib'))
    with open(os.path.join(MODEL_DIR, 'baseline_metrics.json'), 'r') as f:
        baseline_metrics = json.load(f)
    print("Models and baselines loaded successfully.")
except Exception as e:
    print(f"Error loading models/baselines: {e}. Models might not be trained yet.")

@app.route('/')
def home():
    return render_template('index.html')

def generate_actionable_feedback(user_data, baseline_data):
    feedback = []
    
    # DSA Score
    if user_data['dsa_score'] < baseline_data['dsa_score'] - 5:
        diff = int(baseline_data['dsa_score'] - user_data['dsa_score'])
        feedback.append(f"Improve your Data Structures & Algorithms score by about {diff} points. Focus on LeetCode/CodeChef.")
        
    # Core CS Score
    if user_data['core_cs_score'] < baseline_data['core_cs_score'] - 5:
        diff = int(baseline_data['core_cs_score'] - user_data['core_cs_score'])
        feedback.append(f"Brush up on OS, DBMS, and Networks to increase your Core CS score by {diff} points.")
        
    # Projects
    if user_data['projects_completed'] < baseline_data['projects_completed']:
        diff = int(baseline_data['projects_completed'] - user_data['projects_completed'])
        if diff == 0: diff = 1
        feedback.append(f"Complete {diff} more technical project(s) to strengthen your portfolio.")
        
    # Hackathons
    if user_data['hackathons_won'] < baseline_data['hackathons_won']:
        feedback.append("Participate in and try to win more hackathons to demonstrate hands-on coding ability.")

    # Internships
    if user_data['internships'] < baseline_data['internships'] and user_data['internships'] < 2:
        feedback.append("Consider applying for at least one more internship to gain practical experience.")
        
    # Aptitude
    if user_data['aptitude_score'] < baseline_data['aptitude_score'] - 10:
        feedback.append("Practice quantitative and logical reasoning to improve your general aptitude score.")
        
    # Communication
    if user_data['communication_skill'] < baseline_data['communication_skill'] - 1:
        feedback.append("Work on your soft skills and communication by participating in mock interviews.")

    if not feedback:
        feedback.append("Your profile looks strong across all major technical and academic metrics!")
        
    return feedback

def recommend_roles(user_data):
    """Recommends roles based on score distribution."""
    roles = []
    
    # Backend Developer mapping
    backend_score = (user_data['dsa_score'] * 0.4) + (user_data['core_cs_score'] * 0.4) + (user_data['projects_completed'] * 5)
    
    # Data Scientist / ML Engineer mapping
    ds_score = (user_data['aptitude_score'] * 0.3) + (user_data['dsa_score'] * 0.3) + (user_data['iq'] * 0.4)
    
    # Cloud/DevOps Engineer mapping
    cloud_score = (user_data['core_cs_score'] * 0.5) + (user_data['projects_completed'] * 10) + (user_data['dsa_score'] * 0.1)
    
    # Product Manager mapping
    pm_score = (user_data['communication_skill'] * 10) + (user_data['aptitude_score'] * 0.2) + (user_data['projects_completed'] * 5)
    
    scores = {
        "Backend / SDE": backend_score,
        "Data Scientist": ds_score,
        "Cloud / DevOps": cloud_score,
        "Product Manager": pm_score
    }
    
    # Sort and return top 3
    sorted_roles = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [{"role": role, "match_score": min(100, int((score / 150) * 100))} for role, score in sorted_roles[:3]]

def estimate_company_tier_fit(probability):
    """Estimates the chance of getting into different tiers based on overall probability."""
    # Scale probability conceptually
    tier1_prob = max(0, min(100, (probability - 70) * 3)) # Needs at least 70% overall to have a chance
    tier2_prob = max(0, min(100, (probability - 40) * 2)) # Needs at least 40% overall 
    tier3_prob = max(0, min(100, probability * 1.2))      # Base
    
    return [
        {"tier": "Tier 1 (FAANG/MAMAA)", "chance": int(tier1_prob)},
        {"tier": "Tier 2 (Unicorns/Startups)", "chance": int(tier2_prob)},
        {"tier": "Tier 3 (Service/IT)", "chance": int(tier3_prob)}
    ]

@app.route('/parse_resume', methods=['POST'])
def parse_resume():
    if 'resume' not in request.files:
        return jsonify({'error': 'No resume file provided'}), 400
        
    file = request.files['resume']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if not file.filename.lower().endswith('.pdf'):
        return jsonify({'error': 'Only PDF files are supported'}), 400
        
    try:
        text = ""
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        
        text_lower = text.lower()
        
        # --- Heuristics to extract data ---
        
        # 1. CGPA
        cgpa_match = re.search(r'cgpa[\s:]*([4-9]\.\d|10\.0|[4-9])', text_lower)
        cgpa = float(cgpa_match.group(1)) if cgpa_match else 7.5
        
        # 2. Tech Skills Base Scores
        dsa_keywords = ['data structure', 'algorithms', 'leetcode', 'dynamic programming', 'trees', 'graphs', 'arrays', 'competitive programming', 'codeforces']
        core_cs_keywords = ['operating system', 'dbms', 'database', 'sql', 'computer networks', 'system design', 'mongodb', 'mysql', 'postgresql']
        
        dsa_matches = sum(1 for kw in dsa_keywords if kw in text_lower)
        core_cs_matches = sum(1 for kw in core_cs_keywords if kw in text_lower)
        
        # Map matches to a reasonable score (0-100)
        dsa_score = min(100, 40 + (dsa_matches * 10))
        core_cs_score = min(100, 40 + (core_cs_matches * 10))
        
        # 3. Internships
        intern_matches = len(re.findall(r'\bintern\b|\binternship\b', text_lower))
        internships = min(4, max(0, intern_matches // 2)) # Assume 'internship' mentioned twice per role usually
        
        # 4. Hackathons
        hackathon_matches = len(re.findall(r'hackathon', text_lower))
        hackathons_won = min(3, hackathon_matches)
        
        # 5. Projects
        project_count = text_lower.count('project')
        # Heuristic: 1 project per 2 mentions, roughly. Cap at 6.
        projects_completed = min(6, max(1, project_count // 2)) 
        
        # 6. Communication (Inferred from leadership/soft skill keywords)
        soft_skills = ['leadership', 'communication', 'team', 'managed', 'presented', 'organized']
        soft_skill_matches = sum(1 for kw in soft_skills if kw in text_lower)
        communication_skill = min(10, 5 + soft_skill_matches)

        parsed_data = {
            'cgpa': cgpa,
            'dsa_score': dsa_score,
            'core_cs_score': core_cs_score,
            'internships': internships,
            'hackathons_won': hackathons_won,
            'projects_completed': projects_completed,
            'communication_skill': communication_skill,
            'aptitude_score': 70, # Defaulting aptitude to average as it's hard to parse from a resume
            'iq': 105
        }
        
        return jsonify({'message': 'Resume parsed successfully', 'data': parsed_data})
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Failed to parse resume: {str(e)}'}), 500

@app.route('/predict', methods=['POST'])
def predict():
    if best_model is None or baseline_metrics is None:
        return jsonify({'error': 'Machine learning model is not initialized. Please run train.py first.'}), 500
        
    try:
        data = request.json
        
        # Parse inputs
        user_features = {
            'cgpa': float(data.get('cgpa', 7.0)),
            'iq': float(data.get('iq', 100)),
            'internships': int(data.get('internships', 0)),
            'communication_skill': int(data.get('communication_skill', 5)),
            'dsa_score': float(data.get('dsa_score', 50)),
            'core_cs_score': float(data.get('core_cs_score', 50)),
            'projects_completed': int(data.get('projects_completed', 0)),
            'hackathons_won': int(data.get('hackathons_won', 0)),
            'aptitude_score': float(data.get('aptitude_score', 50))
        }
        
        # Prepare DataFrame
        input_data = pd.DataFrame([user_features])
        
        # Predict
        prediction = int(best_model.predict(input_data)[0])
        probability = float(best_model.predict_proba(input_data)[0][1]) * 100
        
        # Generate Feedback, Roles, and Tiers
        feedback = generate_actionable_feedback(user_features, baseline_metrics)
        roles = recommend_roles(user_features)
        company_tiers = estimate_company_tier_fit(probability)
        
        result = {
            'placed': bool(prediction),
            'probability': round(probability, 1),
            'prediction_text': "Likely to be Placed" if prediction == 1 else "Needs Improvement for Placement",
            'user_metrics': user_features,
            'baseline_metrics': baseline_metrics,
            'actionable_feedback': feedback,
            'recommended_roles': roles,
            'company_tiers': company_tiers
        }
        
        return jsonify(result)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
