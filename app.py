import os
import json
import pickle
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash
from crop_info import CROP_METADATA, RECOMMENDATION_TIPS

app = Flask(__name__)
app.secret_key = 'opti_crop_secret_key_for_flash_messages'

# Paths
DATA_DIR = 'data'
MODELS_DIR = 'models'
STATS_PATH = os.path.join(DATA_DIR, 'crop_stats.json')
MODEL_PATH = os.path.join(MODELS_DIR, 'crop_model.pkl')

# Global variables for model and statistics
model = None
crop_stats = None

def load_resources():
    global model, crop_stats
    
    # Auto-train if assets are missing
    if not os.path.exists(MODEL_PATH) or not os.path.exists(STATS_PATH):
        print("Model or statistics file missing! Running train.py...")
        try:
            import train
            train.ensure_directories()
            train.download_dataset()
            df = train.pd.read_csv(train.CSV_PATH)
            train.calculate_crop_stats(df)
            train.train_and_evaluate_model()
        except Exception as e:
            print(f"Error during auto-training: {e}")
            
    # Load Model
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, 'wb' if False else 'rb') as f:
                model = pickle.load(f)
            print("ML Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            
    # Load Statistics
    if os.path.exists(STATS_PATH):
        try:
            with open(STATS_PATH, 'r') as f:
                crop_stats = json.load(f)
            print("Crop statistics loaded successfully.")
        except Exception as e:
            print(f"Error loading crop stats: {e}")

# Call load_resources at startup
load_resources()

def evaluate_suitability(crop_name, n, p, k, temp, humidity, ph, rainfall):
    global crop_stats
    if not crop_stats or crop_name not in crop_stats:
        return None
    
    stats = crop_stats[crop_name]
    inputs = {
        'N': n,
        'P': p,
        'K': k,
        'temperature': temp,
        'humidity': humidity,
        'ph': ph,
        'rainfall': rainfall
    }
    
    feature_results = {}
    recommendations = []
    
    # Human-readable labels
    labels = {
        'N': 'Nitrogen (N)',
        'P': 'Phosphorus (P)',
        'K': 'Potassium (K)',
        'temperature': 'Temperature',
        'humidity': 'Relative Humidity',
        'ph': 'Soil pH Level',
        'rainfall': 'Rainfall'
    }
    
    units = {
        'N': ' mg/kg',
        'P': ' mg/kg',
        'K': ' mg/kg',
        'temperature': ' °C',
        'humidity': ' %',
        'ph': '',
        'rainfall': ' mm'
    }
    
    for feat, val in inputs.items():
        feat_stats = stats[feat]
        f_min = feat_stats['min']
        f_max = feat_stats['max']
        f_mean = feat_stats['mean']
        f_std = feat_stats['std'] if feat_stats['std'] > 0 else 1.0
        
        if f_min <= val <= f_max:
            score = 100.0
            status = 'Optimal'
        else:
            if val < f_min:
                diff = f_min - val
                status = 'Low'
            else:
                diff = val - f_max
                status = 'High'
            
            # Linear decay: deduct 20% score per standard deviation out of bounds
            score = max(0.0, 100.0 - (diff / f_std) * 20.0)
            
        feature_results[feat] = {
            'label': labels[feat],
            'value': val,
            'min': round(f_min, 1),
            'max': round(f_max, 1),
            'mean': round(f_mean, 1),
            'score': round(score, 1),
            'status': status,
            'unit': units[feat]
        }
        
        # Recommendations
        if status != 'Optimal':
            tip = RECOMMENDATION_TIPS.get(feat, {}).get(status, {})
            recommendations.append({
                'parameter': labels[feat],
                'status': status,
                'issue': tip.get('issue', f'{labels[feat]} level out of bounds'),
                'suggestion': tip.get('rec', 'Adjust soil inputs.')
            })
            
    # Calculate overall suitability score as the average score of all 7 parameters
    overall_score = sum(f['score'] for f in feature_results.values()) / 7.0
    
    return {
        'overall_score': round(overall_score, 1),
        'feature_results': feature_results,
        'recommendations': recommendations
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommendation', methods=['GET', 'POST'])
def recommendation():
    global model
    result = None
    input_data = {}
    
    # Ensure model is loaded
    if not model:
        load_resources()
        if not model:
            flash("Machine learning model is currently unavailable. Please train the model first.", "danger")
            return render_template('recommendation.html', result=None)
            
    if request.method == 'POST':
        try:
            # Get inputs
            n = float(request.form.get('n', 0))
            p = float(request.form.get('p', 0))
            k = float(request.form.get('k', 0))
            temp = float(request.form.get('temp', 0))
            humidity = float(request.form.get('humidity', 0))
            ph = float(request.form.get('ph', 0))
            rainfall = float(request.form.get('rainfall', 0))
            
            input_data = {
                'n': n, 'p': p, 'k': k, 
                'temp': temp, 'humidity': humidity, 
                'ph': ph, 'rainfall': rainfall
            }
            
            # Predict using pandas DataFrame to avoid scikit-learn warnings
            import pandas as pd
            features_df = pd.DataFrame([[n, p, k, temp, humidity, ph, rainfall]], 
                                       columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
            prediction = model.predict(features_df)[0]
            
            # Confidence
            confidence = 100.0
            if hasattr(model, 'predict_proba'):
                prob = model.predict_proba(features_df)
                class_idx = list(model.classes_).index(prediction)
                confidence = float(prob[0][class_idx]) * 100.0
                
            # Fetch crop metadata
            metadata = CROP_METADATA.get(prediction, {
                'name': prediction.capitalize(),
                'season': 'Unknown',
                'ideal_ph': '5.5–7.0',
                'yield': 'Unknown',
                'required_rainfall': 'Unknown',
                'ideal_temp': 'Unknown',
                'soil_type': 'Unknown',
                'description': 'No description available.',
                'icon': '🌱'
            })
            
            result = {
                'crop': prediction,
                'confidence': round(confidence, 1),
                'name': metadata['name'],
                'season': metadata['season'],
                'ideal_ph': metadata['ideal_ph'],
                'yield': metadata['yield'],
                'required_rainfall': metadata['required_rainfall'],
                'ideal_temp': metadata['ideal_temp'],
                'soil_type': metadata['soil_type'],
                'description': metadata['description'],
                'icon': metadata['icon']
            }
            
        except ValueError:
            flash("Please enter valid numeric values for all soil and environmental parameters.", "warning")
        except Exception as e:
            flash(f"An error occurred: {str(e)}", "danger")
            
    return render_template('recommendation.html', result=result, inputs=input_data)

@app.route('/suitability', methods=['GET', 'POST'])
def suitability():
    global crop_stats
    result = None
    input_data = {}
    
    # Ensure stats are loaded
    if not crop_stats:
        load_resources()
        if not crop_stats:
            flash("Crop statistics are currently unavailable.", "danger")
            return redirect(url_for('index'))
            
    crops_list = []
    for key, value in CROP_METADATA.items():
        crops_list.append({'id': key, 'name': value['name']})
    # Sort alphabetically by name
    crops_list = sorted(crops_list, key=lambda x: x['name'])
        
    if request.method == 'POST':
        try:
            target_crop = request.form.get('crop_name')
            n = float(request.form.get('n', 0))
            p = float(request.form.get('p', 0))
            k = float(request.form.get('k', 0))
            temp = float(request.form.get('temp', 0))
            humidity = float(request.form.get('humidity', 0))
            ph = float(request.form.get('ph', 0))
            rainfall = float(request.form.get('rainfall', 0))
            
            input_data = {
                'crop_name': target_crop,
                'n': n, 'p': p, 'k': k, 
                'temp': temp, 'humidity': humidity, 
                'ph': ph, 'rainfall': rainfall
            }
            
            analysis = evaluate_suitability(target_crop, n, p, k, temp, humidity, ph, rainfall)
            
            if analysis:
                result = {
                    'crop_id': target_crop,
                    'crop_name': CROP_METADATA.get(target_crop, {}).get('name', target_crop.capitalize()),
                    'icon': CROP_METADATA.get(target_crop, {}).get('icon', '🌱'),
                    'overall_score': analysis['overall_score'],
                    'feature_results': analysis['feature_results'],
                    'recommendations': analysis['recommendations']
                }
            else:
                flash("Could not evaluate suitability for the selected crop.", "warning")
                
        except ValueError:
            flash("Please enter valid numeric values for all soil and environmental parameters.", "warning")
            
    return render_template('suitability.html', crops=crops_list, result=result, inputs=input_data)

@app.route('/research')
def research():
    global crop_stats
    if not crop_stats:
        load_resources()
        
    dataset_info = {
        'num_samples': 2200 if os.path.exists(os.path.join(DATA_DIR, 'Crop_recommendation.csv')) else 0,
        'num_crops': len(crop_stats) if crop_stats else 0,
        'features': ['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH', 'Rainfall']
    }
    
    # Read CSV shape dynamically if exists
    csv_file = os.path.join(DATA_DIR, 'Crop_recommendation.csv')
    if os.path.exists(csv_file):
        try:
            import pandas as pd
            df = pd.read_csv(csv_file)
            dataset_info['num_samples'] = len(df)
            dataset_info['num_crops'] = df['label'].nunique()
        except:
            pass
            
    # Compile stats table
    table_stats = []
    if crop_stats:
        for crop_id, feats in sorted(crop_stats.items()):
            crop_name = CROP_METADATA.get(crop_id, {}).get('name', crop_id.capitalize())
            row = {
                'name': crop_name,
                'n_range': f"{round(feats['N']['min'], 1)} – {round(feats['N']['max'], 1)}",
                'p_range': f"{round(feats['P']['min'], 1)} – {round(feats['P']['max'], 1)}",
                'k_range': f"{round(feats['K']['min'], 1)} – {round(feats['K']['max'], 1)}",
                'temp_range': f"{round(feats['temperature']['min'], 1)} – {round(feats['temperature']['max'], 1)} °C",
                'humidity_range': f"{round(feats['humidity']['min'], 1)} – {round(feats['humidity']['max'], 1)} %",
                'ph_range': f"{round(feats['ph']['min'], 1)} – {round(feats['ph']['max'], 1)}",
                'rainfall_range': f"{round(feats['rainfall']['min'], 1)} – {round(feats['rainfall']['max'], 1)} mm",
            }
            table_stats.append(row)
            
    return render_template('research.html', dataset=dataset_info, table_stats=table_stats)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
