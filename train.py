import os
import urllib.request
import json
import pandas as pd
import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environment
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Configurations
DATA_DIR = 'data'
MODELS_DIR = 'models'
CHARTS_DIR = os.path.join('static', 'images', 'charts')
DATASET_URL = "https://raw.githubusercontent.com/PAIshanMadusha/crop-recommendation-model/main/dataset/Crop_recommendation.csv"
CSV_PATH = os.path.join(DATA_DIR, 'Crop_recommendation.csv')
STATS_PATH = os.path.join(DATA_DIR, 'crop_stats.json')
MODEL_PATH = os.path.join(MODELS_DIR, 'crop_model.pkl')

def ensure_directories():
    for directory in [DATA_DIR, MODELS_DIR, CHARTS_DIR]:
        os.makedirs(directory, exist_ok=True)
        print(f"Directory ensured: {directory}")

def download_dataset():
    if os.path.exists(CSV_PATH):
        print(f"Dataset already exists at {CSV_PATH}")
        return
    
    print(f"Downloading dataset from {DATASET_URL}...")
    try:
        urllib.request.urlretrieve(DATASET_URL, CSV_PATH)
        print("Download successful.")
    except Exception as e:
        print(f"Download failed: {e}. Generating synthetic fallback dataset...")
        generate_synthetic_dataset()

def generate_synthetic_dataset():
    # List of 22 standard crops
    crops = [
        'rice', 'maize', 'chickpea', 'kidneybeans', 'pigeonpies', 'mothbeans', 
        'mungbean', 'blackgram', 'lentil', 'pomegranate', 'banana', 'mango', 
        'grapes', 'watermelon', 'muskmelon', 'apple', 'orange', 'papaya', 
        'coconut', 'cotton', 'jute', 'coffee'
    ]
    
    # Define approximate normal distributions for each crop
    # Format: crop: { feature: (mean, std) }
    crop_profiles = {
        'rice': {'N': (80, 10), 'P': (45, 5), 'K': (40, 5), 'temperature': (23.6, 2), 'humidity': (82.2, 3), 'ph': (6.4, 0.4), 'rainfall': (236.1, 25)},
        'maize': {'N': (77, 12), 'P': (48, 6), 'K': (20, 3), 'temperature': (22.3, 3), 'humidity': (65.4, 6), 'ph': (6.2, 0.4), 'rainfall': (84.7, 15)},
        'chickpea': {'N': (40, 8), 'P': (67, 7), 'K': (80, 6), 'temperature': (18.8, 2), 'humidity': (16.8, 3), 'ph': (7.3, 0.5), 'rainfall': (80.1, 10)},
        'kidneybeans': {'N': (20, 5), 'P': (67, 6), 'K': (20, 3), 'temperature': (20.1, 3), 'humidity': (21.6, 3), 'ph': (5.7, 0.3), 'rainfall': (105.9, 15)},
        'pigeonpies': {'N': (20, 6), 'P': (67, 5), 'K': (20, 4), 'temperature': (27.7, 2), 'humidity': (48.0, 5), 'ph': (5.7, 0.4), 'rainfall': (149.4, 25)},
        'mothbeans': {'N': (21, 5), 'P': (48, 5), 'K': (20, 3), 'temperature': (28.1, 2), 'humidity': (53.1, 5), 'ph': (6.8, 0.5), 'rainfall': (51.1, 10)},
        'mungbean': {'N': (20, 4), 'P': (47, 5), 'K': (20, 3), 'temperature': (28.5, 2), 'humidity': (85.4, 3), 'ph': (6.7, 0.4), 'rainfall': (48.4, 8)},
        'blackgram': {'N': (40, 6), 'P': (47, 5), 'K': (20, 3), 'temperature': (29.9, 1.5), 'humidity': (65.1, 4), 'ph': (7.1, 0.4), 'rainfall': (67.8, 10)},
        'lentil': {'N': (18, 4), 'P': (68, 6), 'K': (19, 3), 'temperature': (24.5, 3), 'humidity': (64.8, 5), 'ph': (6.9, 0.4), 'rainfall': (45.6, 8)},
        'pomegranate': {'N': (18, 5), 'P': (18, 3), 'K': (40, 4), 'temperature': (21.8, 3), 'humidity': (90.1, 3), 'ph': (6.4, 0.5), 'rainfall': (107.5, 15)},
        'banana': {'N': (100, 10), 'P': (82, 7), 'K': (50, 4), 'temperature': (27.3, 2), 'humidity': (80.3, 4), 'ph': (5.9, 0.4), 'rainfall': (104.6, 12)},
        'mango': {'N': (20, 5), 'P': (27, 4), 'K': (30, 3), 'temperature': (31.2, 2), 'humidity': (50.1, 5), 'ph': (5.7, 0.4), 'rainfall': (94.7, 10)},
        'grapes': {'N': (23, 5), 'P': (132, 10), 'K': (200, 10), 'temperature': (23.8, 3), 'humidity': (81.8, 3), 'ph': (6.0, 0.3), 'rainfall': (69.6, 8)},
        'watermelon': {'N': (99, 10), 'P': (17, 3), 'K': (50, 4), 'temperature': (25.5, 2), 'humidity': (85.1, 3), 'ph': (6.4, 0.4), 'rainfall': (50.7, 8)},
        'muskmelon': {'N': (100, 8), 'P': (17, 3), 'K': (50, 3), 'temperature': (28.6, 2), 'humidity': (92.1, 2), 'ph': (6.3, 0.3), 'rainfall': (24.6, 4)},
        'apple': {'N': (20, 5), 'P': (134, 8), 'K': (199, 8), 'temperature': (22.6, 2), 'humidity': (92.3, 2), 'ph': (5.9, 0.4), 'rainfall': (112.6, 12)},
        'orange': {'N': (19, 5), 'P': (16, 3), 'K': (10, 2), 'temperature': (22.7, 3), 'humidity': (92.1, 2), 'ph': (7.0, 0.4), 'rainfall': (110.4, 12)},
        'papaya': {'N': (49, 8), 'P': (59, 6), 'K': (50, 4), 'temperature': (33.7, 3), 'humidity': (92.4, 3), 'ph': (6.7, 0.4), 'rainfall': (142.6, 20)},
        'coconut': {'N': (21, 5), 'P': (16, 3), 'K': (30, 3), 'temperature': (27.4, 2), 'humidity': (94.8, 2), 'ph': (5.9, 0.4), 'rainfall': (175.6, 20)},
        'cotton': {'N': (117, 12), 'P': (46, 5), 'K': (19, 3), 'temperature': (23.9, 2), 'humidity': (79.8, 3), 'ph': (6.8, 0.4), 'rainfall': (80.3, 10)},
        'jute': {'N': (78, 10), 'P': (46, 5), 'K': (40, 4), 'temperature': (24.9, 2), 'humidity': (79.6, 3), 'ph': (6.7, 0.4), 'rainfall': (174.7, 18)},
        'coffee': {'N': (101, 10), 'P': (28, 4), 'K': (30, 3), 'temperature': (25.5, 2), 'humidity': (58.8, 4), 'ph': (6.7, 0.4), 'rainfall': (158.0, 18)}
    }
    
    rows = []
    # Generate 100 samples per crop
    for crop in crops:
        profile = crop_profiles.get(crop)
        for _ in range(100):
            row = {}
            for col, (mean, std) in profile.items():
                val = np.random.normal(mean, std)
                # Ensure physical logic
                if col in ['N', 'P', 'K', 'rainfall']:
                    val = max(0.0, val)
                elif col == 'humidity':
                    val = clip(0.0, 100.0, val)
                elif col == 'ph':
                    val = clip(0.0, 14.0, val)
                row[col] = round(val, 2)
            row['label'] = crop
            rows.append(row)
            
    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    print("Synthetic fallback dataset generated successfully.")

def clip(min_val, max_val, val):
    return max(min_val, min(max_val, val))

def calculate_crop_stats(df):
    print("Calculating crop statistics...")
    stats = {}
    features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    
    # Calculate detailed statistics for each crop
    for crop in df['label'].unique():
        crop_df = df[df['label'] == crop]
        stats[crop] = {}
        for feature in features:
            stats[crop][feature] = {
                'mean': float(crop_df[feature].mean()),
                'std': float(crop_df[feature].std()),
                'min': float(crop_df[feature].min()),
                'max': float(crop_df[feature].max()),
                'q25': float(crop_df[feature].quantile(0.25)),
                'q75': float(crop_df[feature].quantile(0.75))
            }
            
    with open(STATS_PATH, 'w') as f:
        json.dump(stats, f, indent=4)
    print(f"Crop statistics saved to {STATS_PATH}")
    return stats

def train_and_evaluate_model():
    print("Loading data for training...")
    df = pd.read_csv(CSV_PATH)
    
    X = df.drop('label', axis=1)
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training RandomForestClassifier...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    y_pred = rf_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model accuracy: {accuracy:.4f}")
    
    # Classification Report
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the model
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(rf_model, f)
    print(f"Model saved to {MODEL_PATH}")
    
    # Generate Research Visualizations
    generate_visualizations(df, rf_model)
    
    return accuracy

def generate_visualizations(df, model):
    print("Generating visualizations...")
    sns.set_theme(style="darkgrid")
    
    # 1. Feature Importance
    plt.figure(figsize=(10, 6))
    importances = model.feature_importances_
    features = df.columns[:-1]
    indices = np.argsort(importances)[::-1]
    
    # Style styling for premium look
    colors = sns.color_palette("viridis", len(features))
    plt.bar(range(len(features)), importances[indices], color=colors, align="center")
    plt.xticks(range(len(features)), [features[i] for i in indices], rotation=45, fontsize=11)
    plt.title("Feature Importance in Crop Recommendation", fontsize=14, fontweight='bold', pad=15)
    plt.ylabel("Relative Importance Score", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, 'feature_importance.png'), dpi=300)
    plt.close()
    
    # 2. Correlation Matrix
    plt.figure(figsize=(9, 7))
    # Select numeric columns
    numeric_df = df.drop('label', axis=1)
    corr = numeric_df.corr()
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    sns.heatmap(
        corr, mask=mask, annot=True, cmap="coolwarm", fmt=".2f", 
        square=True, linewidths=.5, cbar_kws={"shrink": .8}
    )
    plt.title("Correlation Matrix of Soil & Climate Parameters", fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, 'correlation_matrix.png'), dpi=300)
    plt.close()
    
    # 3. Crop Distribution
    plt.figure(figsize=(12, 6))
    sns.countplot(y='label', data=df, order=df['label'].value_counts().index, palette="mako")
    plt.title("Crop Samples Distribution in Dataset", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Sample Count", fontsize=12)
    plt.ylabel("Crop Type", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, 'crop_distribution.png'), dpi=300)
    plt.close()
    
    print("Visualizations generated and saved in static/images/charts/")

if __name__ == '__main__':
    ensure_directories()
    download_dataset()
    df = pd.read_csv(CSV_PATH)
    calculate_crop_stats(df)
    train_and_evaluate_model()
    print("Training process finished successfully!")
