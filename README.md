# OptiCrop - Smart Agricultural Production Optimization Engine

OptiCrop is an advanced software system that utilizes data-driven insights to optimize agricultural production for different crops. By integrating key environmental factors (Nitrogen, Phosphorous, Potassium, temperature, humidity, pH, and rainfall), OptiCrop provides intelligent recommendations to farmers, researchers, and policymakers for maximizing yields and resource efficiency.

## 🔗 Project Links (For Evaluation)
> [!IMPORTANT]
> *   **GitHub Repository**: [https://github.com/balavenkatesh770-gif/opti-crop](https://github.com/balavenkatesh770-gif/opti-crop)
> *   **Live Demo Link**: Run locally at `http://127.0.0.1:5000` after following the setup instructions below.

---

## 🛠️ Technology Stack
*   **Backend Server**: Flask (Python Web Framework)
*   **Machine Learning**: Scikit-learn (Random Forest Classifier, accuracy: ~99.3%)
*   **Data Processing**: Pandas, NumPy
*   **Data Visualization**: Matplotlib, Seaborn (Correlation Heatmap, Feature Importances)
*   **Front-End Layout**: HTML5, Vanilla CSS (Glassmorphic dark-theme design), Vanilla Javascript

---

## 📂 Directory Structure
```
/opti-crop/
│
├── data/
│   ├── Crop_recommendation.csv (Loaded from standard agricultural dataset)
│   └── crop_stats.json (Computed stats for crop suitability analysis)
│
├── models/
│   └── crop_model.pkl (Trained Random Forest Classifier model)
│
├── static/
│   ├── css/
│   │   └── style.css (Custom premium dark glassmorphism styling)
│   ├── js/
│   │   └── main.js (Main front-end scripting for sliders & search)
│   └── images/
│       ├── hero.png (Stunning dashboard hero banner)
│       └── charts/
│           ├── correlation_matrix.png (Generated parameter correlation map)
│           ├── crop_distribution.png (Generated count plot of crop samples)
│           └── feature_importance.png (Generated model feature weight graph)
│
├── templates/
│   ├── base.html (Common navbar, layout, and footer)
│   ├── index.html (Dashboard home page)
│   ├── recommendation.html (Scenario 1: Crop Recommendation page)
│   ├── suitability.html (Scenario 2: Crop Suitability Assessment page)
│   └── research.html (Scenario 3: Research statistics dashboard)
│
├── app.py (Main Flask server application)
├── train.py (Machine learning training & visualization pipeline)
├── requirements.txt (Dependencies list)
└── README.md (This file)
```

---

## 🚀 Scenario Modules

### 🌾 Scenario 1: Smart Crop Recommendation
Allows farmers to input soil nutrients (N, P, K), pH, temperature, humidity, and rainfall using intuitive sliders. The system feeds inputs to the Random Forest model and displays the predicted optimal crop, model confidence, growing season, expected yield, and soil preferences.

### 📊 Scenario 2: Crop Suitability & Environmental Assessment
Enables users to select a target crop and input current parameters. The engine calculates a compatibility score (0–100%) by evaluating how far the inputs are from the crop's statistical distribution. It visualizes parameter ranges and lists corrective agricultural recommendations (e.g., applying specific fertilizers or adjusting drainage).

### 🔬 Scenario 3: Agricultural Research & Policy Planning
Provides researchers and policy planners with data-driven insights. Displays the ML model's decision weights (feature importances), an environmental correlation heatmap, dataset statistics, and a searchable reference table of optimal ranges for all 22 crop classes.

---

## 💻 Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.x** installed. We recommend setting up a virtual environment.

### 2. Install Dependencies
Install all required libraries via pip:
```bash
pip install -r requirements.txt
```

### 3. Train the Model & Generate Visualizations
Run the training script to download the dataset, train the RandomForest model, and compile the stats/charts:
```bash
python train.py
```
This script will output the model training accuracy and save files to `/models`, `/data`, and `/static/images/charts`.

### 4. Run the Web App
Start the Flask development server:
```bash
python app.py
```
Access the application by navigating to **`http://127.0.0.1:5000`** in your web browser.
