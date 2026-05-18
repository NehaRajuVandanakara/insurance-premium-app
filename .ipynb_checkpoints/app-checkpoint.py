from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Load machine learning assets securely
try:
    model = joblib.load('insurance_model.pkl')
    model_columns = joblib.load('insurance_columns.pkl')
    scaler = joblib.load('insurance_scaler.pkl')
    print("All insurance ML assets loaded perfectly!")
except FileNotFoundError:
    print("Error: Missing .pkl files in the root folder.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        json_data = request.get_json()
        if not json_data:
            return jsonify({"status": "error", "message": "No input provided"}), 400
        
        # 1. Create an empty input row set to 0 matching model columns
        final_input = pd.DataFrame(0, index=[0], columns=model_columns)
        
        # 2. Extract values from the web form request
        age = json_data.get('age', 30)
        bmi = json_data.get('bmi', 25.0)
        children = json_data.get('children', 0)
        
        sex = json_data.get('sex', 'male')
        smoker = json_data.get('smoker', 'no')
        region = json_data.get('region', 'southwest')
        
        # 3. Populate numerical fields
        final_input['age'] = age
        final_input['bmi'] = bmi
        final_input['children'] = children
        
        # 4. Standardize numerical fields using the fitted scaler
        num_cols = ['age', 'bmi', 'children']
        final_input[num_cols] = scaler.transform(final_input[num_cols])
        
        # 5. Flip the correct categorical dummy columns to 1
        for category_col in [f"sex_{sex}", f"smoker_{smoker}", f"region_{region}"]:
            if category_col in final_input.columns:
                final_input[category_col] = 1
                
        # 6. Run prediction
        prediction = model.predict(final_input)[0]
        
        return jsonify({
            "status": "success",
            "estimated_cost": float(prediction)
        })
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)