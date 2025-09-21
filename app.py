from flask import Flask, render_template, request, redirect, url_for
import joblib
import numpy as np

# Define manual mappings
t_stage_mapping = {'T1': 0, 'T2': 1, 'T3': 2, 'T4': 3}
n_stage_mapping = {'N1': 0, 'N2': 1, 'N3': 2}
a_stage_mapping = {'Regional': 0, 'Distant': 1}
status_mapping = {'Alive': 0, 'Dead': 1}

# Load the model
model2= joblib.load('model2.joblib')
model= joblib.load('knn_model.joblib')


app = Flask(__name__)

# Welcome page
@app.route('/')
def welcome():
    return render_template('first.html')  # Welcome page template
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        # Define the list of 20 selected features
        features = [
            'concave_points_worst', 'perimeter_worst', 'concave_points_mean',
            'radius_worst', 'perimeter_mean', 'area_worst', 'radius_mean',
            'area_mean', 'concavity_mean', 'concavity_worst', 
            'compactness_mean', 'compactness_worst', 'radius_se',
            'perimeter_se', 'area_se', 'texture_worst', 
            'smoothness_worst', 'symmetry_worst', 'texture_mean', 
            'concave_points_se'
        ]
        
        # Extract input values for each feature from the form
        try:
          input_features = [float(request.form[feature]) for feature in features]

        except ValueError:
            return render_template('index2.html', prediction="Invalid input. Please enter numeric values.")
        
        # Prepare the input array for the model
        input_array = np.array([input_features])  # Reshape for prediction
        
        # Predict using the model
        prediction = model.predict(input_array)[0]
        
        # Render the result in the template
        return render_template('index2.html', prediction=prediction)
    
    # Render the form if the request method is GET
    return render_template('index2.html', prediction=None)


# Prediction page
@app.route('/classify', methods=['GET', 'POST'])
def classify():
    if request.method == 'POST':
        try:
            # Map input values using manual mappings
            input_features = [
                t_stage_mapping.get(request.form['T_Stage'], -1),
                n_stage_mapping.get(request.form['N_Stage'], -1),
                a_stage_mapping.get(request.form['A_Stage'], -1),
                status_mapping.get(request.form['Status'], -1),
                float(request.form['Tumor_Size']),
                float(request.form['Regional_Node_Examined']),
                float(request.form['Regional_Node_Positive']),
            ]

            # Check for any invalid inputs
            if -1 in input_features[:4]:  # Check only categorical inputs
                return "Error: Invalid categorical input value(s)."

            # Convert to array and make prediction
            input_array = np.array([input_features])
            classify = model2.predict(input_array)[0]

            # Map numeric prediction back to stage name
            stage_mapping = {0: 'IIA', 1: 'IIB', 2: 'IIIA', 3: 'IIIB', 4: 'IIIC'}
            predicted_stage = stage_mapping.get(classify, "Unknown")

            return render_template('index.html', classify=predicted_stage)

        except ValueError as e:
            return f"Error: Invalid input value. {str(e)}"

    return render_template('index.html', classify=None)

if __name__ == '__main__':
    app.run(debug=True)
