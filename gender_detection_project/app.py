from flask import Flask, render_template, request, jsonify
import joblib

app = Flask(__name__)

# Load model and vectorizer

model = joblib.load('gender_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        name = data['name']

        # Transform input
        transformed_name = vectorizer.transform([name])

        # Prediction
        prediction = model.predict(transformed_name)[0]

        # Probability
        probability = model.predict_proba(transformed_name).max() * 100

        return jsonify({
            'prediction': prediction,
            'confidence': round(probability, 2)
        })

    except Exception as e:
        return jsonify({
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True)