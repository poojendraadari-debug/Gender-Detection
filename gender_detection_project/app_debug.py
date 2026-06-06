from flask import Flask, render_template, request, jsonify
import joblib
import sys
import traceback

try:
    app = Flask(__name__)

    # Load model and vectorizer
    print("Loading models...", file=sys.stderr)
    sys.stderr.flush()
    
    model = joblib.load('gender_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    
    print("Models loaded successfully!", file=sys.stderr)
    sys.stderr.flush()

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
            print(f"Error in predict: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return jsonify({
                'error': str(e)
            })

    if __name__ == '__main__':
        print("Starting Flask server...", file=sys.stderr)
        sys.stderr.flush()
        app.run(debug=True)
        
except Exception as e:
    print(f"Error loading app: {str(e)}", file=sys.stderr)
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)
