from flask import Flask, request, jsonify
from flask_cors import CORS
from predict_tomorrow import predict_for_district

app = Flask(__name__)
CORS(app)

@app.get("/predict")
def predict_weather():
    district = request.args.get("district")
    if not district:
        return {"error": "district required"}, 400

    result = predict_for_district(district)
    return jsonify(result)

if __name__ == "__main__":
    app.run(port=5005, debug=True)
