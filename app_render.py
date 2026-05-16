from flask import Flask, request, jsonify, send_from_directory
import csv
import io
import os
from api_client import get_models, train_model, predict, compute_metrics

app = Flask(__name__)
DATA_FILE = 'uploaded_data.csv'

def csv_to_dicts(csv_text):
    reader = csv.DictReader(io.StringIO(csv_text))
    return [row for row in reader]

def load_saved_data():
    if not os.path.exists(DATA_FILE):
        return None, []
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        csv_text = f.read()
    return csv_text, csv_to_dicts(csv_text)

@app.route('/')
def index():
    return send_from_directory('templates', 'index.html')

@app.route('/api/models')
def api_models():
    return jsonify(get_models())

@app.route('/api/upload', methods=['POST'])
def api_upload():
    data = request.get_json()
    csv_text = data.get('csv_data', '')
    with open(DATA_FILE, 'w', encoding='utf-8') as f:
        f.write(csv_text)
    all_data = csv_to_dicts(csv_text)
    return jsonify({
        "status": "ok",
        "rows": len(all_data),
        "features": len(all_data[0].keys()) - 1 if all_data else 0,
        "target": list(all_data[0].keys())[-1] if all_data else ""
    })

@app.route('/api/train', methods=['POST'])
def api_train():
    data = request.get_json()
    model_name = data.get('model_name', '')
    start_row = int(data.get('start_row', 0))
    end_row = int(data.get('end_row', 0))
    
    _, all_data = load_saved_data()
    if not all_data:
        return jsonify({"error": "no data"})
    
    train_data = all_data[start_row:end_row or len(all_data)]
    result = train_model(model_name, train_data)
    return jsonify(result)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json()
    model_id = data.get('model_id', '')
    start_row = int(data.get('start_row', 0))
    end_row = int(data.get('end_row', 0))
    
    _, all_data = load_saved_data()
    if not all_data:
        return jsonify({"error": "no data"})
    
    test_data = all_data[start_row:end_row or len(all_data)]
    if test_data:
        target_col = list(test_data[0].keys())[-1]
        test_data = [{k:v for k,v in row.items() if k != target_col} for row in test_data]
    
    result = predict(model_id, test_data)
    return jsonify(result)

@app.route('/api/metrics', methods=['POST'])
def api_metrics():
    data = request.get_json()
    model_id = data.get('model_id', '')
    start_row = int(data.get('start_row', 0))
    end_row = int(data.get('end_row', 0))
    
    _, all_data = load_saved_data()
    if not all_data:
        return jsonify({"error": "no data"})
    
    test_data = all_data[start_row:end_row or len(all_data)]
    target_col = list(test_data[0].keys())[-1]
    true_vals = [float(row[target_col]) for row in test_data]
    test_data_no_target = [{k:v for k,v in row.items() if k != target_col} for row in test_data]
    
    pred_result = predict(model_id, test_data_no_target)
    preds = pred_result.get('predictions', [])
    if preds and isinstance(preds[0], dict):
        preds = [list(p.values())[0] for p in preds]
    preds = [float(p) for p in preds]
    
    n = min(len(true_vals), len(preds))
    result = compute_metrics(true_vals[:n], preds[:n])
    return jsonify(result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 8000)))