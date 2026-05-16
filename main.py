import csv
import io
import json
import math
import os
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

from api_client import get_models, train_model, predict, compute_metrics
from database import init_db, add_log, get_logs, create_user, authenticate_user, save_user_state, get_user_state

HOST = "localhost"
PORT = 8080


def csv_to_dicts(csv_text):
    reader = csv.DictReader(io.StringIO(csv_text))
    return [dict(row) for row in reader]


def get_headers(csv_text):
    reader = csv.reader(io.StringIO(csv_text))
    try:
        return next(reader)
    except StopIteration:
        return []


def to_float(value):
    try:
        return float(str(value).replace(',', '.'))
    except Exception:
        return None


def extract_predictions(api_result):
    if not isinstance(api_result, dict):
        return []
    preds = api_result.get("predictions") or api_result.get("prediction") or api_result.get("predicted") or api_result.get("result") or []
    if isinstance(preds, dict):
        preds = list(preds.values())
    clean = []
    for item in preds:
        if isinstance(item, dict):
            value = item.get("value")
            if value is None and item:
                value = list(item.values())[0]
        else:
            value = item
        value = to_float(value)
        if value is not None:
            clean.append(value)
    return clean


def local_metrics(true_values, predicted_values):
    n = min(len(true_values), len(predicted_values))
    if n == 0:
        return {"mae": None, "mse": None, "rmse": None, "r2": None, "n": 0}
    y = true_values[:n]
    p = predicted_values[:n]
    mae = sum(abs(y[i] - p[i]) for i in range(n)) / n
    mse = sum((y[i] - p[i]) ** 2 for i in range(n)) / n
    rmse = math.sqrt(mse)
    mean_y = sum(y) / n
    ss_res = sum((y[i] - p[i]) ** 2 for i in range(n))
    ss_tot = sum((v - mean_y) ** 2 for v in y)
    r2 = None if ss_tot == 0 else 1 - ss_res / ss_tot
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2, "n": n}


def safe_slice(rows, start, end):
    start = max(0, int(start or 0))
    end = int(end or len(rows))
    if end <= 0 or end > len(rows):
        end = len(rows)
    return rows[start:end]


def remove_target_column(rows, target):
    """Для предсказания отправляем в API только признаки, без целевого столбца."""
    if not target:
        return rows
    clean = []
    for row in rows:
        new_row = dict(row)
        new_row.pop(target, None)
        clean.append(new_row)
    return clean


class OilHandler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self.serve_file("templates/index.html", "text/html; charset=utf-8")
        elif parsed.path == "/api/models":
            result = get_models()
            add_log("get_models", result)
            self.send_json(result)
        elif parsed.path == "/api/logs":
            self.send_json(get_logs())
        else:
            self.send_error(404, "Not found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        body = self.read_json_body()
        if body is None:
            self.send_json({"error": True, "message": "Некорректный JSON"}, status=400)
            return

        if parsed.path == "/api/register":
            self.send_json(create_user(body.get("username", ""), body.get("password", ""), body.get("email", "")))

        elif parsed.path == "/api/login":
            self.send_json(authenticate_user(body.get("username", ""), body.get("password", "")))

        elif parsed.path == "/api/user_state":
            self.send_json(save_user_state(body.get("username", ""), body.get("last_tab", "data"), body.get("app_state")))

        elif parsed.path == "/api/get_user_state":
            self.send_json(get_user_state(body.get("username", "")))

        elif parsed.path == "/api/analyze":
            csv_text = body.get("csv_data", "")
            rows = csv_to_dicts(csv_text)
            headers = get_headers(csv_text)
            target = headers[-1] if headers else ""
            result = {
                "rows": len(rows),
                "columns": len(headers),
                "features": max(len(headers) - 1, 0),
                "target": target,
                "headers": headers,
                "preview": rows[:10]
            }
            add_log("analyze", {"rows": len(rows), "target": target}, body.get("user", "demo_user"))
            self.send_json(result)

        elif parsed.path == "/api/train":
            csv_text = body.get("csv_data", "")
            model_name = body.get("model_name", "")
            rows = csv_to_dicts(csv_text)
            train_rows = safe_slice(rows, body.get("start_row", 0), body.get("end_row", len(rows)))
            result = train_model(model_name, train_rows)
            add_log("train", {"model": model_name, "train_rows": len(train_rows), "result": result}, body.get("user", "demo_user"))
            self.send_json(result)

        elif parsed.path == "/api/predict":
            csv_text = body.get("csv_data", "")
            model_id = body.get("model_id", "")
            rows = csv_to_dicts(csv_text)
            headers = get_headers(csv_text)
            target = headers[-1] if headers else ""
            test_rows = safe_slice(rows, body.get("start_row", 0), body.get("end_row", len(rows)))
            feature_rows = remove_target_column(test_rows, target)
            result = predict(model_id, feature_rows)
            predictions = extract_predictions(result)
            true_values = []
            for row in test_rows:
                value = to_float(row.get(target))
                if value is not None:
                    true_values.append(value)
            response = {
                "api_result": result,
                "predictions": predictions,
                "true_values": true_values[:len(predictions)],
                "rows": len(test_rows)
            }
            add_log("predict", {"model_id": model_id, "test_rows": len(test_rows), "predictions_count": len(predictions)}, body.get("user", "demo_user"))
            self.send_json(response)

        elif parsed.path == "/api/metrics":
            true_values = [to_float(v) for v in body.get("true_values", [])]
            predicted_values = [to_float(v) for v in body.get("predicted_values", [])]
            true_values = [v for v in true_values if v is not None]
            predicted_values = [v for v in predicted_values if v is not None]
            api_metrics = compute_metrics(true_values, predicted_values)
            response = {
                "api_metrics": api_metrics,
                "local_metrics": local_metrics(true_values, predicted_values)
            }
            add_log("metrics", response, body.get("user", "demo_user"))
            self.send_json(response)

        elif parsed.path == "/api/experiment":
            csv_text = body.get("csv_data", "")
            model_names = body.get("model_names", [])
            start_row = int(body.get("start_row", 0))
            end_row = int(body.get("end_row", 0))
            rows = csv_to_dicts(csv_text)
            headers = get_headers(csv_text)
            target = headers[-1] if headers else ""
            train_rows = safe_slice(rows, start_row, end_row)
            test_rows = safe_slice(rows, end_row, len(rows))
            results = []
            for model_name in model_names:
                train_result = train_model(model_name, train_rows)
                model_id = train_result.get("model_id") or train_result.get("id") or train_result.get("modelId")
                if not model_id:
                    results.append({"model": model_name, "error": True, "message": train_result.get("message") if isinstance(train_result, dict) else "API не вернул ID модели"})
                    continue
                feature_test_rows = remove_target_column(test_rows, target)
                pred_result = predict(model_id, feature_test_rows)
                predictions = extract_predictions(pred_result)
                true_values = []
                for row in test_rows:
                    value = to_float(row.get(target))
                    if value is not None:
                        true_values.append(value)
                metrics = local_metrics(true_values, predictions)
                results.append({
                    "model": model_name,
                    "model_id": model_id,
                    "metrics": metrics,
                    "predictions": predictions,
                    "true_values": true_values[:len(predictions)]
                })
            add_log("experiment", {"models": model_names, "results_count": len(results)}, body.get("user", "demo_user"))
            self.send_json({"results": results})
        else:
            self.send_error(404, "Not found")

    def read_json_body(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            return json.loads(raw or "{}")
        except json.JSONDecodeError:
            return None

    def serve_file(self, path, content_type):
        if not os.path.exists(path):
            self.send_error(404, "File not found")
            return
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))


def run():
    init_db()
    server = HTTPServer((HOST, PORT), OilHandler)
    print(f"Сервер запущен: http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    run()
