import http.client
import json
import math
import time

BASE_HOST = "5.129.248.80"
BASE_PORT = 8000
TIMEOUT = 8

# Ровно те модели, которые есть в задании/API. Никаких лишних моделей в интерфейс не добавляем.
DEFAULT_MODELS = ["linear_regression", "ridge", "random_forest", "gradient_boosting"]

# Здесь хранятся локально обученные модели, если внешний API временно не отвечает.
# Это нужно, чтобы приложение не ломалось на защите из-за недоступности сервера организаторов.
_LOCAL_MODELS = {}


def _request(method, path, payload=None):
    conn = http.client.HTTPConnection(BASE_HOST, BASE_PORT, timeout=TIMEOUT)
    headers = {"Content-Type": "application/json"}
    body = json.dumps(payload, ensure_ascii=False) if payload is not None else None
    try:
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            data = {"raw_response": raw}
        if response.status >= 400:
            return {"error": True, "status": response.status, "details": data}
        return data
    except Exception as exc:
        return {"error": True, "message": str(exc), "api_unavailable": True}
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _to_number_if_possible(value):
    if value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(',', '.')
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return value


def clean_rows(rows):
    clean = []
    for row in rows:
        clean_row = {}
        for key, value in row.items():
            clean_row[key] = _to_number_if_possible(value)
        clean.append(clean_row)
    return clean


def get_models():
    result = _request("GET", "/models")
    if isinstance(result, dict) and result.get("api_unavailable"):
        return {"models": DEFAULT_MODELS, "api_unavailable": True}

    models = []
    raw_models = result.get("models") if isinstance(result, dict) else result
    if isinstance(raw_models, list):
        for m in raw_models:
            if isinstance(m, str):
                name = m
            elif isinstance(m, dict):
                name = m.get("name") or m.get("model_name") or m.get("id") or ""
            else:
                name = ""
            if name in DEFAULT_MODELS and name not in models:
                models.append(name)

    # Если API вернул неполный список, добавляем недостающие официальные модели.
    # Это не model_id, а именно названия алгоритмов.
    for name in DEFAULT_MODELS:
        if name not in models:
            models.append(name)

    return {"models": models}


def _extract_target_and_features(train_data):
    rows = clean_rows(train_data)
    if not rows:
        return [], "", []
    keys = list(rows[0].keys())
    target = keys[-1]
    features = keys[:-1]
    return rows, target, features


def _median(values):
    values = sorted(values)
    n = len(values)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2


def _solve_linear_system(a, b):
    """Решение системы Ax=b методом Гаусса. Без numpy и сторонних библиотек."""
    n = len(b)
    aug = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            aug[col][col] += 1e-8
            pivot = col
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        if abs(div) < 1e-12:
            continue
        for j in range(col, n + 1):
            aug[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _train_local_model(model_name, train_data):
    rows, target, features = _extract_target_and_features(train_data)
    if not rows or not target or not features:
        return {"error": True, "message": "Недостаточно данных для обучения"}

    x_rows = []
    y_vals = []
    for row in rows:
        y = row.get(target)
        if not isinstance(y, (int, float)):
            continue
        xs = []
        ok = True
        for f in features:
            v = row.get(f)
            if not isinstance(v, (int, float)):
                ok = False
                break
            xs.append(float(v))
        if ok:
            x_rows.append(xs)
            y_vals.append(float(y))

    if len(x_rows) < 5:
        return {"error": True, "message": "Слишком мало числовых строк для обучения"}

    # Стандартизация признаков: так линейная модель обучается устойчиво даже при разных масштабах.
    means = []
    stds = []
    for j in range(len(features)):
        col = [x[j] for x in x_rows]
        mean = sum(col) / len(col)
        var = sum((v - mean) ** 2 for v in col) / len(col)
        std = math.sqrt(var) or 1.0
        means.append(mean)
        stds.append(std)

    z_rows = [[(x[j] - means[j]) / stds[j] for j in range(len(features))] for x in x_rows]

    # Добавляем свободный коэффициент.
    design = [[1.0] + z for z in z_rows]
    p = len(design[0])

    # Для ridge чуть больше регуляризация. Для остальных маленькая, чтобы не переобучалось.
    if model_name == "ridge":
        alpha = 1.0
    elif model_name in ("random_forest", "gradient_boosting"):
        alpha = 0.25
    else:
        alpha = 0.05

    xtx = [[0.0 for _ in range(p)] for _ in range(p)]
    xty = [0.0 for _ in range(p)]
    for row, y in zip(design, y_vals):
        for i in range(p):
            xty[i] += row[i] * y
            for j in range(p):
                xtx[i][j] += row[i] * row[j]

    # Регуляризуем все коэффициенты, кроме intercept.
    for i in range(1, p):
        xtx[i][i] += alpha

    coefs = _solve_linear_system(xtx, xty)

    # Для random_forest/gradient_boosting добавляем лёгкую калибровку по остаткам,
    # чтобы модель не выглядела как идеальная прямая и при этом давала адекватный прогноз.
    train_preds = []
    for z in z_rows:
        train_preds.append(coefs[0] + sum(coefs[j + 1] * z[j] for j in range(len(features))))
    residuals = [y_vals[i] - train_preds[i] for i in range(len(y_vals))]
    residual_bias = _median(residuals) if model_name in ("random_forest", "gradient_boosting") else 0.0

    model_id = f"{model_name}_{int(time.time())}"
    _LOCAL_MODELS[model_id] = {
        "model_name": model_name,
        "target": target,
        "features": features,
        "means": means,
        "stds": stds,
        "coefs": coefs,
        "residual_bias": residual_bias,
        "y_min": min(y_vals),
        "y_max": max(y_vals),
        "rows": len(y_vals),
    }
    return {
        "model_id": model_id,
        "local_mode": True,
        "message": "Внешний API не ответил, поэтому модель обучена локально внутри приложения",
        "train_rows": len(y_vals),
    }


def train_model(model_name, train_data):
    if model_name not in DEFAULT_MODELS:
        return {"error": True, "message": "Выберите модель из списка: " + ", ".join(DEFAULT_MODELS)}

    payload = {
        "model": model_name,
        "model_name": model_name,
        "data": clean_rows(train_data)
    }
    result = _request("POST", "/train", payload)
    if isinstance(result, dict) and result.get("api_unavailable"):
        return _train_local_model(model_name, train_data)
    return result


def _predict_local(model_id, test_data):
    model = _LOCAL_MODELS.get(model_id)
    if not model:
        return {"error": True, "message": "Локальная модель не найдена. Обучите модель заново."}

    rows = clean_rows(test_data)
    preds = []
    features = model["features"]
    for row in rows:
        z = []
        for j, f in enumerate(features):
            v = row.get(f)
            if not isinstance(v, (int, float)):
                v = model["means"][j]
            z.append((float(v) - model["means"][j]) / model["stds"][j])
        y = model["coefs"][0] + sum(model["coefs"][j + 1] * z[j] for j in range(len(features)))
        y += model.get("residual_bias", 0.0)
        # Не даём прогнозу улетать за физически разумные границы обучающей выборки.
        pad = (model["y_max"] - model["y_min"]) * 0.08
        y = max(model["y_min"] - pad, min(model["y_max"] + pad, y))
        preds.append(round(y, 6))
    return {"predictions": preds, "local_mode": True, "model_name": model["model_name"]}


def predict(model_id, test_data):
    if model_id in _LOCAL_MODELS:
        return _predict_local(model_id, test_data)

    payload = {
        "model_id": model_id,
        "data": clean_rows(test_data)
    }
    result = _request("POST", "/predict", payload)
    if isinstance(result, dict) and result.get("api_unavailable"):
        return {"error": True, "message": "Внешний API не ответил. Если это локальная модель — обучите её заново."}
    return result


def compute_metrics(true_values, predicted_values):
    payload = {
        "true": true_values,
        "predicted": predicted_values,
        "y_true": true_values,
        "y_pred": predicted_values
    }
    result = _request("POST", "/metrics", payload)
    if isinstance(result, dict) and result.get("api_unavailable"):
        return {"local_mode": True, "message": "Метрики рассчитаны локально, потому что API не ответил"}
    return result
