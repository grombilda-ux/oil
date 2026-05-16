import sqlite3
import json
import hashlib
from datetime import datetime

DB_NAME = "logs.db"


def _connect():
    return sqlite3.connect(DB_NAME)


def init_db():
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user TEXT,
            action TEXT,
            details TEXT,
            timestamp TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            email TEXT UNIQUE,
            password_hash TEXT,
            created_at TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_states (
            username TEXT PRIMARY KEY,
            last_tab TEXT,
            app_state TEXT,
            updated_at TEXT
        )
    """)
    # Мягкое обновление старой базы, если она уже была создана предыдущей версией.
    for table, column, coltype in [
        ("users", "email", "TEXT"),
        ("user_states", "app_state", "TEXT")
    ]:
        cursor.execute(f"PRAGMA table_info({table})")
        cols = [row[1] for row in cursor.fetchall()]
        if column not in cols:
            cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {coltype}")
    conn.commit()
    conn.close()


def add_log(action, details, user="demo_user"):
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO logs (user, action, details, timestamp) VALUES (?, ?, ?, ?)",
        (user, action, json.dumps(details, ensure_ascii=False), datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()


def get_logs(limit=50):
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("SELECT id, user, action, details, timestamp FROM logs ORDER BY id DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [
        {"id": r[0], "user": r[1], "action": r[2], "details": r[3], "timestamp": r[4]}
        for r in rows
    ]


def _hash_password(password):
    return hashlib.sha256((password or "").encode("utf-8")).hexdigest()


def _password_is_strong(password):
    password = password or ""
    checks = [
        len(password) >= 8,
        any(ch.islower() for ch in password),
        any(ch.isupper() for ch in password),
        any(ch.isdigit() for ch in password),
        any(ch in "!@#$%^&*()-_=+[]{};:,.?/|\\" for ch in password),
    ]
    return all(checks)


def create_user(username, password, email=""):
    username = (username or "").strip()
    email = (email or "").strip().lower()
    password = password or ""
    if len(username) < 3:
        return {"error": True, "message": "Логин должен быть не короче 3 символов"}
    if "@" not in email or "." not in email:
        return {"error": True, "message": "Введите корректную почту"}
    if not _password_is_strong(password):
        return {"error": True, "message": "Пароль слабый: минимум 8 символов, большая и маленькая буква, цифра и спецсимвол"}
    conn = _connect()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (username, email, _hash_password(password), datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        )
        conn.commit()
        return {"ok": True, "username": username, "email": email}
    except sqlite3.IntegrityError:
        return {"error": True, "message": "Такой логин или почта уже зарегистрированы"}
    finally:
        conn.close()


def authenticate_user(username, password):
    username = (username or "").strip()
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("SELECT username, password_hash FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()
    if not row or row[1] != _hash_password(password):
        return {"error": True, "message": "Неверный логин или пароль"}
    return {"ok": True, "username": row[0]}


def save_user_state(username, last_tab, app_state=None):
    username = (username or "").strip()
    last_tab = (last_tab or "data").strip()
    if not username or username == "Гость":
        return {"ok": True, "saved": False}
    app_state_text = json.dumps(app_state, ensure_ascii=False) if app_state is not None else None
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("SELECT app_state FROM user_states WHERE username = ?", (username,))
    existing = cursor.fetchone()
    if app_state_text is None and existing:
        app_state_text = existing[0]
    cursor.execute(
        """
        INSERT INTO user_states (username, last_tab, app_state, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(username) DO UPDATE SET
            last_tab = excluded.last_tab,
            app_state = COALESCE(excluded.app_state, user_states.app_state),
            updated_at = excluded.updated_at
        """,
        (username, last_tab, app_state_text, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()
    return {"ok": True, "saved": True}


def get_user_state(username):
    username = (username or "").strip()
    if not username or username == "Гость":
        return {"ok": True, "last_tab": "data", "app_state": None}
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("SELECT last_tab, app_state FROM user_states WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()
    app_state = None
    if row and row[1]:
        try:
            app_state = json.loads(row[1])
        except Exception:
            app_state = None
    return {"ok": True, "last_tab": row[0] if row else "data", "app_state": app_state}
