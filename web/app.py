"""BarrageAI - application web Flask.

Connexion OAuth2 (Authorization Code + PKCE) via Keycloak, puis appel de l'API
FastAPI avec le jeton d'accès. Lancer : python web/app.py  ->  http://127.0.0.1:8000
"""
import base64
import hashlib
import json
import os
import secrets
import uuid
from urllib.parse import quote, urlencode

import requests
from flask import Flask, redirect, render_template, request, session, url_for

ISSUER = os.getenv("KEYCLOAK_ISSUER", "http://127.0.0.1:8082/realms/barrageai")
CLIENT_ID = os.getenv("WEB_CLIENT_ID", "barrageai-web")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8002").rstrip("/")
APP_URL = os.getenv("APP_URL", "http://127.0.0.1:8000").rstrip("/")
AUTH_URL = f"{ISSUER}/protocol/openid-connect/auth"
TOKEN_URL = f"{ISSUER}/protocol/openid-connect/token"
LOGOUT_URL = f"{ISSUER}/protocol/openid-connect/logout"

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
# Les jetons restent côté serveur (mémoire) : le cookie ne contient qu'un identifiant.
TOKENS: dict[str, str] = {}


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _username(token: str) -> str:
    """Nom affiché (lecture sans vérification : l'API valide la signature)."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
        return claims.get("preferred_username", "utilisateur")
    except (IndexError, ValueError):
        return "utilisateur"


def _token() -> str | None:
    return TOKENS.get(session.get("sid", ""))


def _api_get(path: str):
    """Appelle l'API. Retourne (données, erreur). Erreur 'auth' si jeton refusé."""
    token = _token()
    if not token:
        return None, "auth"
    try:
        r = requests.get(f"{API_URL}{path}", timeout=10,
                         headers={"Authorization": f"Bearer {token}"})
    except requests.RequestException:
        return None, "API injoignable (vérifiez API_URL et docker compose)."
    if r.status_code == 401:
        return None, "auth"
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        return None, f"Erreur {r.status_code} : {detail}"
    return r.json(), None


@app.context_processor
def inject_user():
    token = _token()
    return {"user": _username(token) if token else None}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/login")
def login():
    verifier = _b64url(secrets.token_bytes(48))
    state = secrets.token_urlsafe(16)
    session["verifier"], session["state"] = verifier, state
    params = {
        "client_id": CLIENT_ID,
        "response_type": "code",
        "scope": "openid profile",
        "redirect_uri": f"{APP_URL}/callback",
        "state": state,
        "code_challenge": _b64url(hashlib.sha256(verifier.encode()).digest()),
        "code_challenge_method": "S256",
    }
    return redirect(f"{AUTH_URL}?{urlencode(params)}")


@app.route("/callback")
def callback():
    if request.args.get("state") != session.pop("state", None):
        return render_template("error.html", message="État OAuth2 invalide."), 400
    code = request.args.get("code")
    if not code:
        return render_template("error.html", message="Connexion refusée."), 400
    try:
        r = requests.post(TOKEN_URL, timeout=10, data={
            "grant_type": "authorization_code",
            "client_id": CLIENT_ID,
            "code": code,
            "redirect_uri": f"{APP_URL}/callback",
            "code_verifier": session.pop("verifier", ""),
        })
    except requests.RequestException:
        return render_template("error.html", message="Keycloak injoignable."), 502
    if r.status_code != 200:
        return render_template("error.html", message="Échange du code refusé."), 400
    sid = uuid.uuid4().hex
    TOKENS[sid] = r.json()["access_token"]
    session["sid"] = sid
    return redirect(url_for("dashboard"))


@app.route("/logout")
def logout():
    TOKENS.pop(session.get("sid", ""), None)
    session.clear()
    params = {"client_id": CLIENT_ID, "post_logout_redirect_uri": f"{APP_URL}/"}
    return redirect(f"{LOGOUT_URL}?{urlencode(params)}")


@app.route("/dashboard")
def dashboard():
    data, err = _api_get("/reservoirs")
    if err == "auth":
        return redirect(url_for("login"))
    rows = []
    if data:
        for name in data["reservoirs"]:
            pred, perr = _api_get(f"/predictions/{quote(name, safe='')}/next-day")
            if perr == "auth":
                return redirect(url_for("login"))
            rows.append({"name": name, "pred": pred, "error": perr})
    return render_template("dashboard.html", rows=rows, error=err)


@app.route("/model")
def model():
    selected, err = _api_get("/models/selected")
    if err == "auth":
        return redirect(url_for("login"))
    explain, _ = _api_get("/models/explainability")
    features = (explain or {}).get("features", [])
    columns = list(features[0].keys()) if features and isinstance(features[0], dict) else []
    return render_template("model.html", selected=selected, error=err,
                           explain=explain, features=features, columns=columns)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
