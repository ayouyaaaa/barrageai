import json, base64, re, sys
from unittest import mock
sys.path.insert(0, ".")
import app as webapp

def jwt(name):
    b = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    return f"{b({'alg':'none'})}.{b({'preferred_username':name})}.sig"

class R:
    def __init__(s, code, data): s.status_code, s._d, s.text = code, data, json.dumps(data)
    def json(s): return s._d

def fake_get(url, **kw):
    assert kw["headers"]["Authorization"].startswith("Bearer ")
    if url.endswith("/reservoirs"): return R(200, {"reservoirs": ["Lalla Takerkoust", "Yacoub El Mansour"]})
    if "/predictions/" in url:
        return R(200, {"reservoir": "x", "forecast_date": "2026-11-01", "predicted_fill_rate_pct": 55.5,
                       "model": "persistence", "status": "experimental", "warnings": ["Historique court"]})
    if url.endswith("/models/selected"): return R(200, {"model":"persistence","status":"experimental","validation_mae_points":0.354,"warnings":[]})
    if url.endswith("/models/explainability"): return R(200, {"method":"permutation_importance","evaluation_split":"validation","interpretation":"x","features":[{"feature":"lag_1","importance":0.1}]})

c = webapp.app.test_client()
assert c.get("/").status_code == 200
assert c.get("/dashboard").status_code == 302            # pas connecté -> login
assert c.get("/callback?state=faux&code=1").status_code == 400
r = c.get("/login"); loc = r.headers["Location"]
assert "code_challenge_method=S256" in loc and "client_id=barrageai-web" in loc
state = re.search(r"state=([^&]+)", loc).group(1)
with mock.patch("requests.post", return_value=R(200, {"access_token": jwt("ahmed")})) as p:
    r = c.get(f"/callback?state={state}&code=abc")
    assert r.status_code == 302 and p.call_args.kwargs["data"]["code_verifier"]
with mock.patch("requests.get", side_effect=fake_get):
    html = c.get("/dashboard").get_data(as_text=True)
    assert "Lalla Takerkoust" in html and "55.5" in html and "ahmed" in html
    assert "lag_1" in c.get("/model").get_data(as_text=True)
with mock.patch("requests.get", return_value=R(401, {})):
    assert c.get("/dashboard").status_code == 302
assert "logout" in c.get("/logout").headers["Location"]
print("TOUS LES TESTS OK")
