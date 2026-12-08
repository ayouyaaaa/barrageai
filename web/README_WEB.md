# Application web BarrageAI (Flask + OAuth2)

## 1. Créer le client Keycloak (une seule fois)
Le realm n'est importé qu'au premier démarrage : modifier `realm-export.json` ne suffit pas.
Choisissez UNE option :

**A. Console admin (le plus rapide)**
1. http://127.0.0.1:8082/admin -> realm `barrageai` -> Clients -> Create client
2. Client ID : `barrageai-web`, Client authentication : OFF, Standard flow : ON
3. Valid redirect URIs : `http://127.0.0.1:8000/callback`
   Valid post logout redirect URIs : `http://127.0.0.1:8000/`
   Web origins : `http://127.0.0.1:8000`
4. Advanced -> Proof Key for Code Exchange : `S256`
5. Client scopes -> `barrageai-web-dedicated` -> Add mapper -> By configuration -> Audience
   Included client audience : `barrageai-api`, Add to access token : ON

**B. Import** : Clients -> Import client -> `keycloak-client-barrageai-web.json`

## 2. Lancer
```sh
docker compose up -d --build        # API sur http://127.0.0.1:8002
pip install -r web/requirements.txt
python web/app.py                   # http://127.0.0.1:8000
```
Connectez-vous avec l'utilisateur créé dans Keycloak.

## Variables (optionnelles)
`KEYCLOAK_ISSUER`, `API_URL` (défaut http://127.0.0.1:8002), `APP_URL`, `FLASK_SECRET_KEY`.

## Limites connues (à dire à l'oral)
- Jetons gardés en mémoire côté serveur : démo mono-processus.
- Jeton court (5 min par défaut) : au refus de l'API, l'utilisateur est renvoyé vers la connexion.
