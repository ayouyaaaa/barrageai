# BarrageAI

Plateforme MLOps de prévision du taux de remplissage des barrages au Maroc à partir de Data.gov.ma.

## Phase 1 : socle (ce dépôt)

1. `cp .env.example .env` puis changer les mots de passe
2. `docker compose up -d --build`
3. Interfaces :
   - MLflow : http://localhost:5000
   - MinIO : http://localhost:9001
   - PostgreSQL : localhost:5432 (base `barrageai`)
4. Créer et activer un environnement Python, puis installer les dépendances :
   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```
5. `python src/ingestion/fetch_ckan.py search` pour trouver les datasets
6. Remplacer `IDENTIFIANT_COPIE_DE_SEARCH` par l’identifiant affiché, puis lancer
   `python src/ingestion/fetch_ckan.py download IDENTIFIANT_COPIE_DE_SEARCH`
7. `python -m src.ingestion.normalize_ckan` pour convertir les classeurs CKAN en
   `data/processed/barrages_journaliers.csv`
8. `python -m src.ingestion.validate_dataset` pour vérifier la qualité et produire
   `data/processed/quality_report.json`
9. `python -m src.ingestion.load_postgres` pour charger les barrages et les mesures
   dans PostgreSQL (après démarrage du service avec `docker compose up -d postgres`)
10. `python -m src.modeling.train_baseline` pour comparer des moyennes mobiles sur
    un horizon d'un jour et produire les métriques et prévisions de référence
11. `python -m src.modeling.compare_models` pour entraîner et journaliser dans
    MLflow la persistance, Ridge, Random Forest et FLAML AutoML sur le même
    découpage chronologique

Le CSV normalisé contient une ligne par barrage et par jour, avec la date, la
capacité, la réserve et le taux de remplissage.
Le modèle de référence reste expérimental tant qu'il n'y a pas au moins une année
de taux de remplissage historiques.

## Versionnement des données et pipeline DVC

Le dépôt utilise Git pour le code et DVC pour les classeurs bruts. Le pipeline DVC
rejoue la normalisation puis le contrôle qualité lorsque leurs dépendances changent.
Le rapport JSON reste lisible et suivi comme métrique Git.

```sh
source .venv/bin/activate
git init -b main
dvc init
dvc remote add -d local ../barrageai-dvc-storage
dvc add data/raw
dvc repro
dvc metrics show
dvc push
```

Le pipeline comprend la normalisation, le contrôle qualité, le modèle de référence
et l'entraînement comparatif. Ridge, Random Forest, FLAML AutoML et la persistance
sont évalués sur les mêmes périodes; le meilleur est identifié sur la validation,
sans sélectionner le modèle à partir du jeu de test. Pour comparer les runs dans
MLflow, cochez les modèles souhaités dans l'expérience « BarrageAI - taux de
remplissage » puis cliquez sur « Compare ». Les résultats restent expérimentaux
tant que l'historique ne couvre pas au moins une année.
Chaque exécution journalise ses paramètres, métriques et artefacts dans MLflow,
par défaut dans `mlflow.db` et `mlartifacts/`. Pour consulter les résultats, lancez
`mlflow ui --backend-store-uri sqlite:///mlflow.db` dans un autre terminal, puis
ouvrez http://localhost:5000. `MLFLOW_TRACKING_URI` dans `.env` peut pointer vers
le serveur MLflow Compose lorsque celui-ci est disponible.

Le stockage local ci-dessus convient au TP et au développement. Il peut être
remplacé par un stockage S3/MinIO quand le service MinIO sera disponible. Le chargement
PostgreSQL reste une étape séparée, car il modifie une base externe et ne doit pas
être rejoué comme une sortie cacheable du pipeline DVC.

## API locale de prédiction (TP06)

Après un clone, générez le CSV normalisé puis les modèles et leurs artefacts :

```sh
source .venv/bin/activate
python -m src.ingestion.normalize_ckan
python -m src.modeling.compare_models
```

Puis démarrez l'API sur la machine locale :

```sh
uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```

La documentation interactive est disponible sur http://127.0.0.1:8001/docs.
`GET /reservoirs` liste les barrages; `GET /predictions/{barrage}/next-day`
renvoie la prévision du modèle retenu sur la validation. Le service charge les
données et artefacts au premier appel; redémarrez-le après un nouvel entraînement
ou une mise à jour des données. Cette API de démonstration n'est pas protégée par
OAuth2 et doit rester locale jusqu'à la réalisation du TP10.

## Prochaines phases
- TP07 : automatisation du workflow (Airflow)
- TP08 : explicabilité (XAI)
- TP09 : conteneurs et Kubernetes
- TP10 : sécurisation de l'API avec OAuth2/Keycloak
- TP11 : applications web et mobile
- CI/CD et monitoring (Evidently, Prometheus, Grafana)
