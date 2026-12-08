# BarrageAI

Plateforme MLOps de prévision du taux de remplissage des barrages au Maroc à partir de Data.gov.ma.

## Phase 1 : socle (ce dépôt)

1. `cp .env.example .env` puis changer les mots de passe
2. `docker compose up -d --build`
3. Interfaces :
   - MLflow (Compose) : http://127.0.0.1:5001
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

## TP07 : orchestration avec Airflow

Le DAG `barrageai_training_pipeline` réutilise les modules existants pour
normaliser les fichiers présents dans `data/raw`, valider le CSV, entraîner la
baseline puis comparer les modèles. Il est déclenché manuellement afin de ne pas
télécharger ou remplacer les données sans contrôle.

```sh
docker compose up -d --build airflow
```

Ouvrez http://127.0.0.1:8081. Si vous ne connaissez pas le mot de passe du
compte `admin`, réinitialisez-le interactivement :

```sh
docker compose exec airflow airflow users reset-password --username admin
```

Saisissez le nouveau mot de passe dans le terminal, puis connectez-vous avec
l’identifiant `admin` et lancez
`barrageai_training_pipeline` depuis l’interface Airflow. Le DAG journalise les
runs de modèles dans le service MLflow de Compose. Le chargement PostgreSQL reste
séparé, car il modifie une base externe.

## TP08 : explicabilité des modèles (XAI)

La comparaison ajoute au rapport `reports/model_comparison.json` une importance
globale des variables du modèle retenu. Elle est calculée par permutation sur le
jeu de validation : une hausse de MAE après permutation indique que le modèle
s'appuie sur cette variable. Cette mesure décrit une association prédictive, pas
un lien de cause à effet; des variables corrélées peuvent se partager l'importance.

Après l'entraînement, l'API expose ce rapport. Une fois authentifié dans
Swagger (voir TP10), ouvrez `/models/explainability` dans l'API locale
(`http://127.0.0.1:8001/docs`) ou Compose (`http://127.0.0.1:8002/docs`). Pour
le régénérer :

```sh
docker compose exec -T airflow python -m src.modeling.compare_models
```

Redémarrez l'API après le réentraînement pour recharger le rapport.

## TP09 : conteneurs et Kubernetes

L'API en conteneur utilise le CSV normalisé, le rapport et les modèles présents
au moment de la construction. Après un nouvel entraînement, reconstruisez l'image.
Le port hôte `8002` évite le conflit avec l'API locale sur `8001`.

```sh
docker compose up -d --build api
```

Ouvrez http://127.0.0.1:8002/docs. Après TP10, l'explicabilité et les autres
routes métier s'utilisent depuis Swagger après authentification.
Avant la construction, assurez-vous que `data/processed/barrages_journaliers.csv`
et les artefacts de comparaison existent (par exemple après `dvc repro` et
`python -m src.modeling.compare_models`).

Pour un cluster local `kind`, construisez et chargez l'image avant d'appliquer
les manifestes :

```sh
docker compose build api
kind load docker-image barrageai-api:local
kubectl apply -f k8s/api.yaml
kubectl port-forward service/barrageai-api 8003:8001
```

Puis ouvrez http://127.0.0.1:8003/docs. Pour un autre cluster, publiez l'image
dans un registre accessible et mettez à jour `image` dans `k8s/api.yaml`.
Après TP10, remplacez aussi les valeurs d'exemple `KEYCLOAK_ISSUER` et
`KEYCLOAK_JWKS_URL` dans ce manifeste par les URL de votre fournisseur Keycloak.

## TP10 : sécurité OAuth2 avec Keycloak

Les routes `/reservoirs`, `/models/selected`, `/models/explainability` et
`/predictions/...` exigent un jeton d'accès Keycloak. L'API en valide la
signature RS256, l'expiration, l'émetteur et l'audience. `/health` reste public
pour les sondes de disponibilité. Swagger utilise Authorization Code avec PKCE ;
aucun mot de passe utilisateur n'est enregistré par l'API.

Ajoutez un mot de passe administrateur fort à votre fichier `.env` local (ne le
commitez pas et ne le partagez pas). Les variables `KEYCLOAK_ADMIN` et
`KEYCLOAK_ADMIN_PASSWORD` sont illustrées dans `.env.example`. Démarrez
Keycloak :

```sh
docker compose up -d keycloak
```

Ouvrez `http://127.0.0.1:8082/admin`, connectez-vous avec les identifiants
administrateur définis localement, sélectionnez le realm `barrageai`, puis
créez un utilisateur et définissez-lui un mot de passe. Ensuite, reconstruisez
et démarrez l'API :

```sh
docker compose up -d --build api
```

Ouvrez `http://127.0.0.1:8002/docs`, cliquez sur **Authorize** et connectez-vous
avec l'utilisateur Keycloak. Pour une API démarrée localement avec Uvicorn,
ouvrez `http://127.0.0.1:8001/docs`. Les ports 8001 (API locale), 8002 (Compose)
et 8003 (Kubernetes via port-forward) sont autorisés pour Swagger.

Pour un déploiement Kubernetes, configurez un Keycloak joignable par le cluster
et adaptez `KEYCLOAK_ISSUER` et `KEYCLOAK_JWKS_URL` dans `k8s/api.yaml`; le
nom DNS `keycloak` de Compose n'est pas accessible depuis un cluster distinct.

## Prochaines phases
- TP11 : applications web et mobile
- CI/CD et monitoring (Evidently, Prometheus, Grafana)
