# Rapport de projet — Movie Title Search (Flask + MongoDB)

Résumé
------
Ce document présente le projet « Movie Title Search » de cour SDD1003 présenté par le professeur Usef Faghihi , 
c'est une application Flask permettant de rechercher et d'analyser des films stockés dans MongoDB (avec Atlas). Le projet inclut :
- une API REST simple pour rechercher, créer, lire, mettre à jour et supprimer des documents films ;
- un service de recherche vectorielle basé sur des embeddings (sentence-transformers) et des pipelines MongoDB Atlas Search ;
- un petit pipeline d'analyse ML (classification, régression et clustering) utilisant scikit-learn et xgboost .

Ce rapport décrit l'architecture, les composants principaux, les méthodes clés et fournit des instructions d'installation et d'exécution.

Structure du dépôt
------------------
- `app.py` : application Flask et définition des endpoints.
- `service.py` : fonctions CRUD pour interagir avec une `pymongo.Collection`.
- `connect_check.py` : script CLI pour tester la connexion à MongoDB.
- `requirements.txt` : dépendances Python requises (voir section Installation).
- `advanced/` : modules optionnels pour fonctionnalités avancées (embeddings, ML, utilitaires) :
  - `mongo_client.py` : gestion centralisée du `MongoClient`, construction flexible de `MONGO_URI`.
  - `vector_service.py` : calcul d'embeddings via `sentence-transformers` et recherche vectorielle via Atlas Search.
  - `ml_application.py` : helpers pour préparer et sauvegarder résultats de recherche vectorielle en vue d'analyse.
  - `ml_pipeline.py` : pipeline ML (préparation des features, classification, régression, clustering, génération de plots).
  - `analyse_stats.py` : fonctions d'analyse statistique (EDF, CDF, plots) utilisables par l'API.
  - `cleanup.py` : script utilitaire pour normaliser et nettoyer une collection de films.
- `templates/index.html` : interface web (UI) avec auto-complétion et modal d'administration.
- `advanced/ml_outputs/` : sorties générées par le pipeline ML (images, fichiers JSON).

Contexte et objectifs
---------------------
Objectif pédagogique : fournir une application complète qui illustre la combinaison de :
- gestion d'une base MongoDB et conception d'APIs REST ;
- recherche textuelle (regex / multi-champs) et auto-complétion ;
- intégration d'une recherche vectorielle via embeddings et Atlas Search ;
- analyses ML/ statistiques sur les résultats (classification, régression, clustering et visualisations).

Installation
------------
1. Créer un environnement virtuel Python (fortement recommandé) :

   python -m venv .venv
   .\.venv\Scripts\activate

2. Installer les dépendances :

   python -m pip install -r requirements.txt

Remarques :
- Les modules pour les embeddings (`sentence-transformers`) nécessitent généralement `torch` (CPU ou GPU) et parfois `transformers` et `sentencepiece`. 
Ces packages sont optionnels si vous n'utilisez pas la recherche vectorielle.
- `dnspython` est requis pour les URIs `mongodb+srv`.

Configuration
-------------
Créez un fichier `.env` à la racine (non committé) avec les variables utiles :

- MONGO_URI : URI complet (optionnel si vous préférez BUILD via `DB_PASSWORD`)
- DB_PASSWORD, DB_USER, DB_HOST : composantes pour construire l'URI si `MONGO_URI` absent
- DB_NAME : nom de la base (défaut `Movies`)
- COLLECTION_NAME : nom de la collection à utiliser (optionnel)
- EMBEDDING_FIELD : nom du champ d'embedding (défaut `embedding`)

Exemple minimal `.env` :

DB_PASSWORD=changeme
DB_NAME=Movies
COLLECTION_NAME=movies

Utilisation basique
-------------------
1. Lancer l'application Flask (mode développement) :

   set FLASK_APP=app.py; flask run

2. Tester la connexion à MongoDB :

   python connect_check.py

3. Accéder à l'interface :

   Ouvrir `http://127.0.0.1:5000/` dans un navigateur.

API — Endpoints principaux
--------------------------
- GET / : page web principale.
- GET /api/health : état de la connexion MongoDB (URI masqué, collection détectée).
- GET /api/collections : liste des collections et comptes de documents (diagnostic).
- GET /api/sample : échantillon de 5 documents.
- GET /api/movie?title=... : recherche textuelle par titre (regex + mots séparés). Réponse : {ok, found, movie}.
- GET /api/autocomplete?q=... : suggestions (préfixe) jusqu'à 10 titres.
- CRUD sur `/api/movie` (POST, GET, PUT, DELETE) — délégué à `service.py`.
- GET /api/vector_search?q=...&k=... : recherche vectorielle (si `advanced.vector_service` disponible).
- POST /api/analyze_movies : lance le pipeline ML sur une liste de films fournie.
- GET /api/analyze_vector_search?q=... : exécute la recherche vectorielle puis le pipeline ML sur les résultats.
- GET /api/ml_outputs : liste fichiers générés par le ML pipeline.
- GET /ml_outputs/<filename> : sert un fichier généré (image, JSON).
- Endpoints supplémentaires : diagnostics Atlas Search, index recommendation, sanity checks pour embeddings.

Description Globale des Composants Clés
--------------------------------------------
1) Recherche par titre (app.py → 'get_movie')
- Entrée : paramètre query title (string).
- Procédé :
   - Nettoyage du texte (collapse des espaces), génération d’une regex sur l’ensemble du titre.
   - Recherche en deux passes :
     - Pass 1 : recherche full regex ({ $regex: <escaped title>, $options: 'i' }) sur plusieurs champs candidats (title, Title, name, movie_title, plot, description, titre, title_fr).
     - Pass 2 (si la première n’a rien donné) : split en mots et construction d’une clause $and où chaque mot doit apparaître dans au moins un des champs candidats.
   - Si une collection par défaut est connue, la recherche s’effectue d’abord dessus ; sinon, l’API parcourt les collections non-système de la DB.
- Sortie : JSON contenant le document (avec _id converti en string) ou indication found: False.
- Points d’attention : la recherche textuelle n’utilise pas d’index full-text par défaut ; pour de meilleurs résultats et performances, configurer des index textuels ou Atlas Search.

2) Service vectoriel (advanced/vector_service.py → search_similar)
- Entrée : query (str) et top_k (int).
- Procédé :
  - Vérifie la disponibilité d’Atlas Search sur la collection via des pipelines de probe.
  - Calcule l’embedding du texte via sentence-transformers (méthode _compute_embedding).
  - Construit plusieurs variantes de pipeline MongoDB (différents opérateurs $vectorSearch, $search.vector, knnBeta) pour gérer les différentes versions d’Atlas Search.
  - Exécute les pipelines séquentiellement et retourne le premier résultat non vide.
- Sortie : liste d’objets {doc: <document>, score: <score>}.
- Dépendances clés : sentence-transformers (et backend torch), pymongo.

3)Pipeline ML (advanced/ml_pipeline.py)
- Objectif : fournir des analyses simples sur un DataFrame dérivé des résultats vectoriels (classification de type, régression de release_year, clustering sur listed_in).
- Étapes principales :
   - Chargement du JSON dataFrame_ML.json (généré via advanced.ml_application).
   - Préparation des features (preprocess → normalisation des champs texte, encodage des labels (LabelEncoder), vectorisation de listed_in via CountVectorizer, standardisation des variables numériques).
   - Classification (RandomForest) via run_classification_rf.
   - Régression (XGBoost si installé, sinon RandomForestRegressor) via run_regression_xgb.
   - Clustering sur les tokens listed_in via KMeans, choix de k par méthode de l’elbow.
   - Génération de plots (Elbow, clusters PCA, régression) dans advanced/ml_outputs.

Description détaillée des méthodes principales
--------------------------------------------

1) create_movie (fichier `service.py`)
- Paramètres : `coll` (pymongo.Collection), `data` (dict) — le document à insérer.
- Fonctionnement :
  - Appelle `coll.insert_one(data)` pour insérer le document.
  - Récupère ensuite le document inséré via `doc = coll.find_one({'_id': res.inserted_id})` afin de renvoyer la version complète (avec _id et éventuelles valeurs par défaut ajoutées par la DB).
  - Retourne un dict `{ 'ok': True, 'movie': <doc_serializable> }` ou `{ 'ok': False, 'error': msg }` en cas d'exception.
- Remarques : l'utilisation de `find_one` après l'insert garantit que le document retourné correspond exactement à ce qui est stocké (y compris le champ `_id`).
   
- <img src="photo_rapport/f1.1.png" alt="aperçu" width="400" align="center">

2) read_movie_by_id (fichier `service.py`)
- Paramètres : `coll` (pymongo.Collection), `id_str` (str) — l'identifiant _id sous forme de chaîne hexadécimale.
- Fonctionnement :
  - Tente de convertir `id_str` en `bson.ObjectId`; si la conversion échoue, renvoie une erreur `ID invalide`.
  - Exécute `coll.find_one({'_id': oid})` pour récupérer le document.
  - Si le document est absent, renvoie `{ 'ok': True, 'found': False, 'movie': None }`, sinon renvoie le document sérialisé `{ 'ok': True, 'found': True, 'movie': <doc> }`.
- Remarque : le champ `_id` est converti en chaîne dans la réponse pour permettre la sérialisation JSON.
- <img src="photo_rapport/f5.png" alt="aperçu" width="400" align="center">

3) update_movie (fichier `service.py`)
- Paramètres : `coll` (pymongo.Collection), `id_str` (str), `updates` (dict) — les champs à modifier.
- Fonctionnement :
  - Convertit `id_str` en `ObjectId` ; si invalide, renvoie une erreur.
  - Utilise `coll.find_one_and_update({'_id': oid}, {'$set': updates}, return_document=ReturnDocument.AFTER)` pour appliquer les changements et récupérer le document après mise à jour.
  - Si aucun document n'est trouvé, renvoie `{ 'ok': True, 'found': False, 'movie': None }`.
  - En cas de succès, renvoie `{ 'ok': True, 'found': True, 'movie': <updated_doc> }`.
- Remarque : `find_one_and_update` est atomique côté document et renvoie l'état final document après `$set`. 
- <img src="photo_rapport/f2.png" alt="aperçu" width="400" align="center">

4) update_field (fichier `service.py`)
- Paramètres : `coll` (pymongo.Collection), `id_str` (str), `field` (str), `value` (Any).
- Fonctionnement :
  - Petite commodité qui appelle internalement `update_movie(coll, id_str, { field: value })`.
  - Utile pour mettre à jour un seul champ sans construire manuellement le dict d'updates.
- Différence avec `update_movie` : `update_field` est une wrapper / raccourci pour mettre à jour un seul champ ; `update_movie` accepte un dict complet d'attributs à modifier.

5) delete_movie (fichier `service.py`)
- Paramètres : `coll` (pymongo.Collection), `id_str` (str).
- Fonctionnement :
  - Convertit `id_str` en `ObjectId` ; si invalide renvoie une erreur.
  - Appelle `coll.find_one_and_delete({'_id': oid})` pour supprimer et récupérer le document supprimé.
  - Si aucun document trouvé, renvoie `{ 'ok': True, 'found': False }`, sinon renvoie `{ 'ok': True, 'found': True, 'movie': <doc> }`.
- Remarque : la suppression renvoie le document supprimé pour fournir un feedback utile (utile en UI pour annuler ou confirmer).
- <img src="photo_rapport/f3.png" alt="aperçu" width="400" align="center">

6) list_movies (fichier `service.py`)
- Paramètres : `coll` (pymongo.Collection), `limit` (int, default 10), `projection` (dict optional).
- Fonctionnement :
  - Exécute `coll.find({}, proj).limit(limit)` où `proj` est une projection par défaut ou fournie.
  - Transforme chaque document via `_doc_to_dict` (conversion `_id` → str) et renvoie `{ 'ok': True, 'movies': [ ... ] }`.
- Remarque : projection par défaut inclut champs utiles pour l'affichage (`title`, `Title`, `name`, `year`, `director`, `type`, `duration`).
- <img src="photo_rapport/f4.png" alt="aperçu" width="400" align="center">

7) `cleanup.py` — description globale et fonctions spécifiques
- Description globale : script utilitaire pour normaliser et nettoyer la collection de films. Il parcourt la collection, identifie documents à supprimer (p.ex. description vide) ou à normaliser (trim, conversion d'années, normalisation des genres), et peut produire un backup des candidats avant application.
- Méthode `has_empty_description(doc)` :
  - Parcourt les champs `description` et `plot` : si aucun des champs n'est présent ou si les valeurs sont vides/whitespace, la fonction considère que la description est vide et retourne True.
  - Utilisée pour marquer les documents candidats à suppression.
- Méthode `has_missing_genres(doc)` :
  - Vérifie les champs `genres`, `listed_in`, `genre` : si aucune valeur raisonnable n'est trouvée (listes vides, chaînes vides ou absentes), retourne True.
  - Utilisée pour identifier documents mal catégorisés ou pauvres en métadonnées.

8) `generate_embeddings.py` — description globale et méthodes clés
- Description globale : script CLI pour calculer et attacher des embeddings aux documents MongoDB en utilisant `sentence-transformers`. Flux : lecture des documents → nettoyage texte → calcul d'embeddings en batch → préparation d'un DataFrame → (optionnel) mise à jour en base.
- Méthode `compute_embeddings(texts, model_name='all-MiniLM-L6-v2', batch_size=64)` :
  - Paramètres : `texts` (list de str), `model_name` (str), `batch_size` (int).
  - Fonctionnement : charge un `SentenceTransformer(model_name)` et appelle `model.encode(...)` en batch. Retourne un numpy.ndarray d'embeddings.
- Méthode `build_dataframe(id_desc_docs, embeddings)` :
  - Paramètres : `id_desc_docs` (liste de tuples (id, description, doc)), `embeddings` (ndarray).
  - Fonctionnement : construit un DataFrame pandas contenant `_id`, `description`, `document` et attache une colonne `embedding` (liste python) si disponible ; retourne `(df, dim)` où `dim` est la dimension détectée des vecteurs.
- Méthode `update_embeddings_in_mongo(coll, id_embedding_pairs, embedding_field='embedding', chunk_size=500)` :
  - Paramètres : `coll`, `id_embedding_pairs` (liste de tuples (_id, embedding)), `embedding_field`, `chunk_size`.
  - Fonctionnement : prépare des opérations `UpdateOne` en bulk et exécute `bulk_write` par chunks pour mettre à jour le champ d'embedding dans MongoDB ; retourne un résumé des modifications.

9) `vector_service.py` 
- Description globale :
  - Fournit l'intégration entre embeddings (sentence-transformers) et MongoDB Atlas Search. Le module gère le chargement du modèle d'embeddings (singleton) 
  - la détection du support Atlas Search et l'exécution de pipelines alternatifs pour retrouver les documents les plus proches.

- Méthode `search_similar(query: str, top_k: int = 10, model_name: str = 'all-MiniLM-L6-v2')` — paramètres et sections :
  - Paramètres :
    - `query` : chaîne de recherche à transformer en embedding.
    - `top_k` : nombre de résultats souhaités.
    - `model_name` : nom du modèle sentence-transformers.
  - Étapes principales internes :
    1. Initialisation des diagnostics (attributs `_last_pipeline`, `_last_atlas_error`, `_variant_used`, `_backend`).
    2. Vérification de la présence d'une collection via `get_collection()` ; si absente, `_backend='no_collection'` et retourne `[]`.
    3. Vérification de la disponibilité d'Atlas Search : `_check_atlas_search_availability(coll)` exécute plusieurs pipelines de probe (divers formats de `$vectorSearch`, `$search.vector`, etc.) pour déterminer si l'opérateur est supporté et quelle variante attend un certain format de `queryVector`.
    4. Calcul de l'embedding via `_compute_embedding(query, model_name)` — utilise le singleton SentenceTransformer ; en cas d'échec, `_backend='embedding_error'` et retourne `[]`.
    5. Préparation de plusieurs pipelines candidats (liste `pipelines`) :
       - Var. A/B : `$vectorSearch` au top-level (raw list ou wrapper `{'values': ...}`),
       - Var. C/D : `$search` avec `vectorSearch` ou `vector` sous différentes formes,
       - Var. E : `knnBeta` fallback.
    6. Exécution séquentielle des pipelines sur la collection via `coll.aggregate(pipeline)` ; au premier résultat non vide, le module formate la sortie en liste d'objets `{'doc': <document>, 'score': <score>}` et retourne ces résultats en renseignant `_variant_used` et `_backend='atlas'`.
    7. Si tous les pipelines échouent, `_backend='atlas_failed'` et retourne `[]`.
  - Valeurs retournées : liste de dicts `{'doc': <document>, 'score': <score>}` ; diagnostics internes accessibles via attributs du callable (ex. `search_similar._last_atlas_error`, `search_similar._variant_used`).
- <img src="photo_rapport/f6.1.png" alt="aperçu" width="400" align="center">

10) `ml_application.py` — description brève
- Rôle : petites fonctions utilitaires pour convertir/normaliser les résultats de recherche vectorielle en documents exploitables par le pipeline ML :
  - `get_vector_movies(query, k)` : appelle `vector_service.search_similar`, normalise `_id` en string et renvoie une liste de documents prêts pour analyse.
  - `save_movies_to_output(movies, filename)` : sauvegarde les résultats de recherche vectorielle (JSON) dans `advanced/ml_outputs` (ex: `copy_search.json`).
  - `build_dataframe_from_copy_search()` : lit `copy_search.json`, tente d'enrichir depuis la DB si `_id` présent, retire les champs `embedding` pour alléger le DataFrame, et écrit `dataFrame_ML.json` utilisé par `ml_pipeline`.


11) `ml_pipeline.py` — description globale et méthodes essentielles
- Description globale : pipeline d'analyse (chargement du DataFrame JSON, préparation des features, exécution des étapes ML et génération de plots). Sorties écrites dans `advanced/ml_outputs/`.
- Méthodes essentielles :
  - ` _load_dataframe(path=None)` : charge `dataFrame_ML.json` et retourne un pandas.DataFrame.
  - `prepare_features(df)` : normalise les champs texte, encode les labels (`LabelEncoder`), vectorise `listed_in` (`CountVectorizer`), standardise les features numériques et retourne un dict contenant `X_num_scaled`, `X_listed`, `vect_listed`, `y_class` et encodeurs.
  - `split_for_classification(...)`, `split_for_regression(...)` : créent des splits train/test avec `train_test_split`.
  - `run_classification_rf(...)` : exécute une RandomForestClassifier, retourne métriques (accuracy, classification_report) et placeholder pour plot.
  - `run_regression_xgb(...)` : exécute XGBRegressor si disponible (sinon RandomForestRegressor), calcule MSE, R2, MAE et sauvegarde un plot actual vs predicted.
  - `run_clustering_listed_in(df, vect, X_listed)` : calcule l'elbow, exécute KMeans, sauvegarde `elbow_inertia.png` et `clusters_pca.png`.
  - `analyze_from_dataframe(path=None)` : point d'entrée qui enchaîne préparation, classification, regression, clustering et assemble un résumé (summary) avec métriques et chemins vers plots.
- <img src="photo_rapport/f6.2.png" alt="aperçu" width="400" align="center">
- <img src="photo_rapport/f6.3.png" alt="aperçu" width="400" align="center">
- <img src="photo_rapport/f6.4.png" alt="aperçu" width="400" align="center">
- <img src="photo_rapport/f6.5.png" alt="aperçu" width="400" align="center">

- Intérprétation des résultats :
  - Pas de clusters compacts visibles – les points sont dispersés sans regroupements évidents. Cela indique que les données n'ont pas une structure de clustering forte en 2D.
    elle montre que les données sont linéairement séparables le long de PC1, mais pas clusterisées naturellement
  - Régression (MSE=0.501, R²=0.499, MAE=0.501) :
    - MSE (Mean Squared Error) = 0.501 : Mesure l'erreur quadratique moyenne. Une valeur basse comme 0.501 indique des erreurs relativement petites ,
      cela correspond à une erreur moyenne d'environ ±0.7 an , ce qui est acceptable pour une prédiction d'année.
    - R² = 0.499 : Indique que le modèle explique environ 49.9% de la variance dans les années de sortie.
      Cela suggère que le modèle capture une partie significative des tendances, mais il y a encore une variabilité importante non expliquée.
    - MAE (Mean Absolute Error) = 0.501 : Erreur absolue moyenne, similaire au MSE mais sans pondération quadratique. ≈0.5 an d'erreur moyenne, 
      cohérent avec le graphique où les points sont proches de la ligne rouge, mais avec une légère dispersion.
  - Clustering :k=9 : Choix de 9 clusters pour 10 échantillons, ce qui est excessif (presque un cluster par point). En logique ML, k devrait refléter la structure naturelle des données
    Elbow Method (Inertia vs k) : L'inertie diminue rapidement de k=1 à k=3-4, puis se stabilise (courbe en "coude") 
  - conclusions : Les résultats suggèrent que les données n'ont pas de structure de clustering forte et que la régression capture une partie des tendances temporelles, 
    mais avec des erreurs modérées. Pour améliorer, il faudrait plus de données, des features supplémentaires, et potentiellement des modèles plus sophistiqués.


12) `analyse_stats.py` — description détaillée et rôle des méthodes
- Description globale : utilitaires pour l'analyse statistique d'une variable numérique extraite des documents MongoDB ; génère EDF empirique et CDF théorique (par défaut normale), avec support/fallback si `scipy` absent.
- Méthodes clés :
  - `fetch_collection_values(field: str, collection=None, limit: Optional[int] = None) -> List[float]` :
    - Récupère les valeurs numériques du champ `field` depuis :
      - soit la collection fournie (`collection`),
      - soit l'ensemble de la DB via `get_db()` (itère sur toutes les collections non-système),
      - soit enfin via `get_collection()` en fallback.
    - Filtre, convertit en float et ignore NaN/Inf. Possibilité de limiter le nombre de documents lus via `limit`.
    - Lance RuntimeError si la DB/collection est inaccessible.
  - `compute_edf(values: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]` :
    - Calcule l'EDF empirique : trie les valeurs, calcule les fréquences cumulées et renvoie les points uniques `x` et `edf(x)`.
    - Lève `ValueError` si l'entrée est vide.
  - `plot_edf_and_theoretical(values: Sequence[float], field_name: str = 'variable', dist: str = 'normal', dist_params: Optional[Dict] = None, fit_dist: bool = True, figsize: Tuple[int, int] = (8,5), return_png: bool = True) -> Union[bytes, Figure]` :
    - Trace l'EDF empirique (step plot) et la CDF théorique choisie (par défaut normale). Si `scipy.stats` est disponible, utilise `stats.norm` et autres distributions ; sinon, calcule la normale via l'erf comme fallback.
    - Si `return_png=true`, renvoie les bytes PNG pouvant être directement renvoyés dans une route Flask (Content-Type: image/png).
- <img src="photo_rapport/f7.png" alt="aperçu" width="400" align="center"> 

- Intérprétation des résultats :
  - Courbe (EDF) : Plate et basse jusqu'à ~1980 (très peu de films anciens), monte lentement de 1980 à 2000 (augmentation modérée),
    puis steeply après 2000 (explosion des releases)
  - Courbe (CDF Normale) : Sigmoïde centrée sur 2014, mais elle surestime les probabilités pour les années moyennes (1980-2000)
  - ~50% des films ont une année de sortie inférieure ou égale à ~2015 : C'est la médiane empirique (EDF=~0.5 autour de 2015), 
    légèrement au-dessus de la moyenne normale (2014).
  - ~80% des films ont une année de sortie inférieure ou égale à ~2018 : L'EDF atteint ~0.8 vers 2018, avec une montée raide indiquant une concentration massive . 
    La CDF prédit ~0.7 à 2018 (mismatch modéré), illustrant que le modèle normal sous-estime la vitesse d'accumulation récente.
  - ~99% des films ont une année de sortie inférieure ou égale à ~2020 : L'EDF approche 1 rapidement après 2019, indiquant presque tous les films sortis avant 2020. 
    La CDF, plus étalée, n'atteint 0.99 qu'après 2030, soulignant que les données sont tronquées et plus compactes que le modèle normal.