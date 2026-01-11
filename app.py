from flask import Flask, render_template, jsonify, request, send_from_directory, Response
from bson import json_util
import os
from dotenv import load_dotenv
from urllib.parse import quote_plus
from pymongo.collation import Collation
import re
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Optional

# Charger .env depuis le dossier du projet (même dossier que app.py) pour être sûr
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, '.env'))

# Logger simple
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger(__name__)

app = Flask(__name__, template_folder='templates')

# utilitaire flexible pour lire plusieurs variantes de noms d'env
def _getenv_flexible(*names, default=None):
    for n in names:
        v = os.environ.get(n)
        if v is not None:
            return v
    return default

# Utilitaire pour masquer l'URI dans les logs / réponses
def _mask_uri(uri: str) -> str:
    try:
        if uri and '://' in uri and '@' in uri:
            pre, rest = uri.split('://', 1)
            userinfo, host = rest.rsplit('@', 1)
            return f"{pre}://***:***@{host}"
    except Exception:
        pass
    return (uri[:80] + ('...' if uri and len(uri) > 80 else '')) if uri else None

# --- Construire/obtenir MONGO_URI with flexible env names ---
MONGO_URI = _getenv_flexible('MONGO_URI', 'MONGO_URI_ATLAS')
if not MONGO_URI:
    db_password = _getenv_flexible('DB_PASSWORD', 'Db_Password', 'db_password')
    if db_password:
        db_user = _getenv_flexible('DB_USER', 'DBUSER', default='lokmenabid_db_user')
        db_host = _getenv_flexible('DB_HOST', 'DB_HOSTNAME', 'DBHOST', default='sdd1003intra.6grx2jt.mongodb.net')
        enc = quote_plus(db_password)
        MONGO_URI = f"mongodb+srv://{db_user}:{enc}@{db_host}/?appName=Sdd1003Intra"
    else:
        MONGO_URI = _getenv_flexible('FALLBACK_MONGO', 'LOCAL_MONGO', default='mongodb://localhost:27017')

# Nom de la base et de la collection (avec tolérance de casse)
DB_NAME = _getenv_flexible('DB_NAME', 'DB_Name', 'Db_Name', 'db_name', default='Movies')
COLLECTION_NAME = _getenv_flexible('COLLECTION_NAME', 'Collection_Name', 'collection_name')

# Variables de connexion
client = None
_db = None
collection = None
_connected = False
_last_error = None
DETECTED_COLLECTION = None
DEFAULT_COLLATION = None

# Tenter la connexion - log clair au démarrage
try:
    # utiliser le client centralisé depuis advanced.mongo_client
    from advanced.mongo_client import get_client, get_collection, MONGO_URI as MC_URI, DB_NAME as MC_DB_NAME
    log.info('Trying to connect to MongoDB (masked URI=%s)', _mask_uri(MC_URI))
    client = get_client()
    # check ping
    client.admin.command('ping')
    _db = client.get_database(MC_DB_NAME)
    collection = get_collection()
    if collection is not None:
        DETECTED_COLLECTION = collection.name
    # créer une collation française pour ignorer les diacritiques lors des recherches
    try:
        DEFAULT_COLLATION = Collation(locale='fr', strength=1)
    except Exception:
        DEFAULT_COLLATION = None
    _connected = True
    log.info('MongoDB connection established; detected_collection=%s', DETECTED_COLLECTION)
except Exception as e:
    _last_error = str(e)
    log.error('Could not connect to MongoDB (masked URI=%s): %s', _mask_uri(MC_URI if 'MC_URI' in locals() else MONGO_URI), _last_error)
    client = None
    _db = None
    collection = None

# Routes
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/health')
def health():
    """Retourne l'état de la connexion MongoDB et les infos utiles (URI masqué, DB, collection détectée)."""
    return jsonify({
        'connected': _connected,
        'mongo_uri_masked': _mask_uri(MONGO_URI),
        'db_name': DB_NAME,
        'detected_collection': DETECTED_COLLECTION,
        'last_error': _last_error,
    })


@app.route('/api/collections')
def list_collections():
    """Liste les collections et le nombre de documents (diagnostic)."""
    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500
    try:
        cols = _db.list_collection_names()
        counts = {c: _db.get_collection(c).count_documents({}) for c in cols}
        return jsonify({'ok': True, 'collections': cols, 'counts': counts})
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500


@app.route('/api/sample')
def sample():
    """Renvoie quelques documents d'exemple depuis la collection (si disponible)."""
    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500
    if collection is None:
        return jsonify({'ok': False, 'error': f'Collection "{COLLECTION_NAME}" introuvable dans DB "{DB_NAME}"'}), 404
    docs = []
    for d in collection.find().limit(5):
        doc = {k: (str(v) if k == '_id' else v) for k, v in d.items()}
        docs.append(doc)
    return jsonify({'ok': True, 'sample': docs})


# Nouvelle route : recherche par titre
@app.route('/api/movie', methods=['GET'])
def get_movie():
    """Recherche un film par titre (query param `title`).

    Réponse JSON : { ok: bool, found: bool, movie: {...} }
    """
    global collection
    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500

    title = request.args.get('title', '')
    if not title or not title.strip():
        return jsonify({'ok': False, 'error': 'Paramètre title requis'}), 400

    title = ' '.join(title.split())
    safe_full = re.escape(title)
    words = [w for w in title.split() if w]

    fields = ['title', 'Title', 'name', 'movie_title', 'plot', 'description', 'titre', 'title_fr']

    # build queries
    regex_full = {'$regex': safe_full, '$options': 'i'}
    query_full = {'$or': [{f: regex_full} for f in fields]}
    and_clauses = None
    if words:
        and_clauses = []
        for w in words:
            r = {'$regex': re.escape(w), '$options': 'i'}
            and_clauses.append({'$or': [{f: r} for f in fields]})

    try:
        # helper to run find_one with optional collation
        def find_one_with_coll(coll, q):
            if DEFAULT_COLLATION is not None:
                return coll.find_one(q, collation=DEFAULT_COLLATION)
            return coll.find_one(q)

        doc = None
        # If collection known, search it first
        if collection is not None:
            log.debug('Searching known collection %s with query %s', collection.name, query_full)
            doc = find_one_with_coll(collection, query_full)
            if not doc and and_clauses:
                log.debug('Searching known collection %s with AND clauses', collection.name)
                doc = find_one_with_coll(collection, {'$and': and_clauses})
        else:
            # search across collections
            cols = _db.list_collection_names()
            ordered = []
            if COLLECTION_NAME and COLLECTION_NAME in cols:
                ordered.append(COLLECTION_NAME)
            for c in cols:
                if c.startswith('system.'):
                    continue
                if c == COLLECTION_NAME:
                    continue
                ordered.append(c)
            log.debug('Searching across collections: %s', ordered)
            for c in ordered:
                coll = _db.get_collection(c)
                if coll.count_documents({}) == 0:
                    continue
                log.debug('Trying collection %s', c)
                doc = find_one_with_coll(coll, query_full)
                if doc:
                    log.info('Found in collection %s', c)
                    collection = coll
                    DETECTED_COLLECTION = c
                    break
            # second pass AND clauses
            if not doc and and_clauses:
                for c in ordered:
                    coll = _db.get_collection(c)
                    if coll.count_documents({}) == 0:
                        continue
                    doc = find_one_with_coll(coll, {'$and': and_clauses})
                    if doc:
                        log.info('Found (AND) in collection %s', c)
                        collection = coll
                        DETECTED_COLLECTION = c
                        break

        if not doc:
            return jsonify({'ok': True, 'found': False, 'movie': None})

        movie = {k: (str(v) if k == '_id' else v) for k, v in doc.items()}
        # assurer au moins 5 champs utiles (ajout release_year, type, duration)
        display_fields = ['_id', 'title', 'Title', 'year', 'release_year', 'rating', 'votes', 'genre', 'director', 'actors', 'plot', 'language', 'type', 'duration']
        movie_display = {k: movie.get(k) for k in display_fields if k in movie}
        return jsonify({'ok': True, 'found': True, 'movie': movie_display})

    except Exception as e:
        log.exception('Error searching movie')
        return jsonify({'ok': False, 'error': str(e)}), 500


def _ensure_collection():
    """S'assure qu'une collection utilisable est initialisée dans la variable globale `collection`.
    Retourne True si une collection est disponible, False sinon."""
    global collection, DETECTED_COLLECTION
    if collection is not None:
        return True
    if not _connected or _db is None:
        return False
    try:
        cols = _db.list_collection_names()
        if COLLECTION_NAME and COLLECTION_NAME in cols:
            collection = _db.get_collection(COLLECTION_NAME)
            DETECTED_COLLECTION = COLLECTION_NAME
            return True
        if 'movies' in cols:
            collection = _db.get_collection('movies')
            DETECTED_COLLECTION = 'movies'
            return True
        for c in cols:
            if c.startswith('system.'):
                continue
            coll = _db.get_collection(c)
            if coll.count_documents({}) > 0:
                collection = coll
                DETECTED_COLLECTION = c
                return True
    except Exception as e:
        log.exception('Error ensuring collection')
        return False
    return False


@app.route('/api/autocomplete')
def autocomplete():
    """Auto-complétion des titres.
    Query param: q (préfixe). Si q est vide, renvoie les 10 premiers titres.
    Retour: {ok: True, suggestions: [titles...]}"""
    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500
    q = request.args.get('q', '')
    q = q.strip()
    if not _ensure_collection():
        return jsonify({'ok': False, 'error': 'Aucune collection disponible pour l\'auto-complétion'}), 404
    try:
        suggestions = []
        col = collection
        # if empty q -> return first 10 titles
        if q == '':
            # projeter plusieurs champs possibles pour couvrir variantes Title/Title_fr/name
            cursor = col.find({}, {'title': 1, 'Title': 1, 'name': 1}).limit(10)
        else:
            regex = {'$regex': f'^{re.escape(q)}', '$options': 'i'}
            cursor = col.find({'$or': [{'title': regex}, {'Title': regex}, {'name': regex}]}, {'title': 1, 'Title': 1, 'name': 1}).limit(10)
        for d in cursor:
            t = d.get('title') or d.get('Title') or d.get('name')
            if t:
                suggestions.append(t)
        return jsonify({'ok': True, 'suggestions': suggestions})
    except Exception as e:
        log.exception('Error autocomplete')
        return jsonify({'ok': False, 'error': str(e)}), 500


@app.route('/api/debug-env')
def debug_env():
    """Retourne quelques indicateurs utiles pour debug (masqué) sans exposer le mot de passe."""
    has_db_password = any(os.environ.get(n) for n in ['DB_PASSWORD', 'Db_Password', 'db_password'])
    has_mongo_uri = any(os.environ.get(n) for n in ['MONGO_URI', 'MONGO_URI_ATLAS', 'MONGO_URI_ATLAS'])
    return jsonify({
        'mongo_uri_masked': _mask_uri(MONGO_URI),
        'has_db_password_env': bool(has_db_password),
        'has_mongo_uri_env': bool(has_mongo_uri),
        'db_name': DB_NAME,
        'collection_name_env': COLLECTION_NAME,
        'detected_collection': DETECTED_COLLECTION,
    })

# --- CRUD endpoints using service.py ---
import service


@app.route('/api/movie', methods=['POST'])
def api_create_movie():
    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500
    if not _ensure_collection():
        return jsonify({'ok': False, 'error': 'Aucune collection disponible'}), 404
    data = request.get_json(force=True, silent=True)
    if not data or not isinstance(data, dict):
        return jsonify({'ok': False, 'error': 'Payload JSON requis'}), 400
    res = service.create_movie(collection, data)
    return jsonify(res)


@app.route('/api/movie/<id>', methods=['GET'])
def api_read_movie(id):
    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500
    if not _ensure_collection():
        return jsonify({'ok': False, 'error': 'Aucune collection disponible'}), 404
    res = service.read_movie_by_id(collection, id)
    return jsonify(res)


@app.route('/api/movie/<id>', methods=['PUT'])
def api_update_movie(id):
    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500
    if not _ensure_collection():
        return jsonify({'ok': False, 'error': 'Aucune collection disponible'}), 404
    updates = request.get_json(force=True, silent=True)
    if not updates or not isinstance(updates, dict):
        return jsonify({'ok': False, 'error': 'Payload JSON requis'}), 400
    res = service.update_movie(collection, id, updates)
    return jsonify(res)


@app.route('/api/movie/<id>', methods=['DELETE'])
def api_delete_movie(id):
    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500
    if not _ensure_collection():
        return jsonify({'ok': False, 'error': 'Aucune collection disponible'}), 404
    res = service.delete_movie(collection, id)
    return jsonify(res)


@app.route('/api/movies')
def api_list_movies():
    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500
    if not _ensure_collection():
        return jsonify({'ok': False, 'error': 'Aucune collection disponible'}), 404
    try:
        limit = int(request.args.get('limit', 10))
    except Exception:
        limit = 10
    res = service.list_movies(collection, limit=limit)
    return jsonify(res)


# Nouvelle route pour recherche vectorielle (text -> embedding -> nearest)
try:
    from advanced.vector_service import search_similar
except Exception:
    search_similar = None

# import facultatif du pipeline ML (peut échouer si dépendances manquantes)
ml_pipeline: Optional[Any] = None


@app.route('/api/vector_search')
def api_vector_search():
    """Recherche vectorielle: query param `q`, optional `k` (top K).
    Retourne liste d'objets {movie: {...}, score: float}.
    """
    if search_similar is None:
        return jsonify({'ok': False, 'error': 'Service vectoriel non disponible'}), 500
    q = request.args.get('q', '')
    try:
        k = int(request.args.get('k', 10))
    except Exception:
        k = 10
    if not q or not q.strip():
        return jsonify({'ok': False, 'error': 'Paramètre q requis'}), 400
    try:
        # run search_similar in a thread with timeout to avoid hanging the request
        timeout_seconds = 60
        log.info('Starting vector search q="%s" k=%s', q if len(q) < 200 else q[:200] + '...', k)
        with ThreadPoolExecutor(max_workers=1) as ex:
            # wrap call in lambda to avoid ParamSpec typing issues in some static analyzers
            future = ex.submit(lambda: search_similar(q, k))
            try:
                results = future.result(timeout=timeout_seconds)
            except FutureTimeout:
                log.exception('Vector search timed out after %s seconds', timeout_seconds)
                return jsonify({'ok': False, 'error': 'Vector search timed out'}), 504
    except Exception as e:
        log.exception('Error vector search')
        return jsonify({'ok': False, 'error': str(e)}), 500

    out = []
    for r in results:
        doc = r.get('doc', {})
        # normalize _id to string
        if '_id' in doc:
            doc['_id'] = str(doc['_id'])
        # pick display fields (ensure we include fields useful for ML)
        display_fields = ['_id', 'title', 'Title', 'release_year', 'year', 'director', 'type', 'duration', 'listed_in', 'genre', 'country', 'rating', 'description']
        movie_display = {f: doc.get(f) for f in display_fields if f in doc}
        out.append({'movie': movie_display, 'score': r.get('score')})
    # Save full results to output JSON
    saved_file = None
    df_file = None
    try:
        import importlib
        ml_app = importlib.import_module('advanced.ml_application')
        # save the raw documents (full docs) returned by the vector search
        raw_docs = [r.get('doc', {}) for r in results if isinstance(r, dict)]
        if raw_docs:
            path_saved = ml_app.save_movies_to_output(raw_docs)
            saved_file = os.path.basename(path_saved)
            # Build dataframe from copy_search and save as dataFrame_ML.json
            try:
                df_path = ml_app.build_dataframe_from_copy_search()
                df_file = os.path.basename(df_path)
            except Exception:
                log.exception('Could not build dataframe from copy_search')
                df_file = None
    except Exception:
        log.exception('Could not save vector search results to output')

    backend_used = None
    try:
        backend_used = getattr(search_similar, '_backend', None)
    except Exception:
        backend_used = None
    atlas_err = None
    try:
        atlas_err = getattr(search_similar, '_last_atlas_error', None)
    except Exception:
        atlas_err = None
    variant_used = None
    try:
        variant_used = getattr(search_similar, '_variant_used', None)
    except Exception:
        variant_used = None

    # If Atlas Search is unavailable or no collection found, return a 503 to signal service degraded
    if backend_used in ('atlas_unavailable', 'no_collection'):
        return jsonify({'ok': False, 'error': 'Atlas Search not available', 'detail': atlas_err, 'backend': backend_used}), 503
    if backend_used == 'embedding_error':
        return jsonify({'ok': False, 'error': 'Embedding computation failed', 'detail': atlas_err, 'backend': backend_used}), 500

    return jsonify({'ok': True, 'results': out, 'backend': backend_used, 'atlas_error': atlas_err, 'variant': variant_used, 'saved_file': saved_file, 'dataframe_file': df_file})


# ------------------ NOUVEL ENDPOINT: analyse des résultats vectoriels via ML ------------------
@app.route('/api/analyze_vector_search')
def api_analyze_vector_search():
    """Lance la recherche vectorielle (param q,k) puis exécute le pipeline ML sur les documents renvoyés.

    Retour JSON: {'ok': True, 'ml_summary': {...}, 'results': [...], 'plots': {...}}
    """
    if search_similar is None:
        return jsonify({'ok': False, 'error': 'Service vectoriel non disponible'}), 500
    # importer le module ML à la demande (local variable)
    try:
        import importlib
        ml_mod = importlib.import_module('advanced.ml_pipeline')
    except Exception as e:
        log.exception('ML pipeline not available')
        return jsonify({'ok': False, 'error': 'ML pipeline not available (dépendances manquantes?)', 'detail': str(e)}), 500

    q = request.args.get('q', '')
    try:
        k = int(request.args.get('k', 10))
    except Exception:
        k = 10
    if not q or not q.strip():
        return jsonify({'ok': False, 'error': 'Paramètre q requis'}), 400

    # step 1: dynamically extract the up-to-k movie documents via advanced.ml_application
    try:
        import importlib
        ml_app = importlib.import_module('advanced.ml_application')
    except Exception as e:
        log.exception('ml_application not available')
        return jsonify({'ok': False, 'error': 'ml_application not available', 'detail': str(e)}), 500

    try:
        timeout_seconds = 60
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(lambda: ml_app.get_vector_movies(q, k))
            try:
                movies = fut.result(timeout=timeout_seconds)
            except FutureTimeout:
                log.exception('Vector extraction timed out')
                return jsonify({'ok': False, 'error': 'Vector extraction timed out'}), 504
    except Exception as e:
        log.exception('Error during vector extraction in analyze endpoint')
        return jsonify({'ok': False, 'error': str(e)}), 500

    # standardize movies for response and ML
    out = []
    try:
        movies_prepared = ml_app.prepare_movies_for_ml(movies)
    except Exception:
        movies_prepared = movies
    for doc in movies_prepared:
        # build display-friendly movie dict
        display_fields = ['_id', 'title', 'Title', 'release_year', 'year', 'director', 'type', 'duration', 'listed_in', 'genre', 'country', 'rating', 'description']
        movie_display = {f: doc.get(f) for f in display_fields if f in doc}
        out.append({'movie': movie_display, 'score': None})

    # step 2: run ML pipeline (in thread with timeout to avoid long blocking requests)
    try:
        ml_timeout = 120
        with ThreadPoolExecutor(max_workers=1) as ex:
            # ensure we persist the latest vector search into copy_search and dataFrame_ML
            try:
                ml_app.save_movies_to_output(movies_prepared)
                ml_app.build_dataframe_from_copy_search()
            except Exception:
                log.exception('Could not persist movies to dataframe before ML')
            # run analysis based on the dataframe file
            fut_ml = ex.submit(lambda: ml_mod.analyze_from_dataframe())
            try:
                ml_summary = fut_ml.result(timeout=ml_timeout)
            except FutureTimeout:
                log.exception('ML analysis timed out')
                return jsonify({'ok': False, 'error': 'ML analysis timed out'}), 504
    except Exception as e:
        log.exception('ML analysis failed')
        return jsonify({'ok': False, 'error': str(e)}), 500

    # collect plot paths if present (convert absolute to relative project paths for readability)
    plots = {}
    try:
        clustering = ml_summary.get('clustering', {})
        classification = ml_summary.get('classification', {})
        regression = ml_summary.get('regression', {})
        for k, v in [('elbow', clustering.get('elbow_plot')), ('cluster', clustering.get('cluster_plot')), ('clf', classification.get('classification_plot')), ('reg', regression.get('regression_plot'))]:
            if v:
                plots[k] = os.path.basename(v)
    except Exception:
        plots = {}

    return jsonify({'ok': True, 'results': out, 'ml_summary': ml_summary, 'plots': plots})


# Nouvel endpoint: exécuter ML sur une liste de films fournie (POST)
@app.route('/api/analyze_movies', methods=['POST'])
def api_analyze_movies():
    """Attends un JSON contenant {'movies': [doc1, doc2, ...]} ou une liste JSON de documents
    et exécute le pipeline ML sur ces documents (classification/regression/clustering).
    """
    if search_similar is None:
        # vector service pas nécessaire ici mais garder la vérif
        pass
    # importer le module ML à la demande
    try:
        import importlib
        ml_mod = importlib.import_module('advanced.ml_pipeline')
    except Exception as e:
        log.exception('ML pipeline not available')
        return jsonify({'ok': False, 'error': 'ML pipeline not available (dépendances manquantes?)', 'detail': str(e)}), 500

    payload = request.get_json(force=True, silent=True)
    if payload is None:
        return jsonify({'ok': False, 'error': 'Payload JSON requis'}), 400
    movies = None
    if isinstance(payload, dict):
        movies = payload.get('movies')
    elif isinstance(payload, list):
        movies = payload
    if not movies or not isinstance(movies, list):
        return jsonify({'ok': False, 'error': 'Payload must be a JSON object with a "movies" list or a JSON array of movies'}), 400

    # normalize _id to string when present
    for m in movies:
        try:
            if isinstance(m, dict) and '_id' in m:
                m['_id'] = str(m['_id'])
        except Exception:
            pass

    try:
        ml_timeout = 120
        with ThreadPoolExecutor(max_workers=1) as ex:
            # save incoming movies to copy_search/dataFrame and run the dataframe-based analysis
            try:
                import importlib as _il
                ml_app_mod = _il.import_module('advanced.ml_application')
                ml_app_mod.save_movies_to_output(movies)
                ml_app_mod.build_dataframe_from_copy_search()
            except Exception:
                log.exception('Could not persist posted movies before ML')
            fut_ml = ex.submit(lambda: ml_mod.analyze_from_dataframe())
            try:
                ml_summary = fut_ml.result(timeout=ml_timeout)
            except FutureTimeout:
                log.exception('ML analysis timed out')
                return jsonify({'ok': False, 'error': 'ML analysis timed out'}), 504
    except Exception as e:
        log.exception('ML analysis failed')
        return jsonify({'ok': False, 'error': str(e)}), 500

    # prepare plots mapping
    plots = {}
    try:
        clustering = ml_summary.get('clustering', {})
        classification = ml_summary.get('classification', {})
        regression = ml_summary.get('regression', {})
        for name, v in [('elbow', clustering.get('elbow_plot')), ('cluster', clustering.get('cluster_plot')), ('clf', classification.get('classification_plot')), ('reg', regression.get('regression_plot'))]:
            if v:
                plots[name] = os.path.basename(v)
    except Exception:
        plots = {}

    return jsonify({'ok': True, 'ml_summary': ml_summary, 'plots': plots})


# Endpoints pour lister et servir les sorties ML (images, txt)
@app.route('/api/ml_outputs')
def api_list_ml_outputs():
    """Liste les fichiers générés par le pipeline ML dans `advanced/ml_outputs`."""
    outputs_dir = os.path.join(BASE_DIR, 'advanced', 'ml_outputs')
    try:
        if not os.path.exists(outputs_dir):
            return jsonify({'ok': True, 'files': []})
        files = [f for f in os.listdir(outputs_dir) if os.path.isfile(os.path.join(outputs_dir, f))]
        return jsonify({'ok': True, 'files': sorted(files)})
    except Exception as e:
        log.exception('Error listing ml outputs')
        return jsonify({'ok': False, 'error': str(e)}), 500


@app.route('/ml_outputs/<path:filename>')
def serve_ml_output(filename):
    """Renvoie un fichier depuis `advanced/ml_outputs` de façon sécurisée."""
    outputs_dir = os.path.join(BASE_DIR, 'advanced', 'ml_outputs')
    try:
        # ensure filename is not attempting path traversal
        safe_name = os.path.basename(filename)
        file_path = os.path.join(outputs_dir, safe_name)
        if not os.path.exists(file_path):
            return jsonify({'ok': False, 'error': 'File not found'}), 404
        return send_from_directory(outputs_dir, safe_name)
    except Exception as e:
        log.exception('Error serving ml output %s', filename)
        return jsonify({'ok': False, 'error': str(e)}), 500


@app.route('/api/stats/edf')
def api_stats_edf():

    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500
    if not _ensure_collection():
        return jsonify({'ok': False, 'error': 'Aucune collection disponible'}), 404

    field = request.args.get('field')
    if not field:
        return jsonify({'ok': False, 'error': 'Paramètre field requis'}), 400

    dist = request.args.get('dist', 'normal')
    fit = request.args.get('fit', 'true').lower() in ('1', 'true', 'yes')
    try:
        limit = int(request.args.get('limit')) if request.args.get('limit') is not None else None
    except Exception:
        limit = None

    try:
        import importlib
        analyse_stats = importlib.import_module('advanced.analyse_stats')
    except Exception as e:
        log.exception('Module advanced.analyse_stats non disponible')
        return jsonify({'ok': False, 'error': 'Module analyse_stats non disponible', 'detail': str(e)}), 500

    try:
        # extraire valeurs (utilise la collection globale pour cohérence)
        # Ne pas fournir la collection: laisser la fonction parcourir la base complète
        vals = analyse_stats.fetch_collection_values(field, collection=None, limit=limit)
        if not vals:
            return jsonify({'ok': False, 'error': f'Aucune valeur numérique trouvée pour le champ "{field}"'}), 404
        png = analyse_stats.plot_edf_and_theoretical(vals, field_name=field, dist=dist, fit_dist=fit, return_png=True)
        return (png, 200, {'Content-Type': 'image/png'})
    except ValueError as ve:
        return jsonify({'ok': False, 'error': str(ve)}), 400
    except RuntimeError as re:
        return jsonify({'ok': False, 'error': str(re)}), 500
    except Exception as e:
        log.exception('Erreur lors de la génération des statistiques')
        return jsonify({'ok': False, 'error': str(e)}), 500


@app.route('/api/atlas_search_indexes')
def api_atlas_search_indexes():
    """Retourne la liste des Atlas Search Indexes pour la collection détectée (diagnostic).
    Utilise la commande 'listSearchIndexes' si disponible sur le serveur. La réponse est sérialisée
    via bson.json_util pour conserver les types BSON complexes.
    """
    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500
    if not _ensure_collection():
        return jsonify({'ok': False, 'error': 'Aucune collection disponible'}), 404
    try:
        # essayer la commande sous forme d'objet (nouvelle signature) puis fallback sur autre signature
        try:
            cmd = {'listSearchIndexes': collection.name}
            res = _db.command(cmd)
        except Exception:
            # certains drivers/versions acceptent db.command('listSearchIndexes', collname)
            res = _db.command('listSearchIndexes', collection.name)
        # sérialiser proprement
        return Response(json_util.dumps({'ok': True, 'result': res}), mimetype='application/json')
    except Exception as e:
        # retourner l'erreur (texte) pour aider au diagnostic
        return jsonify({'ok': False, 'error': 'Impossible d\'exécuter listSearchIndexes', 'detail': str(e)}), 500


@app.route('/api/atlas_index_sanity')
def api_atlas_index_sanity():

    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500
    if not _ensure_collection():
        return jsonify({'ok': False, 'error': 'Aucune collection disponible'}), 404
    field = request.args.get('field') or os.environ.get('EMBEDDING_FIELD', 'embedding')
    try:
        sample = int(request.args.get('sample', 200))
    except Exception:
        sample = 200
    try:
        cursor = collection.find({}, {field: 1}).limit(sample)
        total = 0
        with_field = 0
        dims = {}
        example = None
        for d in cursor:
            total += 1
            if field in d and d.get(field) is not None:
                with_field += 1
                val = d.get(field)
                try:
                    # prefer numpy-style length
                    dim = len(val)
                except Exception:
                    try:
                        import numpy as _np
                        dim = _np.asarray(val).size
                    except Exception:
                        dim = None
                if dim is not None:
                    dims[dim] = dims.get(dim, 0) + 1
                if example is None:
                    example = val
        return jsonify({'ok': True, 'sample_examined': total, 'docs_with_field': with_field, 'dimension_counts': dims, 'example_embedding': example, 'field': field, 'collection': collection.name})
    except Exception as e:
        log.exception('Error in atlas_index_sanity')
        return jsonify({'ok': False, 'error': str(e)}), 500


@app.route('/api/atlas_recommend_index')
def api_atlas_recommend_index():

    name = request.args.get('name', 'vector_index')
    field = request.args.get('field') or os.environ.get('EMBEDDING_FIELD', 'embedding')
    try:
        dim = int(request.args.get('dim', 384))
    except Exception:
        dim = 384
    variant = request.args.get('variant', 'knnVector')

    # Variant A : knnVector mapping (older Atlas Search joining knnVector)
    knn_variant = {
        'name': name,
        'mappings': {
            'dynamic': False,
            'fields': {
                field: {
                    'type': 'knnVector',
                    'dimensions': dim
                }
            }
        }
    }

    # Variant B : vectorSearch / vector field (newer Atlas forms). Provide as alternative.
    vector_variant = {
        'name': name,
        'mappings': {
            'dynamic': False,
            'fields': {
                field: {
                    'type': 'vector',
                    'variant': 'vectorSearch',
                    'dimensions': dim
                }
            }
        }
    }

    if variant == 'both':
        return jsonify({'ok': True, 'recommendations': {'knnVector': knn_variant, 'vectorSearch': vector_variant}})
    if variant == 'vectorSearch':
        return jsonify({'ok': True, 'recommendation': vector_variant})
    return jsonify({'ok': True, 'recommendation': knn_variant})


@app.route('/api/debug_vector_pipeline')
def api_debug_vector_pipeline():

    if not _connected:
        return jsonify({'ok': False, 'error': 'MongoDB non connecté'}), 500
    if not _ensure_collection():
        return jsonify({'ok': False, 'error': 'Aucune collection disponible'}), 404
    try:
        k = int(request.args.get('k', 5))
    except Exception:
        k = 5
    try:
        # get first document embedding
        first = collection.find_one({}, {os.environ.get('EMBEDDING_FIELD', 'embedding'): 1})
        if not first or os.environ.get('EMBEDDING_FIELD', 'embedding') not in first:
            return jsonify({'ok': False, 'error': 'Aucun embedding trouvé dans les documents pour tester'}), 404
        emb = first.get(os.environ.get('EMBEDDING_FIELD', 'embedding'))
        # build pipeline expecting queryVector values
        pipeline = [{
            '$search': {
                'vector': {
                    'path': os.environ.get('EMBEDDING_FIELD', 'embedding'),
                    'queryVector': {'values': emb},
                    'k': k,
                    'similarity': 'cosine'
                }
            }
        }, {'$limit': k}]
        try:
            res = list(collection.aggregate(pipeline))
            # convert any ObjectId to str for JSON
            out = []
            for r in res:
                doc = {k: (str(v) if k == '_id' else v) for k, v in r.items()}
                out.append(doc)
            return jsonify({'ok': True, 'pipeline': pipeline, 'result_count': len(out), 'results': out})
        except Exception as e:
            import traceback as _tb
            return jsonify({'ok': False, 'error': str(e), 'trace': _tb.format_exc(), 'pipeline': pipeline}), 500
    except Exception as e:
        import traceback as _tb
        return jsonify({'ok': False, 'error': str(e), 'trace': _tb.format_exc()}), 500

