import os
from urllib.parse import quote_plus

# try to load .env from project root
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '.env')))
except Exception:
    pass


def _getenv_flexible(*names, default=None):
    for n in names:
        v = os.environ.get(n)
        if v is not None:
            return v
    return default


# build MONGO_URI similarly to other scripts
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

DB_NAME = _getenv_flexible('DB_NAME', 'DB_Name', 'Db_Name', 'db_name', default='Movies')
COLLECTION_NAME = _getenv_flexible('COLLECTION_NAME', 'Collection_Name', 'collection_name')


def _mask_uri(uri: str) -> str:
    """Masque le mot de passe pour affichage dans les logs.
    Exemple: mongodb+srv://user:***@host/..."""
    if not uri:
        return uri
    try:
        # simple mask for mongodb+srv and mongodb URIs
        if '@' in uri and '://' in uri:
            pre, post = uri.split('://', 1)
            creds_host = post.split('@', 1)
            if len(creds_host) == 2:
                creds, after = creds_host
                if ':' in creds:
                    user, pwd = creds.split(':', 1)
                    return f"{pre}://{user}:***@{after}"
        return uri
    except Exception:
        return uri


def get_client(serverSelectionTimeoutMS: int = 7000):
    import pymongo
    client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=serverSelectionTimeoutMS)
    return client


def get_db():
    client = get_client()
    return client.get_database(DB_NAME)


def get_collection():
    """Retourne la collection détectée (ou None)."""
    try:
        client = get_client()
        client.admin.command('ping')
        db = client.get_database(DB_NAME)
        cols = db.list_collection_names()
        if COLLECTION_NAME and COLLECTION_NAME in cols:
            return db.get_collection(COLLECTION_NAME)
        if 'movies' in cols:
            return db.get_collection('movies')
        # fallback: first non-system non-empty collection
        for c in cols:
            if c.startswith('system.'):
                continue
            coll_candidate = db.get_collection(c)
            try:
                if coll_candidate.count_documents({}) > 0:
                    return coll_candidate
            except Exception:
                continue
        return None
    except Exception:
        return None
