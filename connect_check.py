import os
import traceback
from urllib.parse import quote_plus

import pymongo
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.environ.get('MONGO_URI')
if not MONGO_URI:
    db_password = os.environ.get('DB_PASSWORD')
    if db_password:
        enc_pwd = quote_plus(db_password)
        MONGO_URI = f"mongodb+srv://lokmenabid_db_user:{enc_pwd}@sdd1003intra.6grx2jt.mongodb.net/?appName=Sdd1003Intra"
    else:
        MONGO_URI = 'mongodb://localhost:27017'

DB_NAME = os.environ.get('DB_NAME', 'Movies')


def _mask_uri(uri: str) -> str:
    try:
        if '://' in uri and '@' in uri:
            pre, rest = uri.split('://', 1)
            userinfo, host = rest.rsplit('@', 1)
            return pre + '://' + '***:***' + '@' + host
    except Exception:
        pass
    return uri[:80] + ('...' if len(uri) > 80 else '')


print('Testing MongoDB connection')
print('Using DB_NAME=', DB_NAME)
print('Using MONGO_URI=', _mask_uri(MONGO_URI))

try:
    client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    client.admin.command('ping')
    db = client.get_database(DB_NAME)
    print('OK: ping succeeded. Collections in', DB_NAME, ':', db.list_collection_names())
except Exception as e:
    print('ERROR: connection failed:')
    traceback.print_exc()
    print('\nException message:', e)
    print('\nSuggestions:')
    print('- Vérifier DB_PASSWORD dans .env ou MONGO_URI')
    print('- Vérifier que votre IP est autorisée dans Atlas (Network Access)')
    print('- Vérifier que l\'utilisateur existe et le mot de passe est correct (Database Access)')
    print('- Vérifier que dnspython est installé (pour mongodb+srv): pip install dnspython')

