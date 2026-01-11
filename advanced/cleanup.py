import argparse
import re
import sys
from pprint import pformat
import os
from advanced.mongo_client import get_collection, DB_NAME, COLLECTION_NAME, MONGO_URI

# charger .env si présent
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '.env')))
except Exception:
    # python-dotenv non installé ou .env absent -> continuer, les variables d'env peuvent être définies autrement
    pass

# Tentative d'import de pymongo
try:
    import pymongo
    from pymongo import DeleteOne, UpdateOne
    from pymongo.collation import Collation
except Exception as e:
    print('Le module pymongo (ou ses dépendances) n\'est pas installé dans cet environnement.')
    print('Installez les dépendances :')
    print('\n    python -m pip install -r requirements.txt\n')
    print('Ou activez votre environnement virtuel où les dépendances sont installées, puis relancez.\n')
    raise

# Connexion via advanced.mongo_client
collection = get_collection()
if collection is None:
    print('MongoDB non connecté ou collection introuvable. DB_NAME=', DB_NAME, 'COLLECTION_NAME=', COLLECTION_NAME)
    sys.exit(2)

# try to create a default collation
try:
    DEFAULT_COLLATION = Collation(locale='fr', strength=1)
except Exception:
    DEFAULT_COLLATION = None

print(f"Connecté à DB '{DB_NAME}', collection détectée: {collection.name}")

parser = argparse.ArgumentParser(description='Cleanup movies collection: delete empty descriptions/genres and normalize fields')
parser.add_argument('--apply', action='store_true', help='Appliquer les changements (sinon dry-run)')
parser.add_argument('--batch', type=int, default=1000, help='Taille de batch pour l\'itération (non strict)')
parser.add_argument('--backup', type=str, default=None, help='Chemin fichier pour sauvegarder les documents candidats (NDJSON) avant application')
parser.add_argument('--backup-format', choices=['ndjson', 'json'], default='ndjson', help='Format de backup: ndjson (une ligne par objet) ou json (un tableau JSON avec virgules)')
args = parser.parse_args()

APPLY = args.apply
BACKUP_PATH = args.backup
BACKUP_FORMAT = args.backup_format

# Helpers
_ws_re = re.compile(r"\s+")

def collapse_spaces(s: str) -> str:
    return _ws_re.sub(' ', s).strip()


def to_int_if_possible(v):
    if v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        try:
            return int(v)
        except Exception:
            return v
    if isinstance(v, str):
        vs = v.strip()
        if vs == '':
            return None
        if vs.isdigit():
            try:
                return int(vs)
            except Exception:
                return v
        m = re.match(r'^(\d{4})', vs)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                return v
    return v


def genre_to_list(val):
    if val is None:
        return None
    if isinstance(val, list):
        out = []
        for e in val:
            if e is None:
                continue
            s = str(e).strip()
            if not s:
                continue
            out.append(collapse_spaces(s))
        return out if out else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        parts = re.split(r"[,;/]", s)
        out = [collapse_spaces(p) for p in parts if p and collapse_spaces(p)]
        return out if out else None
    try:
        s = str(val)
        return genre_to_list(s)
    except Exception:
        return None


# Criteria functions

def has_empty_description(doc):
    for f in ('description', 'plot'):
        v = doc.get(f)
        if v is not None:
            if isinstance(v, str) and v.strip():
                return False
            if not isinstance(v, str):
                return False
    return True


def has_missing_genres(doc):
    for f in ('genres', 'listed_in', 'genre'):
        v = doc.get(f)
        if v is None:
            continue
        if isinstance(v, list) and len(v) > 0:
            cleaned = [str(x).strip() for x in v if x is not None and str(x).strip()]
            if cleaned:
                return False
        if isinstance(v, str) and v.strip():
            return False
        if not isinstance(v, (list, str)):
            return False
    return True


# Normalization rules
STRING_FIELDS = ['title', 'Title', 'name', 'description', 'plot', 'listed_in', 'rating', 'director', 'country', 'language']
YEAR_FIELDS = ['year', 'release_year']
GENRE_FIELDS = ['genres', 'listed_in', 'genre']


# Iterate documents
# Using a normal cursor (no_cursor_timeout may be disallowed on some Atlas tiers)
cursor = collection.find({}).batch_size(args.batch)

total = 0
to_delete = []
to_update = []
errors = []

try:
    for doc in cursor:
        total += 1
        doc_id = doc.get('_id')
        try:
            delete_reasons = []
            if has_empty_description(doc):
                delete_reasons.append('empty_description')
            if has_missing_genres(doc):
                delete_reasons.append('missing_genres')

            if delete_reasons:
                to_delete.append((doc_id, delete_reasons))
                continue

            updates = {}
            for f in STRING_FIELDS:
                if f in doc and isinstance(doc[f], str):
                    s = collapse_spaces(doc[f])
                    if s != doc[f]:
                        updates[f] = s

            for f in YEAR_FIELDS:
                if f in doc:
                    newv = to_int_if_possible(doc.get(f))
                    if newv is None and doc.get(f) is not None:
                        pass
                    else:
                        if newv != doc.get(f):
                            updates[f] = newv

            g = None
            for gf in GENRE_FIELDS:
                if gf in doc and doc.get(gf) is not None:
                    g = doc.get(gf)
                    break
            normalized_genres = genre_to_list(g)
            if normalized_genres is not None:
                if doc.get('genres') != normalized_genres:
                    updates['genres'] = normalized_genres

            if updates:
                to_update.append((doc_id, updates))

        except Exception as e:
            errors.append((doc_id, str(e)))

finally:
    try:
        cursor.close()
    except Exception:
        pass

# Summary
print('Total documents scanned:', total)
print('Candidates to delete (count):', len(to_delete))
print('Candidates to update (count):', len(to_update))
if errors:
    print('Errors during scan:', len(errors))

# If backup requested, write candidates to NDJSON (one JSON object per ligne)
if BACKUP_PATH:
    import json
    print(f"Écriture du backup des candidats dans: {BACKUP_PATH} (format={BACKUP_FORMAT}) ...")
    try:
        if BACKUP_FORMAT == 'ndjson':
            with open(BACKUP_PATH, 'w', encoding='utf-8') as bf:
                # write deletes
                for oid, reasons in to_delete:
                    doc = collection.find_one({'_id': oid})
                    record = {'_id': str(oid), 'action': 'delete', 'reasons': reasons, 'document': doc}
                    bf.write(json.dumps(record, default=str, ensure_ascii=False) + '\n')
                # write updates (include original doc and planned updates)
                for oid, updates in to_update:
                    doc = collection.find_one({'_id': oid})
                    record = {'_id': str(oid), 'action': 'update', 'updates': updates, 'document': doc}
                    bf.write(json.dumps(record, default=str, ensure_ascii=False) + '\n')
        else:
            # json array format: write a proper JSON array with commas between items
            first = True
            with open(BACKUP_PATH, 'w', encoding='utf-8') as bf:
                bf.write('[\n')
                for oid, reasons in to_delete:
                    doc = collection.find_one({'_id': oid})
                    record = {'_id': str(oid), 'action': 'delete', 'reasons': reasons, 'document': doc}
                    if not first:
                        bf.write(',\n')
                    bf.write(json.dumps(record, default=str, ensure_ascii=False))
                    first = False
                for oid, updates in to_update:
                    doc = collection.find_one({'_id': oid})
                    record = {'_id': str(oid), 'action': 'update', 'updates': updates, 'document': doc}
                    if not first:
                        bf.write(',\n')
                    bf.write(json.dumps(record, default=str, ensure_ascii=False))
                    first = False
                bf.write('\n]\n')
        print('Backup écrit avec succès.')
    except Exception as e:
        print('Erreur lors de l\'écriture du backup:', e)

# Show a small preview
PREVIEW_MAX = 10
print('\n--- Aperçu des suppressions (jusqu\'à', PREVIEW_MAX, '):')
for i, (oid, reasons) in enumerate(to_delete[:PREVIEW_MAX]):
    print(i+1, str(oid), reasons)

print('\n--- Aperçu des mises à jour (jusqu\'à', PREVIEW_MAX, '):')
for i, (oid, up) in enumerate(to_update[:PREVIEW_MAX]):
    print(i+1, str(oid), pformat(up))

if not APPLY:
    print('\nDry-run terminé. Aucune modification appliquée. Relancer avec --apply pour exécuter les suppressions/mises à jour.')
    sys.exit(0)

# Apply deletions and updates
ops = []
for oid, reasons in to_delete:
    ops.append(DeleteOne({'_id': oid}))
for oid, updates in to_update:
    ops.append(UpdateOne({'_id': oid}, {'$set': updates}))

if not ops:
    print('Aucune opération à appliquer.')
    sys.exit(0)

print('\nApplying operations to DB... Total ops=', len(ops))

# Execute bulk writes in chunks to avoid overloading the server or exceeding limits
CHUNK_SIZE = 500
total_deleted = 0
total_modified = 0
total_matched = 0
total_upserted = 0
for i in range(0, len(ops), CHUNK_SIZE):
    chunk = ops[i:i+CHUNK_SIZE]
    try:
        res = collection.bulk_write(chunk, ordered=False)
        print(f'Chunk {i//CHUNK_SIZE + 1}: deleted={getattr(res, "deleted_count", 0)}, modified={getattr(res, "modified_count", 0)}, matched={getattr(res, "matched_count", 0)}, upserted={getattr(res, "upserted_count", 0)}')
        total_deleted += getattr(res, 'deleted_count', 0) or 0
        total_modified += getattr(res, 'modified_count', 0) or 0
        total_matched += getattr(res, 'matched_count', 0) or 0
        total_upserted += getattr(res, 'upserted_count', 0) or 0
    except Exception as e:
        print(f'Erreur lors du bulk_write pour le chunk {i//CHUNK_SIZE + 1}:', e)
        # continuer avec le chunk suivant
        continue

print('\nBulk write total result:')
print('  deleted_count =', total_deleted)
print('  modified_count =', total_modified)
print('  matched_count =', total_matched)
print('  upserted_count =', total_upserted)

print('\nTerminé.')
