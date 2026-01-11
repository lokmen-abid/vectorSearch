import traceback
from advanced.mongo_client import get_client, get_collection, DB_NAME

coll = get_collection()
if coll is None:
    print('No collection')
    raise SystemExit(2)

print('Collection:', coll.name)
db = get_client().get_database(DB_NAME)

# try listSearchIndexes
try:
    try:
        res = db.command({'listSearchIndexes': coll.name})
    except Exception:
        res = db.command('listSearchIndexes', coll.name)
    print('listSearchIndexes OK')
    print(res)
except Exception as e:
    print('listSearchIndexes failed:')
    traceback.print_exc()

# build a small test vector from the first document embedding if present
first = coll.find_one({})
if not first:
    print('no docs')
    raise SystemExit(0)

emb = None
if 'embedding' in first:
    emb = first['embedding']
    print('found embedding in first doc, len=', len(emb) if hasattr(emb, '__len__') else 'unknown')
else:
    # create a dummy vector of zeros length 384
    emb = [0.0] * 384
    print('no embedding in first doc, using zeros')

pipelines = [
    ({'$search': {'vectorSearch': {'path': 'embedding', 'queryVector': emb, 'k': 5}}}, '$search:vectorSearch_noindex'),
    ({'$search': {'index': 'vector_index', 'vectorSearch': {'path': 'embedding', 'queryVector': emb, 'k': 5}}}, '$search:vectorSearch_with_index'),
    ({'$search': {'vector': {'path': 'embedding', 'queryVector': emb, 'k': 5, 'similarity': 'cosine'}}}, '$search:vector_noindex'),
    ({'$search': {'index': 'vector_index', 'vector': {'path': 'embedding', 'queryVector': emb, 'k': 5, 'similarity': 'cosine'}}}, '$search:vector_with_index'),
]

for body, name in pipelines:
    pipeline = [body, {'$limit': 5}]
    print('\nTrying pipeline', name)
    try:
        res = list(coll.aggregate(pipeline))
        print('SUCCESS, got', len(res), 'docs')
        for r in res[:2]:
            print(r)
    except Exception as e:
        print('FAILED:')
        traceback.print_exc()

print('\nDone')

