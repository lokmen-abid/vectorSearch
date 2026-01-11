import os
import sys
# ensure project root is on sys.path so 'advanced' package imports work when running from scripts/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from advanced.mongo_client import get_client, get_collection, DB_NAME
from bson import json_util
import json, sys

try:
    client = get_client()
    db = client.get_database(DB_NAME)
    coll = get_collection()
    if coll is None:
        print('No collection detected. Ensure MONGO_URI and collection exist.')
        sys.exit(2)
    try:
        # try object-style command first
        try:
            res = db.command({'listSearchIndexes': coll.name})
        except Exception:
            res = db.command('listSearchIndexes', coll.name)
        print('--- listSearchIndexes result ---')
        print(json.dumps(json.loads(json_util.dumps(res)), indent=2))
    except Exception as e:
        print('listSearchIndexes failed:', repr(e))

    # Sample embeddings sanity
    print('\n--- Sampling embeddings (up to 200 docs) ---')
    cursor = coll.find({}, {'embedding': 1}).limit(200)
    total = 0
    with_field = 0
    dims = {}
    example = None
    for d in cursor:
        total += 1
        if 'embedding' in d and d.get('embedding') is not None:
            with_field += 1
            val = d.get('embedding')
            try:
                dim = len(val)
            except Exception:
                dim = None
            dims[dim] = dims.get(dim, 0) + 1
            if example is None:
                example = val
    print('sample_examined:', total)
    print('docs_with_embedding:', with_field)
    print('dimension_counts:', dims)
    if example is not None:
        print('example_embedding_length:', len(example))
except Exception as e:
    print('Connection error:', repr(e))
    sys.exit(1)
