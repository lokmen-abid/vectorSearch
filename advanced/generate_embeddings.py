from typing import List, Tuple, Optional
import re
import sys
import argparse

# attempt imports, provide clear error messages if missing
try:
    import numpy as np
    import pandas as pd
except Exception:
    raise ImportError("This script requires 'numpy' and 'pandas'. Install with: python -m pip install numpy pandas")

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    import pymongo
    from pymongo import UpdateOne
except Exception:
    raise ImportError("This script requires 'pymongo'. Install with: python -m pip install pymongo")

from advanced.mongo_client import get_collection


# text cleaning
_ws_re = re.compile(r"\s+")

def clean_text(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    if not isinstance(s, str):
        s = str(s)
    s = s.strip()
    s = _ws_re.sub(' ', s)
    return s if s else None

# fetch documents and return list of tuples (id, cleaned_description, original_doc)
def fetch_documents(coll, desc_fields: List[str], limit: Optional[int] = None):
    q = {}
    cursor = coll.find(q)
    if limit:
        cursor = cursor.limit(limit)
    docs = []
    for d in cursor:
        desc = None
        for f in desc_fields:
            if f in d and d.get(f) is not None:
                desc = clean_text(d.get(f))
                if desc:
                    break
        docs.append((d.get('_id'), desc, d))
    return docs

# compute embeddings with SentenceTransformer model in batches
def compute_embeddings(texts: List[str], model_name: str = 'all-MiniLM-L6-v2', batch_size: int = 64):
    if SentenceTransformer is None:
        raise ImportError("sentence-transformers not installed. Install with: python -m pip install sentence-transformers")
    model = SentenceTransformer(model_name)
    # model.encode returns numpy array; handle None texts
    cleaned = [t if t is not None else '' for t in texts]
    embeddings = model.encode(cleaned, batch_size=batch_size, show_progress_bar=True)
    # ensure numpy
    embeddings = np.asarray(embeddings)
    return embeddings

# prepare DataFrame and detect embedding dimension
def build_dataframe(id_desc_docs: List[Tuple], embeddings: np.ndarray):
    ids = [t[0] for t in id_desc_docs]
    descs = [t[1] for t in id_desc_docs]
    docs = [t[2] for t in id_desc_docs]
    df = pd.DataFrame({'_id': ids, 'description': descs, 'document': docs})
    # attach embeddings as list to DataFrame
    if embeddings is not None and len(embeddings):
        # detect dimension
        dim = embeddings.shape[1] if embeddings.ndim == 2 else (embeddings[0].shape[0] if hasattr(embeddings[0], 'shape') else len(embeddings[0]))
        df['embedding'] = [embeddings[i].tolist() for i in range(len(df))]
    else:
        dim = 0
        df['embedding'] = None
    return df, dim

# function to update embeddings into MongoDB (bulk)
def update_embeddings_in_mongo(coll, id_embedding_pairs: List[Tuple], embedding_field: str = 'embedding', chunk_size: int = 500):
    ops = []
    for _id, emb in id_embedding_pairs:
        ops.append(UpdateOne({'_id': _id}, {'$set': {embedding_field: emb}}))
    total = len(ops)
    if total == 0:
        print('No operations to apply.')
        return {'deleted_count': 0, 'modified_count': 0}
    applied = {'modified': 0}
    for i in range(0, total, chunk_size):
        chunk = ops[i:i+chunk_size]
        try:
            res = coll.bulk_write(chunk, ordered=False)
            print(f'Chunk {i//chunk_size + 1}: matched={getattr(res, "matched_count", 0)}, modified={getattr(res, "modified_count", 0)}')
            applied['modified'] += getattr(res, 'modified_count', 0) or 0
        except Exception as e:
            print('Error in bulk_write chunk:', e)
            continue
    print('Total modified:', applied['modified'])
    return applied


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='all-MiniLM-L6-v2', help='SentenceTransformer model name')
    parser.add_argument('--batch', type=int, default=64, help='Batch size for embedding')
    parser.add_argument('--limit', type=int, default=None, help='Limit number of documents to process')
    parser.add_argument('--desc-fields', type=str, default='description,plot', help='Comma-separated description fields to try (priority order)')
    parser.add_argument('--embedding-field', type=str, default='embedding', help='Field name to write embedding into in MongoDB')
    parser.add_argument('--apply', action='store_true', help='If set, apply updates to MongoDB (bulk_write)')
    args = parser.parse_args()

    coll = get_collection()
    if coll is None:
        print('No collection detected. Abort.')
        sys.exit(2)

    desc_fields = [f.strip() for f in args.desc_fields.split(',') if f.strip()]
    docs = fetch_documents(coll, desc_fields, limit=args.limit)
    print(f'Fetched {len(docs)} documents (include those with empty descriptions).')

    # texts for embedding: use cleaned description or empty string
    texts = [d[1] if d[1] is not None else '' for d in docs]

    # compute embeddings
    if len(texts) == 0:
        print('No documents to embed. Exit.')
        return

    if SentenceTransformer is None:
        print("sentence-transformers manque. Installez-le puis relancez: python -m pip install sentence-transformers")
        return

    print('Computing embeddings with model', args.model)
    embeddings = compute_embeddings(texts, model_name=args.model, batch_size=args.batch)
    print('Embeddings shape:', embeddings.shape)

    df, dim = build_dataframe(docs, embeddings)
    print('DataFrame prepared with embedding dimension =', dim)
    print(df.head(3).to_dict(orient='records'))

    if args.apply:
        # prepare id-embedding pairs
        id_emb_pairs = [(df.loc[i, '_id'], df.loc[i, 'embedding']) for i in range(len(df))]
        print(f'Applying {len(id_emb_pairs)} updates to MongoDB field "{args.embedding_field}" (chunking)...')
        res = update_embeddings_in_mongo(coll, id_emb_pairs, embedding_field=args.embedding_field)
        print('Update result:', res)
    else:
        print('\nDry-run complete. Use --apply to push embeddings to MongoDB.')


if __name__ == '__main__':
    main()
