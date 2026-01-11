from typing import List, Dict, Any
import logging
import json
import os

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'ml_outputs')
os.makedirs(_OUTPUT_DIR, exist_ok=True)


def _normalize_id(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Renvoie une copie de doc avec _id converti en str si présent."""
    if not isinstance(doc, dict):
        return doc
    out = dict(doc)
    try:
        val = out.get('_id')
        if val is not None:
            out['_id'] = str(val)
    except Exception:
        # ignore conversion errors
        pass
    return out


def get_vector_movies(query: str, k: int = 10) -> List[Dict[str, Any]]:

    if not query or not isinstance(query, str):
        raise ValueError('query must be a non-empty string')

    try:
        # import local service (peut lever si dépendances manquantes)
        from advanced.vector_service import search_similar
    except Exception as e:
        log.exception('Impossible d importer advanced.vector_service')
        raise

    try:
        results = search_similar(query, top_k=k)
    except Exception as e:
        log.exception('Erreur lors de la recherche vectorielle')
        raise

    movies: List[Dict[str, Any]] = []
    for r in results or []:
        # r est {'doc': doc, 'score': score} ou {'document': ...}
        doc = None
        if isinstance(r, dict):
            doc = r.get('doc') or r.get('document') or r.get('movie') or r.get('document')
        if doc is None:
            # si r semble être un document brut
            if isinstance(r, dict) and ('title' in r or '_id' in r or 'listed_in' in r):
                doc = r
        if not doc:
            continue
        # normaliser _id et year
        dnorm = _normalize_id(doc)
        #dnorm = _ensure_year_field(dnorm)
        movies.append(dnorm)

    log.info('get_vector_movies: returning %d movies for query=%s', len(movies), query if len(query)<200 else query[:200] + '...')
    return movies



def save_movies_to_output(movies: List[Dict[str, Any]], filename: str = None, prefix: str = 'vector_search') -> str:

    if not isinstance(movies, list):
        raise ValueError('movies must be a list')
    try:
        if filename:
            out_name = filename
        else:
            # utilisez un fichier fixe pour stocker la dernière recherche
            out_name = 'copy_search.json'
        out_path = os.path.join(_OUTPUT_DIR, out_name)
        # normalize movies (ensure _id str and year present)
        norm = []
        for m in movies:
            if not isinstance(m, dict):
                continue
            d = _normalize_id(m)
            norm.append(d)
        with open(out_path, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps(norm, ensure_ascii=False, indent=2))
        log.info('Saved %d movies to %s', len(norm), out_path)
        return out_path
    except Exception as e:
        log.exception('Failed to save movies to output')
        raise


def build_dataframe_from_copy_search(collection=None, filename: str = 'dataFrame_ML.json') -> str:

    # imports locaux pour éviter dépendances inutiles si la fonction n'est pas utilisée
    import pandas as pd
    try:
        from bson import ObjectId
    except Exception:
        ObjectId = None

    copy_path = os.path.join(_OUTPUT_DIR, 'copy_search.json')
    if not os.path.exists(copy_path):
        raise FileNotFoundError(f'copy_search.json introuvable: {copy_path}')

    with open(copy_path, 'r', encoding='utf-8') as fh:
        try:
            entries = json.load(fh)
        except Exception as e:
            log.exception('Impossible de lire copy_search.json')
            raise

    # obtenir la collection si nécessaire
    if collection is None:
        try:
            from advanced.mongo_client import get_collection as _get_coll
            collection = _get_coll()
        except Exception:
            collection = None

    result_docs = []
    for e in entries or []:
        if not isinstance(e, dict):
            continue
        _id_val = e.get('_id')
        found = None
        if collection is not None and _id_val is not None:
            # tenter conversion en ObjectId si possible
            try:
                if ObjectId is not None and isinstance(_id_val, str) and len(_id_val) == 24:
                    try:
                        oid = ObjectId(_id_val)
                        found = collection.find_one({'_id': oid})
                    except Exception:
                        # fallback à la recherche par string
                        found = collection.find_one({'_id': _id_val})
                else:
                    found = collection.find_one({'_id': _id_val})
            except Exception:
                # ignorer l'erreur et fallback sur l'entrée locale
                found = None
        if found and isinstance(found, dict):
            # normalize and remove embedding fields before appending
            doc = _normalize_id(found)
            # supprimer les champs d'embedding pour alléger le DataFrame
            if 'embedding' in doc:
                try:
                    del doc['embedding']
                except Exception:
                    pass
            if 'embeddings' in doc:
                try:
                    del doc['embeddings']
                except Exception:
                    pass
            result_docs.append(doc)
        else:
            # fallback: utiliser l'entrée minimale présente dans copy_search.json
            doc = _normalize_id(e)
            if 'embedding' in doc:
                try:
                    del doc['embedding']
                except Exception:
                    pass
            if 'embeddings' in doc:
                try:
                    del doc['embeddings']
                except Exception:
                    pass
            result_docs.append(doc)

    # construire DataFrame (au cas où vous souhaitez manipuler avec pandas)
    try:
        df = pd.DataFrame(result_docs)
        # vous pouvez faire des transformations ici si nécessaire
    except Exception:
        df = None

    out_path = os.path.join(_OUTPUT_DIR, filename)
    # sauvegarder en JSON (records)
    try:
        with open(out_path, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps(result_docs, ensure_ascii=False, indent=2))
        log.info('Saved dataframe (rows=%d) to %s', len(result_docs), out_path)
    except Exception:
        log.exception('Failed to write dataframe file')
        raise

    return out_path


__all__ = ['get_vector_movies', 'save_movies_to_output', 'build_dataframe_from_copy_search']


if __name__ == '__main__':
    # petit test local (ne pas forcer le modèle si il manque)
    q = 'interstellar'
    try:
        m = get_vector_movies(q, k=5)
        print('Found', len(m), 'movies')
        for doc in m:
            print('-', doc.get('title') or doc.get('Title') or doc.get('_id'))
    except Exception as e:
        print('Local test failed:', e)
