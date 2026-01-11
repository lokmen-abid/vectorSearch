from typing import List, Dict, Any
import os
import logging
import threading

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

# Simple singleton model loader
_MODEL = None
_MODEL_LOCK = threading.Lock()

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - we want a clear error later if missing
    SentenceTransformer = None

from advanced.mongo_client import get_collection, get_db
from pymongo.errors import OperationFailure

VECTOR_INDEX_NAME = os.environ.get('VECTOR_INDEX_NAME', 'vector_index')
EMBEDDING_FIELD = os.environ.get('EMBEDDING_FIELD', 'embedding')


# cache whether Atlas Search is supported on this deployment
_ATLAS_SEARCH_AVAILABLE: Dict[str, Any] = {'checked': False, 'available': False, 'reason': None}


def _get_model(model_name: str = 'all-MiniLM-L6-v2'):
    """Charge et retourne un singleton SentenceTransformer."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    if SentenceTransformer is None:
        log.error('sentence-transformers introuvable. Installez le package requirements.')
        raise ImportError('sentence-transformers required')
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        log.info('Loading SentenceTransformer model: %s', model_name)
        _MODEL = SentenceTransformer(model_name)
        log.info('Model loaded')
        return _MODEL


def _compute_embedding(text: str, model_name: str = 'all-MiniLM-L6-v2') -> List[float]:
    """Calcule et retourne l'embedding du texte sous forme de liste de floats."""
    model = _get_model(model_name)
    if text is None:
        text = ''
    emb = model.encode([text], show_progress_bar=False)[0]
    try:
        vals = emb.tolist()
    except Exception:
        vals = list(emb)
    # coerce to python floats
    out = []
    for v in vals:
        try:
            out.append(float(v))
        except Exception:
            out.append(v)
    return out


def _probe_variants(coll, vec_examples: List[List[float]]) -> (bool, str):
    """Essaye plusieurs formes d'opérateurs/format de queryVector pour détecter le support Atlas Search.

    vec_examples: liste de vecteurs d'exemple (typiquement [[0.0], [0.0,...]]).
    Retourne (available: bool, reason: str|None).
    """
    # candidate probe pipelines: try $vectorSearch stage with raw list, with {'values': list},
    # then try $search wrapper variants. We stop on first non-operator error or success.
    probes = []
    for vec in vec_examples:
        # top-level $vectorSearch stage raw list
        probes.append([{'$vectorSearch': {'index': VECTOR_INDEX_NAME, 'path': EMBEDDING_FIELD, 'queryVector': vec, 'numCandidates': 1, 'limit': 1}}, {'$limit': 1}])
        # top-level $vectorSearch with values wrapper
        probes.append([{'$vectorSearch': {'index': VECTOR_INDEX_NAME, 'path': EMBEDDING_FIELD, 'queryVector': {'values': vec}, 'numCandidates': 1, 'limit': 1}}, {'$limit': 1}])
        # $search.vectorSearch under $search
        probes.append([{'$search': {'vectorSearch': {'index': VECTOR_INDEX_NAME, 'path': EMBEDDING_FIELD, 'queryVector': vec, 'k': 1, 'numCandidates': 1}}}, {'$limit': 1}])
        probes.append([{'$search': {'vectorSearch': {'index': VECTOR_INDEX_NAME, 'path': EMBEDDING_FIELD, 'queryVector': {'values': vec}, 'k': 1, 'numCandidates': 1}}}, {'$limit': 1}])
        # $search.vector recent API
        probes.append([{'$search': {'vector': {'path': EMBEDDING_FIELD, 'queryVector': vec, 'k': 1, 'similarity': 'cosine'}}}, {'$limit': 1}])
        probes.append([{'$search': {'vector': {'path': EMBEDDING_FIELD, 'queryVector': {'values': vec}, 'k': 1, 'similarity': 'cosine'}}}, {'$limit': 1}])
    # run probes
    last_msg = None
    for p in probes:
        try:
            list(coll.aggregate(p))
            return True, None
        except Exception as e:
            msg = str(e)
            last_msg = msg
            # if message contains 'unknown pipeline stage' or 'command not found' or 'no such cmd', treat as not available
            lower = msg.lower()
            if 'unknown pipeline stage' in lower or 'command not found' in lower or 'not authorized' in lower or 'no such command' in lower:
                # operator not supported or no permissions — continue trying other probes but mark reason
                continue
            # other errors (like dimension mismatch or queryVector parse error) indicate operator exists but format mismatch
            # in that case we can treat Atlas Search as available (we will then try different pipeline formats later)
            if 'unexpected type' in lower or 'queryvector' in lower or 'dimension' in lower or 'numcandidates' in lower:
                return True, msg
            # else continue trying
            continue
    return False, last_msg


def _check_atlas_search_availability(coll) -> bool:
    global _ATLAS_SEARCH_AVAILABLE
    if _ATLAS_SEARCH_AVAILABLE.get('checked'):
        return bool(_ATLAS_SEARCH_AVAILABLE.get('available'))
    _ATLAS_SEARCH_AVAILABLE['checked'] = True
    try:
        # prepare small vector examples: very short and slightly longer to trigger different parsing paths
        examples = [[0.0], [0.0] * 8]
        avail, reason = _probe_variants(coll, examples)
        _ATLAS_SEARCH_AVAILABLE['available'] = bool(avail)
        _ATLAS_SEARCH_AVAILABLE['reason'] = reason
        if not avail:
            log.info('Atlas Search probe: not available, reason: %s', reason)
        else:
            log.info('Atlas Search probe: available (reason: %s)', reason)
        return avail
    except Exception as e:
        _ATLAS_SEARCH_AVAILABLE['available'] = False
        _ATLAS_SEARCH_AVAILABLE['reason'] = str(e)
        log.info('Atlas Search availability check exception: %s', str(e))
        return False


def search_similar(query: str, top_k: int = 10, model_name: str = 'all-MiniLM-L6-v2') -> List[Dict[str, Any]]:
    """Effectue une recherche vectorielle via MongoDB Atlas Search.

    Essaie plusieurs variantes de pipeline et formats de queryVector avant d'abandonner.
    """
    try:
        search_similar._last_pipeline = None
        search_similar._last_atlas_error = None
        search_similar._last_atlas_trace = None
        search_similar._variant_used = None
        search_similar._backend = None
    except Exception:
        pass

    if not query:
        return []

    coll = get_collection()
    if coll is None:
        search_similar._last_atlas_error = 'No MongoDB collection available (get_collection returned None)'
        search_similar._backend = 'no_collection'
        log.info(search_similar._last_atlas_error)
        return []

    # check Atlas Search availability
    if not _check_atlas_search_availability(coll):
        reason = _ATLAS_SEARCH_AVAILABLE.get('reason')
        msg = 'Atlas Search not available on this deployment'
        if reason:
            msg = f"{msg}: {reason}"
        search_similar._last_atlas_error = msg
        search_similar._backend = 'atlas_unavailable'
        log.info(msg)
        return []

    # Compute embedding
    try:
        vec = _compute_embedding(query, model_name=model_name)
    except Exception as e:
        search_similar._last_atlas_error = f'Embedding computation failed: {e!r}'
        search_similar._backend = 'embedding_error'
        log.exception('Failed to compute embedding')
        return []

    # ensure vec is plain python list of floats
    try:
        vec = [float(x) for x in vec]
    except Exception:
        vec = list(vec)

    # compute numCandidates
    try:
        env_nc = os.environ.get('VECTORSEARCH_NUMCANDIDATES')
        if env_nc:
            numCandidates = int(env_nc)
        else:
            # default to 384 (common embedding index configuration) if no env var provided
            numCandidates = int(os.environ.get('VECTORSEARCH_DEFAULT_NUMCANDIDATES', 384))
    except Exception:
        numCandidates = 384

    # Build a set of candidate pipelines (variants and formats)
    pipelines = []

    # Variant A: top-level $vectorSearch with raw list
    vs_raw = [{
        '$vectorSearch': {
            'index': VECTOR_INDEX_NAME,
            'path': EMBEDDING_FIELD,
            'queryVector': vec,
            'numCandidates': numCandidates,
            'limit': int(top_k)
        }
    }, {'$project': {'title': 1, 'type': 1, 'release_year': 1, 'score': {'$meta': 'vectorSearchScore'}}}]
    pipelines.append((vs_raw, 'vectorSearch_raw'))

    # Variant B: top-level $vectorSearch with {'values': vec}
    vs_values = [{
        '$vectorSearch': {
            'index': VECTOR_INDEX_NAME,
            'path': EMBEDDING_FIELD,
            'queryVector': {'values': vec},
            'numCandidates': numCandidates,
            'limit': int(top_k)
        }
    }, {'$project': {'title': 1, 'type': 1, 'release_year': 1, 'score': {'$meta': 'vectorSearchScore'}}}]
    pipelines.append((vs_values, 'vectorSearch_values'))

    # Variant C: $search.vectorSearch inside $search (raw and values)
    search_vs_raw = [{'$search': {'vectorSearch': {'index': VECTOR_INDEX_NAME, 'path': EMBEDDING_FIELD, 'queryVector': vec, 'k': int(top_k), 'numCandidates': numCandidates}}}, {'$project': {'title': 1, 'type': 1, 'release_year': 1, 'score': {'$meta': 'vectorSearchScore'}}}]
    pipelines.append((search_vs_raw, 'search_vectorSearch_raw'))
    search_vs_values = [{'$search': {'vectorSearch': {'index': VECTOR_INDEX_NAME, 'path': EMBEDDING_FIELD, 'queryVector': {'values': vec}, 'k': int(top_k), 'numCandidates': numCandidates}}}, {'$project': {'title': 1, 'type': 1, 'release_year': 1, 'score': {'$meta': 'vectorSearchScore'}}}]
    pipelines.append((search_vs_values, 'search_vectorSearch_values'))

    # Variant D: $search.vector (newer API)
    search_vector_raw = [{'$search': {'vector': {'path': EMBEDDING_FIELD, 'queryVector': vec, 'k': int(top_k), 'similarity': 'cosine'}}}, {'$project': {'title': 1, 'type': 1, 'release_year': 1, 'score': {'$meta': 'vectorSearchScore'}}}]
    pipelines.append((search_vector_raw, 'search_vector_raw'))
    search_vector_values = [{'$search': {'vector': {'path': EMBEDDING_FIELD, 'queryVector': {'values': vec}, 'k': int(top_k), 'similarity': 'cosine'}}}, {'$project': {'title': 1, 'type': 1, 'release_year': 1, 'score': {'$meta': 'vectorSearchScore'}}}]
    pipelines.append((search_vector_values, 'search_vector_values'))

    # Variant E: knnBeta fallback
    knn_stage = [{'$search': {'knnBeta': {'path': EMBEDDING_FIELD, 'vector': vec, 'k': int(top_k)}}}, {'$limit': int(top_k)}]
    pipelines.append((knn_stage, 'knnBeta'))

    import traceback as _tb
    last_exc = None

    for pipeline, name in pipelines:
        try:
            try:
                search_similar._last_pipeline = pipeline
            except Exception:
                pass
            log.info('Trying pipeline: %s', name)
            res = list(coll.aggregate(pipeline))
            if res:
                out = []
                for r in res:
                    # document may be top-level doc or under 'document'
                    doc = r.get('document') if isinstance(r, dict) and 'document' in r else r
                    # prefer projected 'score'
                    score = None
                    if isinstance(r, dict) and 'score' in r:
                        score = r.get('score')
                    # flatten score meta
                    try:
                        if isinstance(score, dict):
                            score = score.get('value') or score.get('score')
                    except Exception:
                        pass
                    out.append({'doc': doc, 'score': score})
                try:
                    search_similar._variant_used = name
                    search_similar._backend = 'atlas'
                    search_similar._last_atlas_error = None
                    search_similar._last_atlas_trace = None
                except Exception:
                    pass
                return out
        except Exception as e:
            last_exc = e
            full = _tb.format_exc()
            try:
                search_similar._last_atlas_error = str(e)
                search_similar._last_atlas_trace = full
            except Exception:
                pass
            # log info only to keep logs clean; diagnostics saved
            log.info('Pipeline %s failed: %s', name, str(e))
            continue

    # all failed
    try:
        search_similar._backend = 'atlas_failed'
        if last_exc is not None:
            log.info('Atlas vector search failed for all variants; last exception: %s', repr(last_exc))
    except Exception:
        pass
    return []


# provide sane defaults in case callers inspect attributes before first call
try:
    search_similar._last_pipeline = None
    search_similar._last_atlas_error = None
    search_similar._last_atlas_trace = None
    search_similar._variant_used = None
    search_similar._backend = None
except Exception:
    pass
