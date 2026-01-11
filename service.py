from typing import Any, Dict, Optional, List
from bson.objectid import ObjectId
from pymongo.collection import Collection
from pymongo import ReturnDocument
import logging

log = logging.getLogger(__name__)


def _doc_to_dict(doc: Dict[str, Any]) -> Dict[str, Any]:
    if not doc:
        return {}
    out = {}
    for k, v in doc.items():
        if k == '_id':
            out[k] = str(v)
        else:
            out[k] = v
    return out


def create_movie(coll: Collection, data: Dict[str, Any]) -> Dict[str, Any]:
    """Insère un document et renvoie le document inséré."""
    if coll is None:
        return {'ok': False, 'error': 'Collection non initialisée'}
    try:
        res = coll.insert_one(data)
        doc = coll.find_one({'_id': res.inserted_id})
        return {'ok': True, 'movie': _doc_to_dict(doc)}
    except Exception as e:
        log.exception('create_movie error')
        return {'ok': False, 'error': str(e)}


def read_movie_by_id(coll: Collection, id_str: str) -> Dict[str, Any]:
    """Lit un document par son _id (chaîne)."""
    if coll is None:
        return {'ok': False, 'error': 'Collection non initialisée'}
    try:
        oid = ObjectId(id_str)
    except Exception:
        return {'ok': False, 'error': 'ID invalide'}
    try:
        doc = coll.find_one({'_id': oid})
        if not doc:
            return {'ok': True, 'found': False, 'movie': None}
        return {'ok': True, 'found': True, 'movie': _doc_to_dict(doc)}
    except Exception as e:
        log.exception('read_movie_by_id error')
        return {'ok': False, 'error': str(e)}


def update_movie(coll: Collection, id_str: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    """Met à jour les champs fournis et renvoie le document après mise à jour."""
    if coll is None:
        return {'ok': False, 'error': 'Collection non initialisée'}
    try:
        oid = ObjectId(id_str)
    except Exception:
        return {'ok': False, 'error': 'ID invalide'}
    try:
        updated = coll.find_one_and_update(
            {'_id': oid},
            {'$set': updates},
            return_document=ReturnDocument.AFTER
        )
        if not updated:
            return {'ok': True, 'found': False, 'movie': None}
        return {'ok': True, 'found': True, 'movie': _doc_to_dict(updated)}
    except Exception as e:
        log.exception('update_movie error')
        return {'ok': False, 'error': str(e)}


def update_field(coll: Collection, id_str: str, field: str, value: Any) -> Dict[str, Any]:
    """Commodité : met à jour un seul champ."""
    return update_movie(coll, id_str, {field: value})


def delete_movie(coll: Collection, id_str: str) -> Dict[str, Any]:
    """Supprime un document et renvoie le document supprimé (si trouvé)."""
    if coll is None:
        return {'ok': False, 'error': 'Collection non initialisée'}
    try:
        oid = ObjectId(id_str)
    except Exception:
        return {'ok': False, 'error': 'ID invalide'}
    try:
        deleted = coll.find_one_and_delete({'_id': oid})
        if not deleted:
            return {'ok': True, 'found': False}
        return {'ok': True, 'found': True, 'movie': _doc_to_dict(deleted)}
    except Exception as e:
        log.exception('delete_movie error')
        return {'ok': False, 'error': str(e)}


def list_movies(coll: Collection, limit: int = 10, projection: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Renvoie une liste de documents (utilisable pour auto-complétion ou affichage initial)."""
    if coll is None:
        return {'ok': False, 'error': 'Collection non initialisée'}
    try:
        proj = projection if projection is not None else {'title': 1, 'Title': 1, 'name': 1, 'year': 1, 'director': 1, 'type': 1, 'duration': 1}
        cursor = coll.find({}, proj).limit(limit)
        docs = [_doc_to_dict(d) for d in cursor]
        return {'ok': True, 'movies': docs}
    except Exception as e:
        log.exception('list_movies error')
        return {'ok': False, 'error': str(e)}
