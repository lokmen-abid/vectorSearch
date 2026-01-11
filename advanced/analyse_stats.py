import io
import math
from typing import Sequence, Tuple, Optional, List, Dict, Union

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# scipy may ne pas être installé sur toutes les machines, essayer d'importer et
# fournir un fallback simple si absent.
try:
    from scipy import stats
except Exception:
    stats = None

# Réutiliser la logique de connexion Mongo déjà présente
try:
    from .mongo_client import get_collection, get_db
except Exception:
    # import relatif depuis package supérieur si appelé autrement
    try:
        from advanced.mongo_client import get_collection, get_db
    except Exception:
        get_collection = None
        get_db = None


def fetch_collection_values(field: str, collection=None, limit: Optional[int] = None) -> List[float]:
    """Extrait les valeurs numériques du champ `field` depuis la collection fournie
    ou, si `collection` est None, depuis toutes les collections non-système de la base.

    - collection: objet pymongo Collection (optionnel). Si None, on essaie get_db() et on
      itère sur toutes les collections non-système de la DB (comportement préféré pour
      analyser la base complète). Si get_db() n'est pas disponible, on tente get_collection()
      comme dernier recours.
    - limit: si fourni, limite le nombre total de documents lus (somme sur toutes les collections).

    Retourne une liste Python de floats (peut être vide).
    Lance RuntimeError si ni collection ni DB accessibles.
    """
    values: List[float] = []

    # helper pour extraire depuis un cursor; met à jour remaining_limit (mutable via dict)
    def _collect_from_cursor(cursor, remaining_limit_holder: Optional[Dict[str, int]] = None):
        nonlocal values
        try:
            if remaining_limit_holder is not None and remaining_limit_holder.get('remaining') is not None:
                rem = remaining_limit_holder['remaining']
                if rem <= 0:
                    return
                cursor = cursor.limit(int(rem))
        except Exception:
            pass
        for doc in cursor:
            if remaining_limit_holder is not None and remaining_limit_holder.get('remaining') is not None:
                if remaining_limit_holder['remaining'] <= 0:
                    break
            if field not in doc:
                if remaining_limit_holder is not None and remaining_limit_holder.get('remaining') is not None:
                    remaining_limit_holder['remaining'] -= 1
                continue
            v = doc.get(field)
            if v is None:
                if remaining_limit_holder is not None and remaining_limit_holder.get('remaining') is not None:
                    remaining_limit_holder['remaining'] -= 1
                continue
            try:
                if isinstance(v, (int, float)):
                    fv = float(v)
                else:
                    fv = float(str(v))
                if math.isfinite(fv):
                    values.append(fv)
            except Exception:
                # skip non-convertible values
                pass
            finally:
                if remaining_limit_holder is not None and remaining_limit_holder.get('remaining') is not None:
                    remaining_limit_holder['remaining'] -= 1
                    if remaining_limit_holder['remaining'] <= 0:
                        break

    # cas 1: collection explicitement fournie -> lire depuis cette collection seulement
    if collection is not None:
        cursor = collection.find({}, {field: 1})
        rem_holder = {'remaining': int(limit)} if limit is not None else None
        _collect_from_cursor(cursor, remaining_limit_holder=rem_holder)
        return values

    # cas privilégié: parcourir la DB entière via get_db() (si disponible)
    if callable(get_db):
        try:
            db = get_db()
            cols = db.list_collection_names()
            rem_holder = {'remaining': int(limit)} if limit is not None else None
            for c in cols:
                if rem_holder is not None and rem_holder.get('remaining') is not None and rem_holder['remaining'] <= 0:
                    break
                if c.startswith('system.'):
                    continue
                coll = db.get_collection(c)
                try:
                    # skip empty collections quickly
                    try:
                        if coll.count_documents({}) == 0:
                            continue
                    except Exception:
                        # si count_documents échoue, on continue quand même et on essaie de lire
                        pass
                    cursor = coll.find({}, {field: 1})
                    _collect_from_cursor(cursor, remaining_limit_holder=rem_holder)
                except Exception:
                    # ignorer les erreurs de lecture d'une collection et continuer
                    continue
            return values
        except Exception:
            # fallback plus bas
            pass

    # cas fallback: tenter get_collection (comportement existant)
    if callable(get_collection):
        try:
            coll = get_collection()
            if coll is not None:
                cursor = coll.find({}, {field: 1})
                rem_holder = {'remaining': int(limit)} if limit is not None else None
                _collect_from_cursor(cursor, remaining_limit_holder=rem_holder)
                return values
        except Exception:
            # ignorer et continuer
            pass

    # si on arrive ici, on n'a pas pu accéder à la collection ni à la DB
    raise RuntimeError('Impossible d\'accéder à la base de données Mongo pour extraire les valeurs')


def compute_edf(values: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Calcule l'EDF empirique pour l'échantillon `values`.

    Retourne (x, edf_values) où x est le vecteur trié des valeurs uniques et edf_values
    est la valeur de la fonction EDF P(X <= x) évaluée aux points x.

    Lève ValueError si `values` est vide.
    """
    arr = np.asarray(values, dtype=float)
    # filtrer NaN/Inf
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        raise ValueError('Empty input for EDF')
    # trier
    arr_sorted = np.sort(arr)
    # unique values and their cumulative counts
    uniq, counts = np.unique(arr_sorted, return_counts=True)
    cum = np.cumsum(counts)
    edf = cum / float(n)
    return uniq, edf


def plot_edf_and_theoretical(values: Sequence[float], field_name: str = 'variable',
                             dist: str = 'normal', dist_params: Optional[Dict] = None,
                             fit_dist: bool = True,
                             figsize: Tuple[int, int] = (8, 5),
                             return_png: bool = True) -> Union[bytes, Figure]:
    """Trace l'EDF empirique et la CDF théorique (par défaut normale) et renvoie
    l'image PNG en bytes si return_png True, sinon retourne la Figure.
    """
    # préparer données
    x_emp, y_emp = compute_edf(values)

    fig, ax = plt.subplots(figsize=figsize)
    # tracer EDF en escalier (step='post' pour P(X<=x))
    ax.step(x_emp, y_emp, where='post', label='EDF empirique', color='tab:blue')
    ax.scatter(x_emp, y_emp, color='tab:blue', s=20)

    # génération de l'axe x finement pour la CDF théorique
    xmin, xmax = float(np.min(x_emp)), float(np.max(x_emp))
    xgrid = np.linspace(xmin, xmax, 200)

    # sélectionner la distribution
    if dist == 'normal':
        if dist_params and 'loc' in dist_params and 'scale' in dist_params:
            loc = float(dist_params['loc'])
            scale = float(dist_params['scale'])
        elif fit_dist:
            arr = np.asarray(values, dtype=float)
            arr = arr[np.isfinite(arr)]
            loc = float(np.mean(arr))
            scale = float(np.std(arr, ddof=0))
            if scale <= 0:
                scale = 1.0
        else:
            # default standard normal
            loc = 0.0
            scale = 1.0
        if stats is not None:
            cdf_vals = stats.norm.cdf(xgrid, loc=loc, scale=scale)
        else:
            # fallback sans scipy: utiliser l'approx via erf
            # math.erf opère sur scalaires, on vectorise pour tableau numpy
            erf_vec = np.vectorize(math.erf)
            cdf_vals = 0.5 * (1 + erf_vec((xgrid - loc) / (scale * np.sqrt(2))))
        ax.plot(xgrid, cdf_vals, label=f'CDF théorique ({dist}, loc={loc:.2f}, scale={scale:.2f})', color='tab:orange')
    else:
        # tenter d'utiliser scipy si disponible pour la dist demandée
        if stats is not None and hasattr(stats, dist):
            dist_obj = getattr(stats, dist)
            # fit si demandé
            if fit_dist:
                try:
                    params = dist_obj.fit(np.asarray(values))
                    cdf_vals = dist_obj.cdf(xgrid, *params)
                    ax.plot(xgrid, cdf_vals, label=f'CDF théorique ({dist})', color='tab:orange')
                except Exception:
                    pass
        else:
            # inconnue -> rien à tracer
            pass

    ax.set_xlabel(field_name)
    ax.set_ylabel('Probability')
    ax.set_title(f'EDF empirique et CDF théorique pour {field_name}')
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    if return_png:
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
        return buf.getvalue()
    return fig
