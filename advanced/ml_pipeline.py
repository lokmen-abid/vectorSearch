from typing import List, Dict, Any, Optional, Tuple
import os
import logging
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score, mean_absolute_error

# Optional xgboost
try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

# Optional sklearn regressor fallback
from sklearn.ensemble import RandomForestRegressor

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'ml_outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEFAULT_DF_PATH = os.path.join(OUTPUT_DIR, 'dataFrame_ML.json')


# ---------------- utilitaires ----------------

def _load_dataframe(path: Optional[str] = None) -> pd.DataFrame:
    """Charge le JSON de `dataFrame_ML.json` et retourne un DataFrame pandas.
    Si le fichier est manquant, lève FileNotFoundError.
    """
    p = path or DEFAULT_DF_PATH
    if not os.path.exists(p):
        raise FileNotFoundError(f"Dataframe file not found: {p}")
    with open(p, 'r', encoding='utf-8') as fh:
        data = json.load(fh)
    df = pd.DataFrame(data)
    return df


def _parse_duration(dur: Any) -> Optional[float]:
    # removed: duration parsing not needed per user request
    return None


# ---------------- préparation ----------------

def prepare_features(df: pd.DataFrame) -> Dict[str, Any]:
    """Prépare features et cibles:
    - crée `title`, `listed_in_text`, `rating_raw`, `type_raw`, `duration_min`, `year`
    - labelencode `type` (target y_class) et `rating` (optional)
    - vectorize `listed_in_text` avec CountVectorizer (split par virgule)
    - standardize numeric features (release_year / year, rating_encoded, duration_min)

    Retourne dict contenant df (avec cols normalisées), X_num (numpy), vect_listed (CountVectorizer), X_listed (sparse/dense), y_class (encoded), encoders, scaler, feature names
    """
    df = df.copy()

    # title
    title_cols = [c for c in ['title', 'Title', 'name'] if c in df.columns]
    if title_cols:
        df['title'] = df[title_cols[0]].fillna('').astype(str)
    else:
        df['title'] = df.get('title', '').fillna('').astype(str) if 'title' in df.columns else [''] * len(df)

    # listed_in -> text
    def _norm_listed(x):
        if x is None:
            return ''
        if isinstance(x, list):
            return ','.join([str(t).strip() for t in x if t])
        return str(x)

    if 'listed_in' in df.columns:
        df['listed_in_text'] = df['listed_in'].apply(_norm_listed).fillna('').astype(str)
    elif 'genre' in df.columns:
        df['listed_in_text'] = df['genre'].apply(_norm_listed).fillna('').astype(str)
    else:
        df['listed_in_text'] = [''] * len(df)

    # rating
    df['rating_raw'] = df['rating'] if 'rating' in df.columns else pd.Series([None] * len(df))
    rating_vals = df['rating_raw'].fillna('Unknown').astype(str)
    rating_le = LabelEncoder()
    try:
        rating_encoded = rating_le.fit_transform(rating_vals)
    except Exception:
        rating_encoded = np.zeros(len(df), dtype=int)

    df['rating_encoded'] = rating_encoded

    # type (target)
    df['type_raw'] = df['type'] if 'type' in df.columns else pd.Series(['Unknown'] * len(df))
    df['type_raw'] = df['type_raw'].fillna('Unknown').astype(str)
    type_le = LabelEncoder()
    try:
        y_class = type_le.fit_transform(df['type_raw'])
    except Exception:
        y_class = np.zeros(len(df), dtype=int)

    # year / release_year : ensure integer
    if 'release_year' in df.columns:
        df['year'] = pd.to_numeric(df['release_year'], errors='coerce').astype('Int64')
    elif 'year' in df.columns:
        df['year'] = pd.to_numeric(df['year'], errors='coerce').astype('Int64')
    else:
        df['year'] = pd.Series([pd.NA] * len(df), dtype='Int64')

    # Vectorize listed_in using CountVectorizer with comma tokenization
    vect = CountVectorizer(token_pattern=r'[^,]+', lowercase=True)
    listed_texts = df['listed_in_text'].fillna('').astype(str).tolist()
    # check tokens
    tokenized = [[t.strip() for t in s.split(',') if t.strip()] for s in listed_texts]
    any_tokens = any(len(toks) > 0 for toks in tokenized)
    if not any_tokens:
        # create empty matrix
        try:
            from scipy.sparse import csr_matrix
            X_listed = csr_matrix((len(df), 0))
        except Exception:
            X_listed = np.zeros((len(df), 0))
        vect = None
    else:
        try:
            X_listed = vect.fit_transform(listed_texts)
        except Exception:
            # fallback empty
            try:
                from scipy.sparse import csr_matrix
                X_listed = csr_matrix((len(df), 0))
            except Exception:
                X_listed = np.zeros((len(df), 0))
            vect = None

    # numeric features matrix: only year and rating_encoded (no duration)
    num_df = pd.DataFrame()
    num_df['year'] = pd.to_numeric(df['year'], errors='coerce')
    num_df['rating_encoded'] = pd.to_numeric(df['rating_encoded'], errors='coerce')
    # fillna with -1 to mark missings
    num_df = num_df.fillna(-1)

    scaler = StandardScaler()
    try:
        X_num_scaled = scaler.fit_transform(num_df)
    except Exception:
        X_num_scaled = num_df.to_numpy(dtype=float)

    feature_names_num = list(num_df.columns)

    return {
        'df': df,
        'X_num_scaled': X_num_scaled,
        'X_listed': X_listed,
        'vect_listed': vect,
        'y_class': y_class,
        'type_encoder': type_le,
        'rating_encoder': rating_le,
        'scaler': scaler,
        'num_feature_names': feature_names_num,
    }


# ---------------- split helpers ----------------

def split_for_classification(X_num_scaled: np.ndarray, y_class: np.ndarray, test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
    """Crée un split train/test 80/20 pour la classification (prénom des variables explicites).
    Retourne dict contenant X_train_type, X_test_type, y_train_type, y_test_type.
    """
    if X_num_scaled is None or len(X_num_scaled) == 0:
        return {'ok': False, 'reason': 'No numeric features'}
    X_train, X_test, y_train, y_test = train_test_split(X_num_scaled, y_class, test_size=test_size, random_state=random_state, stratify=y_class if len(np.unique(y_class))>1 else None)
    return {'X_train_type': X_train, 'X_test_type': X_test, 'y_train_type': y_train, 'y_test_type': y_test}


def split_for_regression(X_num_scaled: np.ndarray, y_reg: np.ndarray, test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
    if X_num_scaled is None or len(X_num_scaled) == 0:
        return {'ok': False, 'reason': 'No numeric features'}
    X_train, X_test, y_train, y_test = train_test_split(X_num_scaled, y_reg, test_size=test_size, random_state=random_state)
    return {'X_train_release_year': X_train, 'X_test_release_year': X_test, 'y_train_release_year': y_train, 'y_test_release_year': y_test}


# ---------------- classification ----------------

def run_classification_rf(X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray, type_encoder: LabelEncoder) -> Dict[str, Any]:
    res = {'ok': True}
    if X_train.shape[0] < 1 or X_test.shape[0] < 1:
        res['ok'] = False
        res['reason'] = 'Pas assez d\'échantillons pour la classification'
        return res
    # ensure there are at least 2 classes in the training labels and in test labels
    try:
        if len(np.unique(y_train)) < 2:
            res['ok'] = False
            res['reason'] = 'La cible contient une seule classe dans le jeu d\'entraînement'
            return res
    except Exception:
        pass
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)

    #
    # Fournir les métriques calculées et laisser classification_plot à None.
    res.update({'accuracy': acc, 'report': report, 'classification_plot': None})
    return res


# ---------------- regression ----------------

def run_regression_xgb(X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
    out = {'ok': True}
    if X_train.shape[0] < 2 or X_test.shape[0] < 1:
        out['ok'] = False
        out['reason'] = 'Not enough samples for regression'
        return out
    if XGBRegressor is not None:
        model = XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mse = float(mean_squared_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))
    mae = float(mean_absolute_error(y_test, preds))

    # plot actual vs predicted
    reg_plot = os.path.join(OUTPUT_DIR, 'regression_actual_vs_pred.png')
    try:
        plt.figure(figsize=(6,6))
        plt.scatter(y_test, preds, alpha=0.8)
        mn = min(min(y_test), min(preds))
        mx = max(max(y_test), max(preds))
        plt.plot([mn,mx],[mn,mx], color='red', linestyle='--')
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title('Actual vs Predicted (release_year)')
        plt.tight_layout()
        plt.savefig(reg_plot, bbox_inches='tight', dpi=150)
        plt.close()
    except Exception:
        log.exception('Failed to create regression plot')

    out.update({'mse': mse, 'r2': r2, 'mae': mae, 'regression_plot': reg_plot})
    return out


# ---------------- clustering (listed_in) ----------------

def determine_k_elbow(vectors: np.ndarray, k_max: int = 10) -> Tuple[int, List[float]]:
    n = vectors.shape[0]
    k_max = min(k_max, max(1, n))
    inertias = []
    ks = list(range(1, k_max + 1))
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(vectors)
        inertias.append(float(km.inertia_))
    # choose elbow by second difference heuristic
    if len(inertias) <= 2:
        return ks[-1], inertias
    d1 = [inertias[i] - inertias[i+1] for i in range(len(inertias)-1)]
    d2 = [d1[i] - d1[i+1] for i in range(len(d1)-1)]
    idx = int(np.argmax(d2)) if len(d2) > 0 else 0
    chosen_k = ks[idx+1] if (idx+1) < len(ks) else ks[-1]
    return chosen_k, inertias


def run_clustering_listed_in(df: pd.DataFrame, vect: Optional[CountVectorizer], X_listed) -> Dict[str, Any]:
    # convert to dense array if sparse
    try:
        X_arr = X_listed.toarray()
    except Exception:
        try:
            X_arr = np.array(X_listed)
        except Exception:
            X_arr = np.zeros((len(df), 0))

    # if zero features -> create placeholder outputs
    if X_arr.ndim == 2 and X_arr.shape[1] == 0:
        elbow_plot = os.path.join(OUTPUT_DIR, 'elbow_inertia.png')
        plt.figure(figsize=(6,4))
        plt.text(0.5, 0.5, 'No listed_in tokens available for clustering', ha='center', va='center')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(elbow_plot, bbox_inches='tight', dpi=150)
        plt.close()
        return {'chosen_k': 0, 'inertias': [], 'elbow_plot': elbow_plot, 'cluster_plot': None}

    chosen_k, inertias = determine_k_elbow(X_arr, k_max=min(10, X_arr.shape[0]))
    km = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
    labels = km.fit_predict(X_arr)
    dfc = df.copy()
    dfc['cluster'] = labels

    # find Interstellar index
    title_col = 'title' if 'title' in dfc.columns else ('Title' if 'Title' in dfc.columns else None)
    idx_ref = -1
    if title_col is not None:
        for i, t in enumerate(dfc[title_col].fillna('').astype(str).tolist()):
            if 'interstellar' in t.lower():
                idx_ref = i
                break
    if idx_ref == -1:
        idx_ref = 0
    cluster_of_ref = int(dfc.loc[idx_ref, 'cluster'])
    same_cluster_df = dfc[dfc['cluster'] == cluster_of_ref]

    # save elbow plot
    elbow_plot = os.path.join(OUTPUT_DIR, 'elbow_inertia.png')
    try:
        ks = list(range(1, len(inertias) + 1))
        plt.figure(figsize=(6,4))
        plt.plot(ks, inertias, marker='o')
        plt.xlabel('k')
        plt.ylabel('Inertia')
        plt.title('Elbow method (inertia vs k)')
        plt.tight_layout()
        plt.savefig(elbow_plot, bbox_inches='tight', dpi=150)
        plt.close()
    except Exception:
        log.exception('Failed to create elbow plot')

    # PCA scatter
    cluster_plot = os.path.join(OUTPUT_DIR, 'clusters_pca.png')
    try:
        pca = PCA(n_components=2)
        X2 = pca.fit_transform(X_arr)
        plt.figure(figsize=(6,5))
        scatter = plt.scatter(X2[:,0], X2[:,1], c=labels, cmap='tab10', alpha=0.8)
        plt.title('Clusters (PCA 2D)')
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.colorbar(scatter, ticks=range(chosen_k))
        plt.tight_layout()
        plt.savefig(cluster_plot, bbox_inches='tight', dpi=150)
        plt.close()
    except Exception:
        log.exception('Failed to create cluster PCA plot')
        cluster_plot = None

    return {'chosen_k': chosen_k, 'inertias': inertias, 'elbow_plot': elbow_plot, 'cluster_plot': cluster_plot}


# ---------------- runner ----------------

def analyze_from_dataframe(path: Optional[str] = None) -> Dict[str, Any]:
    """Point d'entrée : lit `dataFrame_ML.json` (ou path passé), exécute classification, regression et clustering.
    Retourne un résumé contenant métriques et chemins vers plots.
    """
    res = {'ok': True}
    try:
        df = _load_dataframe(path)
    except Exception as e:
        log.exception('Failed to load dataframe')
        return {'ok': False, 'error': str(e)}

    prep = prepare_features(df)
    res['n_samples'] = len(df)

    # classification (type)
    try:
        # no cleanup needed for classification plot (we don't generate it)
        X_num = prep['X_num_scaled']
        y_class = prep['y_class']
        split_clf = split_for_classification(X_num, y_class)
        if split_clf.get('ok') is False:
            reason = split_clf.get('reason')
            res['classification'] = {'ok': False, 'reason': str(reason) if reason is not None else 'Insufficient features'}
        else:
            X_train_type = split_clf['X_train_type']
            X_test_type = split_clf['X_test_type']
            y_train_type = split_clf['y_train_type']
            y_test_type = split_clf['y_test_type']
            cls_res = run_classification_rf(X_train_type, X_test_type, y_train_type, y_test_type, prep['type_encoder'])
            res['classification'] = cls_res
    except Exception as e:
        log.exception('Classification stage failed')
        res['classification'] = {'ok': False, 'error': str(e)}

    # regression (release_year)
    try:
        # choose target y_reg as year column
        year_col = prep['df']['year'] if 'year' in prep['df'].columns else None
        if year_col is None or pd.to_numeric(prep['df']['year'], errors='coerce').notna().sum() < 2:
            res['regression'] = {'ok': False, 'reason': 'Not enough numeric year values for regression'}
        else:
            y_reg = pd.to_numeric(prep['df']['year'], errors='coerce').fillna(prep['df']['year'].median()).to_numpy()
            split_reg = split_for_regression(prep['X_num_scaled'], y_reg)
            if split_reg.get('ok') is False:
                reason = split_reg.get('reason')
                res['regression'] = {'ok': False, 'reason': str(reason) if reason is not None else 'Insufficient features'}
            else:
                X_train_release_year = split_reg['X_train_release_year']
                X_test_release_year = split_reg['X_test_release_year']
                y_train_release_year = split_reg['y_train_release_year']
                y_test_release_year = split_reg['y_test_release_year']
                reg_res = run_regression_xgb(X_train_release_year, X_test_release_year, y_train_release_year, y_test_release_year)
                res['regression'] = reg_res
    except Exception as e:
        log.exception('Regression stage failed')
        res['regression'] = {'ok': False, 'error': str(e)}

    # clustering (listed_in) - no train/test
    try:
        cl_res = run_clustering_listed_in(prep['df'], prep['vect_listed'], prep['X_listed'])
        res['clustering'] = cl_res
    except Exception as e:
        log.exception('Clustering stage failed')
        res['clustering'] = {'ok': False, 'error': str(e)}

    # --- synthèse rapide ---
    try:
        summary = {}
        summary['n_samples'] = int(res.get('n_samples', 0))
        # classes
        try:
            classes = list(prep['type_encoder'].classes_)
            counts = pd.Series(prep['df']['type_raw']).fillna('Unknown').astype(str).value_counts().to_dict()
            summary['n_classes'] = len(classes)
            summary['class_distribution'] = counts
        except Exception:
            summary['n_classes'] = 0
            summary['class_distribution'] = {}
        # classification accuracy
        try:
            clf = res.get('classification', {})
            summary['classification_accuracy'] = float(clf.get('accuracy')) if clf and clf.get('ok') else None
        except Exception:
            summary['classification_accuracy'] = None
        # regression metrics
        try:
            reg = res.get('regression', {})
            if reg and reg.get('ok'):
                summary['regression_mse'] = reg.get('mse')
                summary['regression_r2'] = reg.get('r2')
                summary['regression_mae'] = reg.get('mae')
            else:
                summary['regression_mse'] = None
                summary['regression_r2'] = None
                summary['regression_mae'] = None
        except Exception:
            summary['regression_mse'] = None
            summary['regression_r2'] = None
            summary['regression_mae'] = None
        # clustering brief
        try:
            cl = res.get('clustering', {})
            summary['chosen_k'] = int(cl.get('chosen_k')) if cl and cl.get('chosen_k') is not None else None
            summary['clustering_has_plot'] = bool(cl.get('cluster_plot')) if cl else False
        except Exception:
            summary['chosen_k'] = None
            summary['clustering_has_plot'] = False
        res['summary'] = summary
    except Exception:
        log.exception('Failed to assemble summary')

    return res


if __name__ == '__main__':
    # smoke test local
    try:
        summary = analyze_from_dataframe()
        print('Summary:', summary)
    except Exception as e:
        print('Local run failed:', e)
