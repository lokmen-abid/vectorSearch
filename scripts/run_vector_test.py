import traceback
from advanced.vector_service import search_similar

try:
    print('Calling search_similar("sports", k=5)')
    res = search_similar('sports', 5)
    print('RESULT COUNT:', len(res))
    for i, r in enumerate(res[:3]):
        print(i, 'score=', r.get('score'))
    print('\nDiagnostics:')
    try:
        print('_backend =', getattr(search_similar, '_backend', None))
        print('_variant_used =', getattr(search_similar, '_variant_used', None))
        print('_last_atlas_error =', getattr(search_similar, '_last_atlas_error', None))
        print('_last_pipeline =', getattr(search_similar, '_last_pipeline', None))
    except Exception as e:
        print('Error reading diagnostics:', e)
except Exception:
    traceback.print_exc()

