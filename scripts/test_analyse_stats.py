# Petit test pour advanced.analyse_stats.compute_edf
from advanced import analyse_stats


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol


def test_compute_edf_basic():
    vals = [1, 2, 2, 3]
    x, edf = analyse_stats.compute_edf(vals)
    # uniq x should be [1,2,3]
    assert list(x) == [1, 2, 3], f"unexpected x: {x}"
    # edf should be [1/4, 3/4, 1.0]
    assert approx(edf[0], 0.25)
    assert approx(edf[1], 0.75)
    assert approx(edf[2], 1.0)
    print('test_compute_edf_basic: OK')


def test_compute_edf_empty():
    try:
        analyse_stats.compute_edf([])
    except ValueError:
        print('test_compute_edf_empty: OK')
        return
    raise AssertionError('compute_edf([]) should raise ValueError')


if __name__ == '__main__':
    test_compute_edf_basic()
    test_compute_edf_empty()
    print('ALL TESTS PASSED')

