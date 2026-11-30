"""Exercise the search with feasible, infeasible and poor starting guesses."""
import pytest

from run_max_batch_search import find_max_batch


@pytest.mark.parametrize("maximum,initial", [(0, 16), (1, 1), (1, 32), (14, 14), (14, 16),
                                            (17, 16), (17, 17), (17, 128), (128, 1)])
def test_search_proves_both_sides_of_the_boundary(maximum, initial):
    tried = set()

    def evaluate(batch):
        assert batch > 0
        tried.add(batch)
        return {"fits_memory": batch <= maximum}

    largest, next_batch = find_max_batch(evaluate, initial)
    assert (largest, next_batch) == (maximum, maximum + 1)
    assert next_batch in tried
    if maximum > 0:
        assert maximum in tried
