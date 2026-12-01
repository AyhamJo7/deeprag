import pytest

from deprag.utils.batching import rotating_batch_indices


def test_consecutive_steps_get_different_batches():
    # Regression: train_agent used to select range(batch_size) on every step,
    # so PPO trained on the same first examples forever.
    assert rotating_batch_indices(0, 4, 100) == [0, 1, 2, 3]
    assert rotating_batch_indices(1, 4, 100) == [4, 5, 6, 7]
    assert rotating_batch_indices(2, 4, 100) == [8, 9, 10, 11]


def test_walk_covers_the_dataset_before_repeating():
    seen = [i for step in range(5) for i in rotating_batch_indices(step, 4, 20)]
    assert sorted(seen) == list(range(20))


def test_wraps_around_the_end_of_the_dataset():
    assert rotating_batch_indices(2, 4, 10) == [8, 9, 0, 1]


def test_batch_larger_than_dataset_stays_in_range():
    indices = rotating_batch_indices(3, 8, 3)
    assert len(indices) == 8
    assert all(0 <= i < 3 for i in indices)


@pytest.mark.parametrize(("batch_size", "dataset_len"), [(0, 10), (-1, 10), (4, 0)])
def test_invalid_sizes_raise(batch_size, dataset_len):
    with pytest.raises(ValueError):
        rotating_batch_indices(0, batch_size, dataset_len)
