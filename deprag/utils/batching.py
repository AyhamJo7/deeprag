def rotating_batch_indices(step: int, batch_size: int, dataset_len: int) -> list[int]:
    """Indices of the batch for ``step``, walking the dataset and wrapping around.

    Consecutive steps get consecutive, non-overlapping slices until the dataset
    is exhausted, then the walk starts over.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if dataset_len <= 0:
        raise ValueError(f"dataset_len must be positive, got {dataset_len}")
    start = (step * batch_size) % dataset_len
    return [(start + offset) % dataset_len for offset in range(batch_size)]
