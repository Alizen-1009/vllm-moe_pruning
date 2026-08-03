import torch

from vllm.models.deepseek_v4.nvidia.dynashape_runtime import apply_variable_k


def test_variable_k_marks_physically_skipped_slots() -> None:
    weights = torch.tensor([[0.9, 0.3, 0.2, 0.1]])
    ids = torch.tensor([[4, 3, 2, 1]])

    selected, selected_ids, k = apply_variable_k(weights, ids, tau=0.75, k_min=1)

    assert k.tolist() == [2]
    assert selected_ids.tolist() == [[4, 3, -1, -1]]
    torch.testing.assert_close(selected.sum(-1), weights.sum(-1))
    torch.testing.assert_close(selected[0, 2:], torch.zeros(2))


def test_fixed_k_is_exact_noop() -> None:
    weights = torch.tensor([[0.6, 0.4]])
    ids = torch.tensor([[9, 2]])

    actual_weights, actual_ids, k = apply_variable_k(
        weights, ids, tau=1.0, k_min=2
    )

    assert actual_weights.data_ptr() == weights.data_ptr()
    assert actual_ids.data_ptr() == ids.data_ptr()
    assert k.tolist() == [2]
