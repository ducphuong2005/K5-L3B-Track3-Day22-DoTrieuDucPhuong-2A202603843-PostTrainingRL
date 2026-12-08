import pytest

from submission.stretch.bonus_cpu import dr_grpo_loss, verify_net_quantity


@pytest.mark.parametrize(("text", "expected"), [
    ('{"net_quantity": 1}', 1.0),
    ('{"net_quantity": 1, "net_quantity": 1}', 0.0),
    ('{"net_quantity": true}', 0.0),
    ('{"net_quantity": 2}', 0.0),
    ('{"net_quantity": "1"}', 0.0),
    ('{"net_quantity": 1.0}', 0.0),
    ('{"net_quantity": 1} trailing', 0.0),
    ('[{"net_quantity": 1}]', 0.0),
])
def test_verify_net_quantity(text, expected):
    assert verify_net_quantity(text, 1) == expected


def test_dr_grpo_matches_hand_calculation():
    # A = (+0.5, -0.5). Kept token losses are -0.6, +0.4, +0.5.
    # Divide their sum by 2 completions × 4 token slots per completion.
    assert dr_grpo_loss(
        [1.0, 0.0], [[1.3, 1.0], [0.7, 1.0]], [[1, 0], [1, 1]], 2, 4,
    ) == pytest.approx(0.0375)
