"""Các bài bonus S3 và S4."""

import json

from rlvr.objectives import clipped_token_loss, group_advantages


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Khóa trùng: {key}")
        result[key] = value
    return result


def verify_net_quantity(text: str, answer: int) -> float:
    """Chấm một JSON object chỉ chứa net_quantity kiểu số nguyên."""
    if not isinstance(text, str) or type(answer) is not int:
        return 0.0
    try:
        value = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(value, dict) or value.keys() != {"net_quantity"}:
        return 0.0
    quantity = value["net_quantity"]
    return float(type(quantity) is int and quantity == answer)


def dr_grpo_loss(rewards, ratios, mask, group_size: int, max_completion_length: int) -> float:
    """Tính clipped policy loss của Dr. GRPO cho một batch."""
    if type(max_completion_length) is not int or max_completion_length < 1:
        raise ValueError("Giới hạn độ dài phải là số nguyên dương.")
    advantages, _ = group_advantages(rewards, group_size, scale="none")
    total = 0.0
    for advantage, token_ratios, token_mask in zip(advantages, ratios, mask, strict=True):
        if len(token_ratios) > max_completion_length:
            raise ValueError("Hàng token vượt quá giới hạn độ dài.")
        for ratio, keep in zip(token_ratios, token_mask, strict=True):
            if type(keep) is not int or keep not in (0, 1):
                raise ValueError("Mask chỉ nhận số nguyên 0 hoặc 1.")
            if keep:
                total += clipped_token_loss(ratio, advantage)
    return total / (len(advantages) * max_completion_length) if advantages else 0.0
