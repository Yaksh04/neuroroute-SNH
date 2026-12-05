import json


def read_json_object(text: str) -> dict[str, object] | None:
    try:
        response = json.loads(text, object_pairs_hook=unique_keys)
    except (ValueError, RecursionError):
        return None
    return response if isinstance(response, dict) else None


def unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Response JSON must use unique keys")
    return result


def read_score(value: object) -> float | None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 1
    ):
        return None
    return float(value)
