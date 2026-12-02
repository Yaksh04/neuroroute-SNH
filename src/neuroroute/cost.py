from .config import ModelConfig

_TOKENS_PER_MILLION = 1_000_000


def compute_cost(tokens_in: int, tokens_out: int, model: ModelConfig) -> float:
    """Return the USD cost of input and output tokens at the model's rates."""
    for name, count in (("tokens_in", tokens_in), ("tokens_out", tokens_out)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a non-negative integer")

    input_cost = tokens_in / _TOKENS_PER_MILLION * model.price_in_per_1m
    output_cost = tokens_out / _TOKENS_PER_MILLION * model.price_out_per_1m
    return input_cost + output_cost
