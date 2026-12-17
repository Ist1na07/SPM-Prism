"""SPM Prism: local osu!mania public difficulty estimates."""

__all__ = ["Scorer", "score", "score_text"]
__version__ = "0.2.0"


def score(path, rate=1.0):
    """Estimate the public rating of a 4K or 7K .osu file."""
    from ._scorer import default_scorer

    return default_scorer().score(path, rate)


def score_text(text, rate=1.0):
    """Estimate the public rating from the contents of a 4K or 7K .osu file."""
    from ._scorer import default_scorer

    return default_scorer().score_text(text, rate)


def __getattr__(name):
    if name == "Scorer":
        from ._scorer import Scorer

        return Scorer
    raise AttributeError(name)
