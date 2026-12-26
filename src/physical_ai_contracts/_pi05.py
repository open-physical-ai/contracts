"""Shared native Pi05 camera layout rule for the pinned LIBERO paths."""

from ._report import Finding

_LIBERO_CAMERAS = frozenset({"observation.images.image", "observation.images.image2"})
_PAD_PREFIX = "observation.images.empty_camera_"
_PAD_SLOT = f"{_PAD_PREFIX}0"


def _libero_padding(policy, slots) -> bool | None:
    """True for the declared one-pad layout, None for no declaration."""
    # PI05Config.validate_features generates this visual slot using image_resolution.
    features = policy.get("input_features")
    features = features if isinstance(features, dict) else {}
    numbered = {key for key in features if key.startswith(_PAD_PREFIX)}
    count = policy.get("empty_cameras", 0)
    if not numbered and type(count) is int and count == 0:
        return None
    resolution = policy.get("image_resolution", [224, 224])
    pad = features.get(_PAD_SLOT)
    return (
        _PAD_SLOT in slots
        and slots <= _LIBERO_CAMERAS | {_PAD_SLOT}
        and type(count) is int
        and count in (0, 1)
        and isinstance(resolution, list)
        and len(resolution) == 2
        and all(type(n) is int and n > 0 for n in resolution)
        and numbered == {_PAD_SLOT}
        and isinstance(pad, dict)
        and pad.get("shape") == [3, *resolution]
    )


def _padding_finding():
    return Finding(
        "fail",
        "unsupported_pi05_padding_layout",
        "config.json#/empty_cameras",
        "Unsupported Pi05 LIBERO camera padding layout",
        detail=f"Expected empty_cameras in (0, 1) and one visual slot {_PAD_SLOT} with shape [3, *image_resolution].",
        target="config.json#/input_features",
    )
