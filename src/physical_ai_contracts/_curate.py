"""Plan and build curated ``physical_ai_contract`` README cards.

``analyze_curation`` inspects an artifact's native metadata and any existing
contract overlay, then proposes transparent, basis-labeled suggestions for
the semantic facts LeRobot cannot express natively. ``build_curated_card``
turns explicitly confirmed answers into a minimal, lossless ``README.md``
card whose ``semantic_contract`` check passes, and ``push_curated_card``
uploads only that card. Suggestions never silently become declarations: the
caller confirms every value.

Heuristics stay conservative: identity-gated profiles (LIBERO, ALOHA,
Unitree G1) fire only on positive identity evidence -- a declared dataset
identity, declared lineage, a native ``robot_type``, or corroborating
per-dimension names -- never on tensor shapes alone.
"""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ._contract import parse_contract, render_contract_overlay
from ._evidence import (
    ArtifactEvidence,
    ArtifactResolutionError,
    EvidenceView,
    MissingModelCardReader,
    parse_json,
    relative_path,
)
from ._export import _render_repo_card, _split_card
from ._hf import _MODEL_ID, _referenced_stats, resolve_hub_revision
from ._lerobot import (
    _DROID_DATASETS,
    _DROID_EXTERIOR_LEAVES,
    _DROID_WRIST_LEAVES,
    _LIBERO_DATASETS,
    _MAX_STATS_BYTES,
    _PRIMARY,
)
from ._lerobot import validate as _validate_native
from ._lerobot_ir import project_lerobot
from ._model import (
    SCHEMA_VERSION,
    CameraStream,
    DatasetDescriptor,
    DepthStream,
    ProjectedDescriptor,
    VectorStream,
)
from ._resolve import resolve_artifact
from .reports import ArtifactInput, ArtifactKind

__all__ = [
    "ContractAnswerError",
    "CuratedCardResult",
    "CurationPlan",
    "Suggestion",
    "analyze_curation",
    "build_curated_card",
    "push_curated_card",
]

# Findings that make confirmed answers unusable (specs/mappings/lerobot.md
# §4.4 rules 4-5). Everything else stays with the native checks.
_CONTRACT_CODES = frozenset(
    {
        "unknown_contract_key",
        "unsupported_contract_version",
        "malformed_contract",
        "contract_native_conflict",
    }
)
_HEX40 = re.compile(r"[a-fA-F0-9]{40}")
_MAX_REVISION_LOOKUPS = 16
_SDK_CAMEL = re.compile(r"k[A-Z][A-Za-z0-9]*")
_DECLARED_BASIS = "already declared in README.md#/physical_ai_contract"
_CATEGORY_ORDER = {"embodiment": 0, "rate_hz": 1, "streams": 2, "constraints": 3}
_CATEGORY_ORDER.update(
    {"revisions": 4, "derivations": 5, "precision": 6, "static_shapes": 7}
)

# The bounded metadata set the projection and validation consume; weights
# are never read. Referenced stats sidecars join the checkpoint set.
_METADATA_NAMES = {
    "dataset": ("meta/info.json", "meta/stats.json"),
    "checkpoint": (
        "config.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
        "train_config.json",
        "adapter_config.json",
    ),
}
_LATERAL_LOCATIONS = frozenset({"head", "wrist", "arm", "hand"})


@dataclass(frozen=True)
class Suggestion:
    """One proposed contract value with the evidence it rests on.

    ``path`` addresses the contract block (``embodiment``, ``rate_hz``,
    ``streams.<native feature key>``, ``constraints``,
    ``revisions.<locator>``, ``precision``, ``static_shapes``).
    ``declared`` marks values the artifact already declares; every
    heuristic suggestion carries an explicit ``basis``.
    """

    path: str
    value: object
    basis: str
    declared: bool = False


@dataclass(frozen=True)
class CurationPlan:
    """What an artifact declares today and what a curator could add.

    ``native`` is the artifact's current projection: native files merged
    with any existing ``physical_ai_contract`` overlay.
    """

    kind: ArtifactKind
    native: ProjectedDescriptor
    existing_contract: Mapping[str, object] | None
    suggestions: tuple[Suggestion, ...] = ()
    missing_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class CuratedCardResult:
    """A validated curated card and its minimized contract overlay."""

    card_text: str
    contract: dict[str, object]
    validation: dict[str, object]


class ContractAnswerError(ValueError):
    """Confirmed contract answers are invalid or conflict with native facts."""


def _yaml_module():
    try:
        import yaml
    except ImportError as exc:
        raise MissingModelCardReader(
            "Install the 'model-card' extra (PyYAML) to curate repository cards."
        ) from exc
    return yaml


# --- Staging -----------------------------------------------------------------


def _stage(view, kind, *, readme, model_card, listing, listing_complete, uri):
    """Freeze the bounded metadata documents into in-memory evidence."""
    documents: dict[str, object] = {}
    for name in _METADATA_NAMES[kind]:
        data = view.read(name)
        if data is not None:
            documents[name] = data
    if readme is not None:
        documents["README.md"] = readme
    if kind == "checkpoint":
        for sidecar in _referenced_stats(documents):
            try:
                data = view.read(sidecar, max_bytes=_MAX_STATS_BYTES)
            except (OSError, ValueError):
                continue  # Unavailable stats stay unknown, never fail the curation.
            if data is not None:
                documents[sidecar] = data
    return ArtifactEvidence(
        documents=documents,
        file_listing=listing,
        file_listing_complete=listing_complete and listing is not None,
        model_card=model_card,
        uri=uri,
    )


def _local_listing(root):
    """Relative file paths staged under a local root; paths only, never read.

    Symlinked directories are not descended (nothing outside the artifact
    root ever enters the listing); symlinked files are listed by name, and
    reads through them stay confined to the root by :class:`EvidenceView`.
    """
    files = []
    for current, _directories, filenames in os.walk(root, followlinks=False):
        base = Path(current).relative_to(root)
        prefix = "" if base == Path(".") else f"{base.as_posix()}/"
        for name in filenames:
            relative = prefix + name
            if relative_path(relative) is None:
                raise ValueError(
                    "Cannot stage a file listing for the local artifact: "
                    f"{relative!r} is not a listable relative file path."
                )
            files.append(relative)
    return files


def _resolve_and_stage(artifact, *, kind, offline):
    """Resolve the artifact and stage its metadata; no weight downloads."""
    root, hub = resolve_artifact(
        artifact, kind=kind, offline=offline, inspect_stats=True
    )
    view = EvidenceView(root)
    resolved_kind = hub.kind if hub is not None else kind
    if resolved_kind is None:
        candidates = [item for item, name in _PRIMARY.items() if view.knows_name(name)]
        if len(candidates) > 1:
            raise ValueError(
                "Cannot select a LeRobot layout; specify kind as checkpoint or dataset."
            )
        resolved_kind = candidates[0] if candidates else "checkpoint"
    source = (
        hub.evidence
        if hub is not None
        else (root if isinstance(root, ArtifactEvidence) else None)
    )
    readme = view.read("README.md")
    model_card = None
    if readme is None and view.root is None:
        model_card = view.evidence.model_card
    if view.root is not None:
        # A local directory stages its real file population so the curated
        # validation sees exactly what validate(local_dir) sees.
        listing = _local_listing(view.root)
        listing_complete = True
    else:
        listing = source.file_listing if source is not None else None
        listing_complete = source is not None and source.file_listing_complete
    staged = _stage(
        view,
        resolved_kind,
        readme=readme,
        model_card=model_card,
        listing=listing,
        listing_complete=listing_complete,
        uri=source.uri if source is not None else None,
    )
    return staged, resolved_kind, hub


def _replace_readme(staged, readme):
    return ArtifactEvidence(
        documents={**staged.documents, "README.md": readme},
        file_listing=staged.file_listing,
        file_listing_complete=staged.file_listing_complete,
        uri=staged.uri,
    )


def _render_markdown(front, body, newline):
    if not front:
        return body
    dumped = _yaml_module().safe_dump(
        front, sort_keys=False, allow_unicode=True, default_flow_style=False
    )
    if newline != "\n":
        dumped = dumped.replace("\n", newline)
    return f"---{newline}{dumped}---{newline}{body}"


def _strip_contract(staged):
    """The same evidence with any ``physical_ai_contract`` block removed."""
    readme = staged.documents.get("README.md")
    if readme is not None:
        front, body, newline = _split_card(readme)
        if "physical_ai_contract" not in front:
            return staged
        front = {
            key: value for key, value in front.items() if key != "physical_ai_contract"
        }
        return _replace_readme(staged, _render_markdown(front, body, newline))
    if staged.model_card is not None and "physical_ai_contract" in staged.model_card:
        stripped = {
            key: value
            for key, value in dict(staged.model_card).items()
            if key != "physical_ai_contract"
        }
        return ArtifactEvidence(
            documents=dict(staged.documents),
            file_listing=staged.file_listing,
            file_listing_complete=staged.file_listing_complete,
            model_card=stripped,
            uri=staged.uri,
        )
    return staged


def _existing_contract(staged):
    """The decoded ``physical_ai_contract`` block, when the card declares one."""
    card = EvidenceView(staged).read_model_card()
    if isinstance(card, Mapping):
        block = card.get("physical_ai_contract")
        return block if isinstance(block, Mapping) else None
    return None


# --- Missing-field and suggestion analysis -----------------------------------


def _streams_of(descriptor):
    if isinstance(descriptor, DatasetDescriptor):
        return descriptor.streams
    return {**descriptor.inputs, **descriptor.outputs}


def _embodiment_gaps(embodiment):
    return [
        name
        for name in ("platform", "variant", "morphology")
        if embodiment is None or getattr(embodiment, name) is None
    ]


def _vector_gaps(stream):
    """Contract-level semantic fields the vector stream does not establish."""
    resolved = stream.resolved_groups()
    carriers = resolved if resolved else [stream]
    gaps = []
    if not stream.groups:
        gaps.append("groups")
    if any(carrier.mode is None for carrier in carriers):
        gaps.append("mode")
    if any(carrier.unit is None for carrier in carriers):
        gaps.append("unit")
    for name in ("frame", "axis_convention", "role"):
        if getattr(stream, name) is None:
            gaps.append(name)
    return gaps


def _is_pad_slot(key):
    return "empty_camera" in key.rsplit(".", 1)[-1].lower()


def _camera_gaps(stream, key, cameras):
    if _is_pad_slot(key):
        return []  # An optional pad slot has no physical placement.
    gaps = []
    if stream.location is None:
        gaps.append("location")
    if stream.role is None and stream.location not in (None, "wrist"):
        gaps.append("role")
    if stream.side is None and stream.location in _LATERAL_LOCATIONS:
        peers = [
            peer
            for peer, other in cameras
            if peer != key and other.location == stream.location
        ]
        if peers:
            gaps.append("side")
    return gaps


def _unpinned_locator_types(
    descriptor,
    *,
    extra_models=(),
    extra_datasets=(),
    pinned=frozenset(),
):
    """Unpinned lineage/dependency locators paired with their Hub repo type."""
    seen: dict[str, str] = {}
    lineage = descriptor.lineage
    if lineage is not None:
        for ref in lineage.base_model:
            if ref.revision is None:
                seen.setdefault(ref.locator, "model")
        for ref in (*lineage.datasets, *lineage.source_datasets):
            if ref.revision is None:
                seen.setdefault(ref.locator, "dataset")
    for dep in getattr(descriptor, "load_dependencies", ()):
        if dep.revision is None:
            seen.setdefault(dep.locator, "model")
    for locator in extra_models:
        if locator not in pinned:
            seen.setdefault(locator, "model")
    for locator in extra_datasets:
        if locator not in pinned:
            seen.setdefault(locator, "dataset")
    return list(seen.items())


def _declared_suggestions(overlay):
    """Suggestions for the facts the existing overlay already declares."""
    out = []
    if "embodiment" in overlay:
        out.append(
            Suggestion("embodiment", overlay["embodiment"], _DECLARED_BASIS, True)
        )
    if "rate_hz" in overlay:
        out.append(Suggestion("rate_hz", overlay["rate_hz"], _DECLARED_BASIS, True))
    for key, value in overlay.get("streams", {}).items():
        out.append(Suggestion(f"streams.{key}", value, _DECLARED_BASIS, True))
    if "constraints" in overlay:
        out.append(
            Suggestion("constraints", overlay["constraints"], _DECLARED_BASIS, True)
        )
    for locator, sha in overlay.get("revisions", {}).items():
        out.append(Suggestion(f"revisions.{locator}", sha, _DECLARED_BASIS, True))
    for locator, operation in overlay.get("derivations", {}).items():
        out.append(
            Suggestion(f"derivations.{locator}", operation, _DECLARED_BASIS, True)
        )
    for key in ("precision", "static_shapes"):
        if key in overlay:
            out.append(Suggestion(key, overlay[key], _DECLARED_BASIS, True))
    return out


# Camera key-name hints (the mapping spec §2 "informal key names" gap).
_HEAD_STEREO = {
    "left": {
        "location": "head",
        "side": "left",
        "role": "ego",
        "group_id": "head_stereo",
        "group_role": "stereo_left",
    },
    "right": {
        "location": "head",
        "side": "right",
        "role": "ego",
        "group_id": "head_stereo",
        "group_role": "stereo_right",
    },
}
_PAD_SLOT = {"optional": True, "absent_behavior": "black_frame_mask"}
_KEY_HINTS = (
    ("agentview", {"location": "exterior", "role": "agentview"}),
    ("base_0_rgb", {"location": "exterior", "role": "agentview"}),
    ("exterior_image_1_left", {"location": "exterior", "role": "agentview"}),
    ("exterior_1_left", {"location": "exterior", "role": "agentview"}),
    ("exterior_image_2_left", {"location": "exterior", "role": "agentview"}),
    ("exterior_2_left", {"location": "exterior", "role": "agentview"}),
    ("wrist_image_left", {"location": "wrist"}),
    ("wrist_left", {"location": "wrist"}),
    ("cam_left_wrist", {"location": "wrist", "side": "left"}),
    ("left_wrist", {"location": "wrist", "side": "left"}),
    ("cam_right_wrist", {"location": "wrist", "side": "right"}),
    ("right_wrist", {"location": "wrist", "side": "right"}),
    ("cam_high", {"location": "exterior", "side": "center", "role": "high"}),
    ("cam_low", {"location": "exterior", "side": "center", "role": "low"}),
)


def _camera_hint(key):
    """The qualifier set a camera's key name encodes, if any."""
    leaf = key.rsplit(".", 1)[-1].lower()
    if _is_pad_slot(key):
        return _PAD_SLOT, (
            "the pad-slot key name matches the LeRobot pi0.5 empty-camera "
            "convention, which masks unbound slots with black frames"
        )
    if "left_high" in leaf:
        return _HEAD_STEREO["left"], (
            "the key name encodes the left eye of a stereo head pair "
            "(Unitree G1 head-camera convention)"
        )
    if "right_high" in leaf:
        return _HEAD_STEREO["right"], (
            "the key name encodes the right eye of a stereo head pair "
            "(Unitree G1 head-camera convention)"
        )
    for pattern, value in _KEY_HINTS:
        if pattern in leaf:
            return value, (
                f"the camera key name {key.rsplit('.', 1)[-1]!r} encodes its "
                "mounting in the LeRobot camera naming convention"
            )
    return None


def _hint_applies(stream, value):
    """Whether the hint fills an unset field without contradicting a declaration."""
    applies = False
    for name, target in value.items():
        if name == "optional":
            if stream.optional:
                return False  # Already optional; nothing to add.
            applies = True
            continue
        current = getattr(stream, name, None)
        if current == target:
            continue
        if current is not None:
            return False  # A different value is already declared.
        applies = True
    return applies


# Identity-gated profiles (specs/mappings/lerobot.md §5 worked examples).
_LIBERO_EMBODIMENT = {
    "platform": "franka_panda",
    "variant": "libero_panda",
    "morphology": "single_arm",
}
_LIBERO_BASIS = (
    "the LIBERO suite runs a Franka Panda in the LIBERO scene setup "
    "(specs/mappings/lerobot.md §5.1)"
)
_LIBERO_STATE = {
    "role": "proprioception",
    "frame": "base_link",
    "axis_convention": "ROS_FLU",
    "mode": "absolute",
    "groups": [
        {
            "name": "ee_position",
            "indices": "0..2",
            "quantity": "ee_position",
            "unit": "m",
        },
        {
            "name": "ee_orientation",
            "indices": "3..5",
            "quantity": "ee_orientation",
            "unit": "rad",
            "orientation": "axis_angle",
        },
        {
            "name": "gripper",
            "indices": "6..7",
            "quantity": "gripper_opening",
            "unit": "m",
        },
    ],
}
_LIBERO_STATE_BASIS = (
    "the pinned LIBERO absolute end-effector state conventions "
    "(specs/mappings/lerobot.md §5.1)"
)
_LIBERO_ACTION = {
    "role": "control_target",
    "frame": "base_link",
    "axis_convention": "ROS_FLU",
    "mode": "delta",
    "groups": [
        {
            "name": "ee_position",
            "indices": "0..2",
            "quantity": "ee_position",
            "unit": "m",
        },
        {
            "name": "ee_orientation",
            "indices": "3..5",
            "quantity": "ee_orientation",
            "unit": "rad",
            "orientation": "axis_angle",
        },
        {
            "name": "gripper",
            "indices": [6],
            "quantity": "gripper_opening",
            "unit": "normalized",
            "mode": "absolute",
            "gripper": "binary_neg1_pos1_open_low",
        },
    ],
}
_LIBERO_ACTION_BASIS = (
    "the pinned LIBERO delta end-effector action conventions "
    "(specs/mappings/lerobot.md §5.1)"
)
_LIBERO_CAMERAS = {
    "observation.images.image": (
        {"location": "exterior", "role": "agentview"},
        (
            "the pinned LIBERO layout: the agentview is "
            "observation.images.image (specs/mappings/lerobot.md §5.1)"
        ),
    ),
    "observation.images.image2": (
        {"location": "wrist"},
        (
            "the pinned LIBERO layout: the wrist view is "
            "observation.images.image2 (specs/mappings/lerobot.md §5.1)"
        ),
    ),
}
_LIBERO_CONSTRAINTS = [
    {
        "kind": "relative_to",
        "target": "action.ee_position",
        "reference": "observation.state.ee_position",
    }
]
_LIBERO_CONSTRAINT_BASIS = (
    "LIBERO delta actions decode against the current end-effector position "
    "(specs/mappings/lerobot.md §5.1)"
)
_LIBERO_RATE_BASIS = "LIBERO episodes run at 10 Hz (specs/mappings/lerobot.md §5.1)"

_ALOHA_EMBODIMENT = {
    "platform": "aloha",
    "variant": "aloha_static",
    "morphology": "bimanual",
}
_ALOHA_BASIS = (
    "robot_type 'aloha' with the 14 per-dimension motor names identifies "
    "the ALOHA bimanual station (specs/mappings/lerobot.md §5.2)"
)
_ALOHA_ARM_GROUPS = [
    {"name": "left_arm", "location": "arm", "side": "left", "indices": "0..5"},
    {
        "name": "left_gripper",
        "location": "gripper",
        "side": "left",
        "indices": [6],
        "quantity": "gripper_opening",
        "unit": "normalized",
    },
    {"name": "right_arm", "location": "arm", "side": "right", "indices": "7..12"},
    {
        "name": "right_gripper",
        "location": "gripper",
        "side": "right",
        "indices": [13],
        "quantity": "gripper_opening",
        "unit": "normalized",
    },
]
_ALOHA_EFFORT_GROUPS = [
    {"name": "left_arm", "location": "arm", "side": "left", "indices": "0..6"},
    {"name": "right_arm", "location": "arm", "side": "right", "indices": "7..13"},
]
_ALOHA_STREAMS = {
    "observation.state": {
        "role": "proprioception",
        "quantity": "joint_position",
        "unit": "rad",
        "mode": "absolute",
        "groups": _ALOHA_ARM_GROUPS,
    },
    "observation.effort": {
        "role": "effort_feedback",
        "quantity": "joint_effort",
        "unit": "N*m",
        "groups": _ALOHA_EFFORT_GROUPS,
    },
    "action": {
        "role": "control_target",
        "quantity": "joint_position",
        "unit": "rad",
        "mode": "absolute",
        "groups": _ALOHA_ARM_GROUPS,
    },
}

_G1_EMBODIMENT = {
    "platform": "unitree_g1",
    "variant": "g1_29dof_dex3_upper_body",
    "morphology": "humanoid_wbc",
    "symbol_namespace": "unitree_sdk_camel",
}
_G1_BASIS = (
    "robot_type 'Unitree_G1_Dex3' with the 28 Unitree SDK camelCase joint "
    "names identifies the G1 Dex3 upper-body setup "
    "(specs/mappings/lerobot.md §5.3)"
)
_G1_GROUPS = [
    {"name": "left_arm", "location": "arm", "side": "left", "indices": "0..6"},
    {"name": "right_arm", "location": "arm", "side": "right", "indices": "7..13"},
    {"name": "left_hand", "location": "hand", "side": "left", "indices": "14..20"},
    {"name": "right_hand", "location": "hand", "side": "right", "indices": "21..27"},
]
_G1_STREAMS = {
    "observation.state": {
        "role": "proprioception",
        "quantity": "joint_position",
        "unit": "rad",
        "mode": "absolute",
        "groups": _G1_GROUPS,
    },
    "action": {
        "role": "control_target",
        "quantity": "joint_position",
        "unit": "rad",
        "mode": "absolute",
        "groups": _G1_GROUPS,
    },
}


def _repo_id(descriptor):
    identity = descriptor.identity
    if identity is None or not isinstance(identity.locator, str):
        return None
    locator = identity.locator
    for prefix in ("hf://datasets/", "hf://models/"):
        if locator.startswith(prefix):
            return locator[len(prefix) :]
    return locator


def _channel_names(stream):
    return [
        channel.name
        for group in stream.groups
        for channel in group.channels
        if channel.name
    ]


def _libero_identity(descriptor):
    if isinstance(descriptor, DatasetDescriptor):
        return _repo_id(descriptor) in _LIBERO_DATASETS
    lineage = descriptor.lineage
    if lineage is None:
        return False
    locators = {ref.locator for ref in lineage.base_model} | {
        ref.locator for ref in lineage.datasets
    }
    if not locators & _LIBERO_DATASETS:
        return False
    return any(
        isinstance(stream, VectorStream) and stream.width == 8
        for stream in descriptor.inputs.values()
    ) and any(
        isinstance(stream, VectorStream) and stream.width == 7
        for stream in descriptor.outputs.values()
    )


def _motor_named_identity(descriptor, width, platforms, name_check):
    embodiment = descriptor.embodiment
    if embodiment is None or embodiment.platform not in platforms:
        return False
    return any(
        isinstance(stream, VectorStream)
        and stream.width == width
        and len(names := _channel_names(stream)) == width
        and all(name_check(name) for name in names)
        for stream in _streams_of(descriptor).values()
    )


_DROID_EMBODIMENT = {
    "platform": "franka_panda",
    "variant": "droid_fr3",
    "end_effector": "robotiq_2f_85",
    "morphology": "single_arm",
}
_DROID_BASIS = (
    "the DROID platform pairs a 7-DoF Franka arm with a Robotiq 2F-85 "
    "gripper (specs/mappings/lerobot.md §5.4)"
)
_DROID_RATE_BASIS = (
    "DROID trajectories and policies run at 15 Hz (specs/mappings/lerobot.md §5.4)"
)
_DROID_STATE = {
    "role": "proprioception",
    "mode": "absolute",
    "groups": [
        {
            "name": "arm_joints",
            "indices": "0..6",
            "quantity": "joint_position",
            "unit": "rad",
        },
        {
            "name": "gripper",
            "indices": [7],
            "quantity": "gripper_opening",
            "unit": "normalized",
            "gripper": "continuous_0_1_open_low",
        },
    ],
}
_DROID_STATE_BASIS = (
    "DROID 8-dim joint state: 7 arm joint positions (rad) + 1 Robotiq gripper "
    "position (0=open, 1=closed; specs/mappings/lerobot.md §5.4)"
)
_DROID_ACTION = {
    "role": "control_target",
    "mode": "absolute",
    "groups": [
        {
            "name": "arm_joints",
            "indices": "0..6",
            "quantity": "joint_position",
            "unit": "rad",
        },
        {
            "name": "gripper",
            "indices": [7],
            "quantity": "gripper_opening",
            "unit": "normalized",
            "gripper": "binary_0_1_open_low",
        },
    ],
}
_DROID_ACTION_BASIS = (
    "DROID absolute joint-position convention (PolaRiS / RoboLab / OpenPI "
    "pi05_droid_jointpos; edit to quantity: joint_velocity, unit: rad/s if "
    "this artifact outputs joint velocities — specs/mappings/lerobot.md §5.4)"
)


def _droid_identity(descriptor):
    streams = _streams_of(descriptor)
    has_state8 = any(
        isinstance(stream, VectorStream) and stream.width == 8
        for key, stream in streams.items()
        if key == "observation.state"
    )
    if isinstance(descriptor, DatasetDescriptor):
        if _repo_id(descriptor) in _DROID_DATASETS:
            return True
    else:
        lineage = descriptor.lineage
        if lineage is not None:
            locators = {ref.locator for ref in lineage.base_model} | {
                ref.locator for ref in lineage.datasets
            }
            if locators & _DROID_DATASETS and has_state8:
                return True
    cam_leaves = {
        key.rsplit(".", 1)[-1].lower()
        for key, stream in streams.items()
        if isinstance(stream, (CameraStream, DepthStream))
    }
    return bool(
        has_state8
        and (cam_leaves & _DROID_EXTERIOR_LEAVES)
        and (cam_leaves & _DROID_WRIST_LEAVES)
    )


def _has_constraint(descriptor, predicate):
    return any(predicate(constraint) for constraint in descriptor.constraints)


def _suggest_vector(streams, key, value, basis, out):
    stream = streams.get(key)
    if isinstance(stream, VectorStream) and _vector_gaps(stream):
        out.append(Suggestion(f"streams.{key}", value, basis))


def _profile_suggestions(descriptor, kind, missing):
    """Identity-gated suggestions for still-missing semantics."""
    streams = _streams_of(descriptor)
    cameras = [
        (key, stream)
        for key, stream in streams.items()
        if isinstance(stream, (CameraStream, DepthStream))
    ]
    suggestions: list[Suggestion] = []

    if _libero_identity(descriptor):
        if _embodiment_gaps(descriptor.embodiment):
            suggestions.append(
                Suggestion("embodiment", _LIBERO_EMBODIMENT, _LIBERO_BASIS)
            )
        if kind == "checkpoint" and "rate_hz" in missing:
            suggestions.append(Suggestion("rate_hz", 10, _LIBERO_RATE_BASIS))
        for key, (value, basis) in _LIBERO_CAMERAS.items():
            stream = streams.get(key)
            if (
                isinstance(stream, (CameraStream, DepthStream))
                and _camera_gaps(stream, key, cameras)
                and _hint_applies(stream, value)
            ):
                suggestions.append(Suggestion(f"streams.{key}", value, basis))
        _suggest_vector(
            streams,
            "observation.state",
            _LIBERO_STATE,
            _LIBERO_STATE_BASIS,
            suggestions,
        )
        _suggest_vector(
            streams, "action", _LIBERO_ACTION, _LIBERO_ACTION_BASIS, suggestions
        )
        if not _has_constraint(
            descriptor,
            lambda c: (
                c.kind == "relative_to"
                and c.target == "action.ee_position"
                and c.reference == "observation.state.ee_position"
            ),
        ):
            suggestions.append(
                Suggestion("constraints", _LIBERO_CONSTRAINTS, _LIBERO_CONSTRAINT_BASIS)
            )
    elif _droid_identity(descriptor):
        if _embodiment_gaps(descriptor.embodiment):
            suggestions.append(
                Suggestion("embodiment", _DROID_EMBODIMENT, _DROID_BASIS)
            )
        if kind == "checkpoint" and "rate_hz" in missing:
            suggestions.append(Suggestion("rate_hz", 15, _DROID_RATE_BASIS))
        _suggest_vector(
            streams,
            "observation.state",
            _DROID_STATE,
            _DROID_STATE_BASIS,
            suggestions,
        )
        action_stream = streams.get("action")
        if isinstance(action_stream, VectorStream) and action_stream.width == 8:
            _suggest_vector(
                streams,
                "action",
                _DROID_ACTION,
                _DROID_ACTION_BASIS,
                suggestions,
            )
    elif _motor_named_identity(descriptor, 14, ("aloha",), str.__instancecheck__):
        if _embodiment_gaps(descriptor.embodiment):
            suggestions.append(
                Suggestion("embodiment", _ALOHA_EMBODIMENT, _ALOHA_BASIS)
            )
        for key, value in _ALOHA_STREAMS.items():
            _suggest_vector(streams, key, value, _ALOHA_BASIS, suggestions)
    elif _motor_named_identity(
        descriptor,
        28,
        ("Unitree_G1_Dex3", "unitree_g1"),
        lambda name: bool(_SDK_CAMEL.fullmatch(name)),
    ):
        if _embodiment_gaps(descriptor.embodiment):
            suggestions.append(Suggestion("embodiment", _G1_EMBODIMENT, _G1_BASIS))
        for key, value in _G1_STREAMS.items():
            _suggest_vector(streams, key, value, _G1_BASIS, suggestions)
    return suggestions


def _known_revisions(documents):
    """Locator-to-SHA pins declared in native metadata documents."""
    sources = (
        (
            "train_config.json",
            (
                ("policy", "pretrained_path", "pretrained_revision"),
                ("dataset", "repo_id", "revision"),
            ),
        ),
        ("config.json", ((None, "pretrained_path", "pretrained_revision"),)),
        ("adapter_config.json", ((None, "base_model_name_or_path", "revision"),)),
    )
    pins: dict[str, tuple[str, str]] = {}
    for name, fields in sources:
        raw = documents.get(name)
        if raw is None:
            continue
        try:
            data = parse_json(raw if isinstance(raw, (bytes, bytearray)) else str(raw))
        except (TypeError, ValueError, RecursionError):
            continue  # The native projection already reports malformed metadata.
        if not isinstance(data, dict):
            continue
        for container, locator_key, revision_key in fields:
            node = data if container is None else data.get(container)
            if not isinstance(node, dict):
                continue
            locator = node.get(locator_key)
            revision = node.get(revision_key)
            if (
                isinstance(locator, str)
                and isinstance(revision, str)
                and _HEX40.fullmatch(revision)
                and locator not in pins
            ):
                pins[locator] = (revision, f"{name}#/{revision_key}")
    return pins


def _revision_suggestions(
    descriptor,
    staged,
    unpinned_typed,
    *,
    resolve_hub: bool = False,
    endpoint: str | None = None,
    offline: bool = False,
):
    pins = _known_revisions(staged.documents)
    self_repo = _repo_id(descriptor)
    self_rev = descriptor.identity.revision if descriptor.identity is not None else None
    remaining = _MAX_REVISION_LOOKUPS
    out = []
    for locator, repo_type in unpinned_typed:
        if locator in pins:
            sha, source = pins[locator]
            out.append(
                Suggestion(
                    f"revisions.{locator}",
                    sha,
                    f"{source} declares commit {sha[:12]} for this locator",
                )
            )
        elif (
            self_repo is not None
            and locator == self_repo
            and isinstance(self_rev, str)
            and _HEX40.fullmatch(self_rev)
        ):
            out.append(
                Suggestion(
                    f"revisions.{locator}",
                    self_rev,
                    f"resolved revision {self_rev[:12]} of the inspected source artifact",
                )
            )
        elif resolve_hub and remaining > 0:
            if not _MODEL_ID.fullmatch(locator) or any(
                part in {".", ".."} for part in locator.split("/")
            ):
                continue
            remaining -= 1
            lookup = resolve_hub_revision(
                locator, repo_type=repo_type, endpoint=endpoint, offline=offline
            )
            if lookup is not None:
                origin = (
                    "cached Hugging Face Hub HEAD"
                    if lookup.source == "cache"
                    else "current Hugging Face Hub HEAD"
                )
                alias = (
                    f" (alias for {lookup.canonical_repo_id})"
                    if lookup.canonical_repo_id and lookup.canonical_repo_id != locator
                    else ""
                )
                out.append(
                    Suggestion(
                        f"revisions.{locator}",
                        lookup.commit,
                        f"{origin} {lookup.commit[:12]} for {repo_type} "
                        f"{locator!r}{alias} (unverified against "
                        "training/derivation time — confirm before pinning)",
                    )
                )
    return out


def _derivation_suggestions(descriptor, extra_source_datasets=()):
    lineage = descriptor.lineage
    self_repo = _repo_id(descriptor)
    declared_ops = (
        {ref.locator for ref in lineage.derived_from if ref.operation is not None}
        if lineage is not None
        else set()
    )
    sources: list[str] = []
    if lineage is not None:
        sources.extend(ref.locator for ref in lineage.source_datasets)
    for locator in extra_source_datasets:
        if isinstance(locator, str) and locator.strip() and locator not in sources:
            sources.append(locator.strip())
    out = []
    for locator in sources:
        if locator not in declared_ops:
            operation = "duplication" if locator == self_repo else "curation"
            out.append(
                Suggestion(
                    f"derivations.{locator}",
                    operation,
                    "record how this dataset derives from source_datasets "
                    "(duplication, curation, augmentation, or conversion; "
                    "specs/mappings/lerobot.md §4.2)",
                )
            )
    return out


def _category(path):
    for category in _CATEGORY_ORDER:
        if path == category or path.startswith(f"{category}."):
            return category
    return path


def _merge_suggestion(by_path, suggestion):
    """Add a suggestion without ever duplicating a path or a declaration.

    A mapping-valued newcomer for a block that already has a suggestion
    splits into per-subfield suggestions for the keys the existing value
    does not carry, so accepting a suggestion never overwrites an
    established declaration and skipping one never drops it. List values
    (constraints) merge additively with both bases noted.
    """
    existing = by_path.get(suggestion.path)
    if existing is None:
        by_path[suggestion.path] = suggestion
        return
    if isinstance(existing.value, Mapping) and isinstance(suggestion.value, Mapping):
        for key, value in suggestion.value.items():
            if key not in existing.value:
                _merge_suggestion(
                    by_path,
                    Suggestion(f"{suggestion.path}.{key}", value, suggestion.basis),
                )
        return
    if isinstance(existing.value, list) and isinstance(suggestion.value, list):
        additions = [entry for entry in suggestion.value if entry not in existing.value]
        if not additions:
            return
        basis = (
            existing.basis
            if existing.basis == suggestion.basis
            else f"{existing.basis}; {suggestion.basis}"
        )
        by_path[suggestion.path] = Suggestion(
            suggestion.path, [*existing.value, *additions], basis, existing.declared
        )
        return
    if existing.value != suggestion.value:
        by_path[suggestion.path] = suggestion


def analyze_curation(
    artifact: ArtifactInput,
    *,
    kind: ArtifactKind | None = None,
    offline: bool = False,
    base_model=None,
    datasets=None,
    source_datasets=None,
    resolve_revisions: bool | None = None,
) -> CurationPlan:
    """Analyze an artifact and propose confirmed-answer suggestions.

    Resolves and projects the artifact (no weight downloads), then reports
    the semantic facts LeRobot cannot express natively as ``missing_fields``
    and transparent, basis-labeled ``suggestions``. Existing
    ``physical_ai_contract`` declarations reappear as ``declared=True``
    suggestions so a curator can edit or drop them; heuristics fire only for
    still-missing fields and never contradict established declarations.

    ``resolve_revisions`` controls best-effort Hub HEAD commit lookups for
    unpinned ``<org>/<name>`` locators. When omitted (``None``), lookups run
    automatically for ``hf://`` artifacts (using the local Hub cache when
    ``offline=True``) and stay disabled for local paths and in-memory
    evidence.
    """
    staged, resolved_kind, hub = _resolve_and_stage(
        artifact, kind=kind, offline=offline
    )
    merged = project_lerobot(staged, kind=resolved_kind)
    descriptor = merged.descriptor
    plan_kind = "dataset" if isinstance(descriptor, DatasetDescriptor) else "checkpoint"
    existing = _existing_contract(staged)
    native_only = project_lerobot(_strip_contract(staged), kind=resolved_kind)
    overlay = render_contract_overlay(descriptor, native=native_only.descriptor)

    suggestions_by_path: dict[str, Suggestion] = {
        suggestion.path: suggestion for suggestion in _declared_suggestions(overlay)
    }
    missing: list[str] = [
        *(f"embodiment.{name}" for name in _embodiment_gaps(descriptor.embodiment)),
    ]
    streams = _streams_of(descriptor)
    cameras = [
        (key, stream)
        for key, stream in streams.items()
        if isinstance(stream, (CameraStream, DepthStream))
    ]
    for key, stream in streams.items():
        if isinstance(stream, (CameraStream, DepthStream)):
            gaps = _camera_gaps(stream, key, cameras)
        elif isinstance(stream, VectorStream):
            gaps = _vector_gaps(stream)
        else:
            gaps = []
        missing.extend(f"streams.{key}.{gap}" for gap in gaps)
    if plan_kind == "checkpoint":
        rates = {
            stream.temporal.rate_hz
            for stream in streams.values()
            if stream.temporal is not None and stream.temporal.rate_hz is not None
        }
        if not rates:
            missing.append("rate_hz")
    extra_sources = [
        item.strip()
        for item in (source_datasets or ())
        if isinstance(item, str) and item.strip()
    ]
    extra_models: list[str] = []
    if isinstance(base_model, str) and base_model.strip():
        extra_models.append(base_model.strip())
    elif base_model:
        extra_models.extend(
            item.strip()
            for item in base_model
            if isinstance(item, str) and item.strip()
        )
    extra_datasets: list[str] = [
        item.strip()
        for item in (datasets or ())
        if isinstance(item, str) and item.strip()
    ]
    extra_datasets.extend(extra_sources)

    pinned = set()
    if descriptor.lineage is not None:
        for ref in (
            *descriptor.lineage.base_model,
            *descriptor.lineage.datasets,
            *descriptor.lineage.source_datasets,
        ):
            if ref.revision is not None:
                pinned.add(ref.locator)
    for dep in getattr(descriptor, "load_dependencies", ()):
        if dep.revision is not None:
            pinned.add(dep.locator)
    unpinned_typed = _unpinned_locator_types(
        descriptor,
        extra_models=extra_models,
        extra_datasets=extra_datasets,
        pinned=pinned,
    )
    missing.extend(f"revisions.{locator}" for locator, _ in unpinned_typed)

    derivation_suggestions = _derivation_suggestions(descriptor, extra_sources)
    missing.extend(suggestion.path for suggestion in derivation_suggestions)

    # Camera key-name hints fill gaps no declaration has covered yet.
    for key, stream in cameras:
        hint = _camera_hint(key)
        if hint is not None and _hint_applies(stream, hint[0]):
            _merge_suggestion(
                suggestions_by_path, Suggestion(f"streams.{key}", hint[0], hint[1])
            )
            for name in hint[0]:
                current = (
                    stream.optional
                    if name == "optional"
                    else getattr(stream, name, None)
                )
                if current is None or (name == "optional" and not current):
                    missing.append(f"streams.{key}.{name}")

    # Stereo head pairs discovered through the key-name hints bind atomically.
    lefts = [
        key
        for key, stream in cameras
        if (hint := _camera_hint(key)) is not None
        and hint[0].get("group_role") == "stereo_left"
        and _hint_applies(stream, hint[0])
    ]
    rights = [
        key
        for key, stream in cameras
        if (hint := _camera_hint(key)) is not None
        and hint[0].get("group_role") == "stereo_right"
        and _hint_applies(stream, hint[0])
    ]
    if (
        len(lefts) == 1
        and len(rights) == 1
        and not _has_constraint(
            descriptor,
            lambda c: (
                c.kind == "sensor_group"
                and lefts[0] in (c.streams or ())
                and rights[0] in (c.streams or ())
            ),
        )
    ):
        _merge_suggestion(
            suggestions_by_path,
            Suggestion(
                "constraints",
                [
                    {
                        "kind": "sensor_group",
                        "group_id": "head_stereo",
                        "streams": [lefts[0], rights[0]],
                    }
                ],
                "the two head cameras form a calibrated stereo rig and must "
                "bind atomically (specs/semantic-model.md §4.2)",
            ),
        )
        missing.append("constraints")

    for suggestion in _profile_suggestions(descriptor, plan_kind, missing):
        _merge_suggestion(suggestions_by_path, suggestion)
    if (
        any(
            s.path == "constraints" and not s.declared
            for s in suggestions_by_path.values()
        )
        and "constraints" not in missing
    ):
        missing.append("constraints")
    should_resolve_revisions = (
        hub is not None if resolve_revisions is None else bool(resolve_revisions)
    )
    for suggestion in _revision_suggestions(
        descriptor,
        staged,
        unpinned_typed,
        resolve_hub=should_resolve_revisions,
        endpoint=hub.endpoint if hub is not None else None,
        offline=offline,
    ):
        _merge_suggestion(suggestions_by_path, suggestion)
    for suggestion in derivation_suggestions:
        _merge_suggestion(suggestions_by_path, suggestion)

    # Display order: declared facts first, then heuristics grouped by
    # category; missing fields dedupe to their first occurrence.
    suggestions = list(suggestions_by_path.values())
    declared_suggestions = [s for s in suggestions if s.declared]
    heuristic_suggestions = [s for s in suggestions if not s.declared]
    heuristic_suggestions.sort(key=lambda s: _CATEGORY_ORDER.get(_category(s.path), 9))
    missing = list(dict.fromkeys(missing))

    return CurationPlan(
        plan_kind,
        merged,
        existing,
        (*declared_suggestions, *heuristic_suggestions),
        tuple(missing),
    )


# --- Building and pushing ----------------------------------------------------


def _format_findings(findings):
    seen = set()
    lines = []
    for finding in findings:
        key = (finding.code, finding.source, finding.summary)
        if key in seen:
            continue
        seen.add(key)
        line = f"{finding.source}: {finding.summary}"
        if finding.detail:
            line += f" ({finding.detail})"
        lines.append(f"{line} [{finding.code}]")
    return "Confirmed contract answers are invalid:\n  - " + "\n  - ".join(lines)


def build_curated_card(
    artifact: ArtifactInput,
    contract_answers: Mapping[str, object],
    *,
    kind: ArtifactKind | None = None,
    base_model=None,
    base_model_relation=None,
    datasets=None,
    source_datasets=None,
    license=None,
    tags=None,
    offline: bool = False,
) -> CuratedCardResult:
    """Build a minimal, validated ``README.md`` card from confirmed answers.

    The answers are the complete confirmed ``physical_ai_contract`` block
    (``schema_version`` defaults to ``"0.1.0"``); existing declarations the
    answers do not repeat are dropped. The emitted overlay is minimized
    against the artifact's native files so structural facts and §4.3
    defaults are never duplicated, and the returned ``validation`` proves
    the staged curated artifact's ``semantic_contract`` check passes.

    Raises :class:`ContractAnswerError` when the answers are invalid or
    conflict with native declarations, listing every finding.
    """
    if not isinstance(contract_answers, Mapping):
        raise ContractAnswerError(
            "Contract answers must be a mapping of physical_ai_contract fields."
        )
    answers = dict(contract_answers)
    answers.setdefault("schema_version", SCHEMA_VERSION)
    overlay, parse_findings = parse_contract(answers)
    problems = [f for f in parse_findings if f.status == "fail"]
    if overlay is None:
        raise ContractAnswerError(_format_findings(problems))

    staged, resolved_kind, _ = _resolve_and_stage(artifact, kind=kind, offline=offline)
    render_kwargs = {
        "kind": resolved_kind,
        "base_model": base_model,
        "base_model_relation": base_model_relation,
        "datasets": datasets,
        "source_datasets": source_datasets,
        "license": license,
        "tags": tags,
        "offline": offline,
    }
    card = _render_repo_card(staged, contract=answers, **render_kwargs)
    merged = project_lerobot(_replace_readme(staged, card), kind=resolved_kind)
    problems.extend(
        finding
        for finding in merged.findings
        if finding.status == "fail" and finding.code in _CONTRACT_CODES
    )
    if problems:
        raise ContractAnswerError(_format_findings(problems))

    native_only = project_lerobot(_strip_contract(staged), kind=resolved_kind)
    minimal = render_contract_overlay(merged.descriptor, native=native_only.descriptor)
    final_card = _render_repo_card(staged, contract=minimal, **render_kwargs)
    validation = _validate_native(
        _replace_readme(staged, final_card), kind=resolved_kind
    )
    semantic = next(
        (c for c in validation["checks"] if c["check_id"] == "semantic_contract"),
        None,
    )
    if semantic is None:
        raise ContractAnswerError(
            "The curated card does not declare a readable physical_ai_contract block."
        )
    failures = [
        finding
        for finding in semantic["findings"]
        if finding["status"] == "fail" and finding["code"] in _CONTRACT_CODES
    ]
    if failures:
        raise ContractAnswerError(
            "The minimized contract conflicts with native metadata:\n  - "
            + "\n  - ".join(
                f"{f['source']}: {f['message']} [{f['code']}]" for f in failures
            )
        )
    return CuratedCardResult(final_card, minimal, validation)


def push_curated_card(
    repo_id: str,
    card_text: str,
    *,
    kind: ArtifactKind,
    commit_message: str = "Update README.md with physical_ai_contract metadata",
    revision: str | None = None,
    api: object | None = None,
) -> str:
    """Upload only the curated ``README.md`` and return the commit URL.

    ``api`` accepts an injected ``HfApi`` for offline testing; without it,
    ``huggingface_hub`` is imported on first use (the ``hf`` extra). The
    repository ID must be a standard ``<org>/<name>`` without ``@revision``;
    pass a branch through ``revision`` instead. Weights are never touched.
    """
    if kind not in ("checkpoint", "dataset"):
        raise ValueError("kind must be 'checkpoint' or 'dataset'.")
    if (
        not isinstance(repo_id, str)
        or "@" in repo_id
        or not _MODEL_ID.fullmatch(repo_id)
    ):
        raise ValueError(
            "Expected a Hugging Face '<org>/<name>' repository ID without "
            f"'@revision' (pass a branch via the revision argument), got {repo_id!r}."
        )
    if not isinstance(card_text, str) or not card_text.strip():
        raise ValueError("card_text must be the rendered README.md content.")
    if not isinstance(commit_message, str) or not commit_message.strip():
        raise ValueError("commit_message must be a nonempty string.")
    if api is None:
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise ArtifactResolutionError(
                "Install the 'hf' extra to push curated cards to the Hugging Face Hub."
            ) from exc
        api = HfApi()
    repo_type = "dataset" if kind == "dataset" else "model"
    try:
        result = api.upload_file(
            path_or_fileobj=card_text.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message=commit_message,
            revision=revision,
        )
    except Exception as exc:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        if status == 403:
            raise ArtifactResolutionError(
                f"Could not upload README.md to {repo_id!r} (403 Forbidden): "
                "check token write permissions or unset a read-only HF_TOKEN."
            ) from exc
        if status == 404:
            raise ArtifactResolutionError(
                f"Could not upload README.md to {repo_id!r} (404 Not Found): "
                f"confirm the {repo_type} repository exists and you have access."
            ) from exc
        if isinstance(exc, OSError) or status is not None:
            raise ArtifactResolutionError(
                f"Could not upload README.md to {repo_id!r}: {exc}"
            ) from exc
        raise
    # huggingface_hub >= 0.32 returns a CommitInfo; older versions and
    # injected fakes return the commit URL (or something str()-able).
    commit_url = getattr(result, "commit_url", None)
    return commit_url if isinstance(commit_url, str) else str(result)
