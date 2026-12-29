# Finding Codes Reference

**Status:** Non-normative, version-scoped reference (tested against `src/physical_ai_contracts/`).

Consumers should gate on [`status`](status-semantics.md) (`pass`, `fail`, `unknown`, `not_applicable`) and use `check["check_id"]` when a coarse check-family key is needed (for example, an adapter's `message_code`). Individual `finding["code"]` strings remain free to evolve across `0.x` releases.

---

## 1. Shared Evidence and Semantic IR Codes

These codes appear across `validate`, `describe`, and `check_compatibility` when the library reads metadata, parses a `physical_ai_contract` overlay, or matches descriptors.

### Local staging & snapshot layout
| Code | Typical status | Trigger |
| --- | --- | --- |
| `local_evidence_gap` | `unknown` | A staged path exists in the listing, but local bytes are missing or unreadable (for example, an evicted HF cache blob). |
| `snapshot_layout_violation` | `fail` | A local snapshot path escapes the repository root or violates symlink containment. |

### `physical_ai_contract` overlay (`check_id: semantic_contract`)
| Code | Typical status | Trigger |
| --- | --- | --- |
| `unsupported_contract_version` | `fail` | `physical_ai_contract.schema_version` is not supported by this reader. |
| `unknown_contract_key` | `fail` | Unrecognized key inside `physical_ai_contract`. |
| `malformed_contract` | `fail` | Wrong type, invalid enum value, invalid index range, or broken reference inside `physical_ai_contract`. |
| `contract_native_conflict` | `fail` | An overlay declaration contradicts native metadata (for example, conflicting `kind` or out-of-range channel index). |
| `feature_not_projected` | `unknown` | A native feature has a dtype with no projection into the semantic IR. |
| `missing_normalization_stats` | `unknown` / `fail` | A non-identity normalization step has no usable stats reference in IR projection. |

### Semantic stream & embodiment matching (`_matching.py`)
| Code | Typical status | Trigger |
| --- | --- | --- |
| `required_stream_unbound` | `fail` | A required consumer stream found no compatible producer stream. |
| `optional_stream_unbound` | `pass` | An optional consumer stream (such as `empty_camera_0`) stayed unbound. |
| `stream_binding_ambiguous` | `fail` | Multiple candidate producer streams tied after disambiguation. |
| `explicit_map_invalid` | `fail` | A caller-supplied stream map names a nonexistent key or creates contention. |
| `stream_incompatible` | `fail` | Bound streams conflict on kind, qualifiers, shape/width, quantity, unit, mode, frame, axis, rate, or normalization. |
| `stream_semantics_unknown` | `unknown` | Bound streams cannot be verified because a required producer facet is undeclared. |
| `stream_bridge_mechanical` | `pass` | Bound streams match up to a mechanical bridge (`rename`, `transpose_layout`, `resize`, `swap_color`, `unit_scale`, `sign_flip`, `slice_groups`, `reorder_symbols`). |
| `stream_bridge_model_dependent` | `unknown` | Bridging needs physical context or a solver (extrinsics, IK, or symbol-namespace translation). |
| `sensor_group_cross_wired` | `fail` | Streams from one coupled `sensor_group` bound across different peer groups. |
| `sensor_group_role_mismatch` | `fail` | Coupled sensor-group members bound to mismatched `group_role`s (for example, stereo left/right swap). |
| `constraint_reference_unbound` | `fail` | A declared constraint references a stream or group that is unbound in the composition. |
| `embodiment_end_effector_mismatch` | `fail` | Both descriptors declare conflicting `embodiment.end_effector` hardware. |

---

## 2. `validate` (Native LeRobot Artifact Declarations)

**Check families (`check_id`):** `artifact_metadata`, `processor_metadata`, `normalization_stats`, `adapter_base`, `semantic_contract`.

| Check family | Codes | Meaning |
| --- | --- | --- |
| `artifact_metadata` | `metadata_missing`, `metadata_not_staged`, `invalid_metadata`, `malformed_declaration`, `file_listing_metadata_conflict`, `format_not_established`, `unsupported_format`, `policy_type_missing`, `policy_type_unrecognized`, `unsupported_feature_type`, `model_card_not_inspected` | Missing, unreadable, or malformed native JSON/README metadata, unrecognized layout, or missing PyYAML (`model-card` extra). |
| `processor_metadata` | `invalid_processor_reference`, `processor_reference_missing`, `processor_reference_unreadable`, `processor_reference_unseen` | Processor step references an invalid, absent, unreadable, or unseen sidecar asset. |
| `normalization_stats` | `normalization_mode_unknown`, `normalization_coverage_unknown`, `normalization_stats_missing`, `normalization_stats_unread`, `normalization_stats_reader_missing`, `normalization_stats_format_unsupported`, `normalization_stats_dtype_unsupported`, `normalization_stats_invalid`, `normalization_feature_stats_missing`, `normalization_stat_invalid` | Normalization mode or stats sidecar/inline stats missing, unreadable, unsupported, non-finite, or missing required feature tensors. |
| `adapter_base` | `adapter_base_unpinned`, `adapter_base_pin_conflict`, `adapter_base_revision` | PEFT adapter base model revision is unpinned, conflicts with caller override, or is established. |

---

## 3. `check_compatibility`: Harness-Agnostic Benchmark Requirements (`requirements=...`)

**Check families (`check_id`):** `artifact_metadata`, `benchmark_requirements`, plus nested check IDs under `report["benchmark"]`: `camera_role:<role>`, `state_width`, `action_width`, `action_mode`, `closed_loop`, `chunk_size`, `gated_dependency:<uri>`, `load_time_dependency:<uri>`, `declared_chunk_size`, `declared_action_mode`, `runner:n_action_steps`, `runner:camera_map`.

| Check family | Codes | Meaning |
| --- | --- | --- |
| Cameras (`camera_role:<role>`) | `camera_declarations_unknown`, `camera_role_unassigned`, `camera_slot_missing`, `camera_resolution_mismatch`, `camera_resolution_unknown`, `camera_role_contradicts_layout`, `camera_role_layout_contradicted`, `unsupported_pi05_padding_layout` | Camera slot assignment, resolution, or declared LIBERO/π₀.₅ padding layout check failed or stayed unknown. |
| State & action (`state_width`, `action_width`, `action_mode`) | `width_mismatch`, `width_unknown`, `action_mode_declared`, `action_mode_mismatch`, `action_mode_unknown`, `action_mode_override_conflict` | Declared vector width or `delta`/`absolute` mode mismatched, missing, or contradicted an explicit override. |
| Closed-loop & cadence (`closed_loop`, `chunk_size`, `runner:*`) | `stream_binding_failed`, `chunk_size_declared`, `chunk_size_unknown`, `chunk_smaller_than_executed`, `runner_steps_recorded`, `camera_map_supplied` | Closed-loop semantic binding failed, `chunk_size < n_action_steps`, or runner choice recorded. |
| Dependencies (`gated_dependency:*`, `load_time_dependency:*`) | `gated_dependency_required`, `gated_dependency_not_declared`, `load_time_dependency_declared` | Candidate declares (or does not declare) a gated/external load-time dependency such as a tokenizer. |

---

## 4. `check_compatibility`: Serving Target (`target="vllm-omni@..."`)

**Check families (`check_id`):** `artifact_metadata`, `processor_metadata`, `normalization_stats`, `loader_expectation`, `reported_load`, `replica_binding`, `semantic_contract` (when broken).

| Check family | Codes | Meaning |
| --- | --- | --- |
| `loader_expectation` | `loader_target_not_applicable`, `loader_policy_type_unknown`, `loader_capability_unsupported`, `loader_config_unsupported`, `loader_action_mode_unknown`, `loader_mode_unsupported`, `loader_state_file_format`, `loader_state_file_invalid`, `loader_stats_inline`, `loader_stats_unreadable`, `loader_stats_incomplete`, `stats_not_read_by_loader`, `expected_identity_fallback`, `expected_identity_passthrough`, `expected_normalization_engaged` | Expected `Pi05Config` capability/config rejections and `load_lerobot_norm_stats` behavior on `vllm-omni` `0.34.x–0.36.x`. |
| `reported_load` | `load_report_missing`, `load_revision_unknown`, `load_revision_unconfirmed`, `load_revision_mismatch`, `load_normalizer_unknown`, `load_normalizer_unconfirmed`, `load_normalizer_mismatch`, `load_stats_source_unknown`, `load_stats_source_unconfirmed`, `load_stats_source_mismatch`, `load_fallback_reported` | Comparison of a producer's structured v1 load report against checkpoint declarations; any reported fallback fails closed. |
| `replica_binding` | `replica_binding_unknown`, `replica_binding_recorded` | Operator attestation naming the replica described by the load report. |

---

## 5. `check_compatibility`: Training & Evaluation Targets (`lerobot-train@0.7.x`, `vla-eval@...`)

**Check families (`check_id`):** `artifact_metadata`, `dataset_layout`, `required_features`, `camera_mapping`, `policy_profile`, `target_preflight`, `required_files`, `action_semantics`, `load_time_dependencies`, `handoff_consistency`, `semantic_contract`.

| Check family | Codes | Meaning |
| --- | --- | --- |
| Generic & trainer (`_compatibility.py`) | `unsupported_target`, `unsupported_policy_type`, `unsupported_dataset_version`, `dataset_v21_migration_required`, `dataset_layout_conflict`, `dataset_feature_missing`, `feature_shape_mismatch`, `invalid_camera_mapping`, `reserved_camera_source`, `camera_mapping_ambiguous`, `camera_mapping_unresolved`, `libero_camera_missing`, `unsupported_pi05_padding_layout`, `invalid_pi05_action_limit`, `invalid_pi05_action_steps`, `pi05_action_too_wide`, `unsupported_load_mode`, `resume_not_supported`, `checkpoint_location_unresolved`, `invalid_checkpoint_path`, `checkpoint_file_missing`, `checkpoint_file_unreadable`, `checkpoint_file_unseen` | Training pair layout, feature shapes, camera mapping, π₀.₅ limits, and staged checkpoint/resume prerequisites. |
| Harness target (`vla-eval`, `_evaluation.py`) | `unsupported_benchmark`, `unsupported_evaluation_policy`, `unsupported_environment_state`, `unsupported_load_dependencies`, `evaluation_action_mode_mismatch`, `evaluation_action_mode_unknown`, `evaluation_camera_mapping_unresolved`, `invalid_evaluation_camera_mapping`, `libero_chunk_mismatch`, `libero_observation_history_unsupported`, `libero_state_action_mismatch`, `libero_normalization_unestablished`, `libero_normalization_direction_conflict`, `libero_observation_rename_invalid`, `libero_observation_rename_conflict`, `libero_observation_rename_source_unconfirmed`, `required_evaluation_file_unconfirmed`, `published_listing_missing`, `published_listing_unexpected`, `published_metadata_mismatch` | AI2 `vla-evaluation-harness` LIBERO target checks and handoff consistency against a published listing. |

---

## 6. `probe_endpoint` (Live Endpoint Probe)

**Check families (`check_id`):** `reachability`, `request`, `exchange`, `advertised` (plus diagnostic lists `handshake_findings` and `discovery_findings`).

| Check family | Codes | Meaning |
| --- | --- | --- |
| `reachability` | `probe_not_attempted`, `endpoint_unreachable`, `endpoint_auth_error`, `endpoint_route_absent`, `endpoint_rejected` | WebSocket upgrade reachability and HTTP rejection status. |
| `request` | `observation_invalid`, `observation_field_missing`, `observation_field_invalid`, `probe_withheld` | Caller observation failed declared expectations and was withheld before sending. |
| `exchange` | `exchange_transport_failure`, `exchange_unparseable`, `action_chunk_missing`, `action_chunk_invalid`, `action_step_invalid`, `action_width_ragged`, `action_width_mismatch`, `action_horizon_mismatch`, `action_dtype_mismatch`, `action_bound_violation` | Observed response chunk shape, dtype, horizon, or hard-bound check. |
| `advertised` | `advertised_capabilities_conflict`, `advertised_capability_mismatch`, `advertised_capability_absent`, `advertised_capabilities_unconstrained`, `advertised_capabilities_unknown`, `action_convention_conditional` | Disclosed handshake/discovery capability checks and conditional shape notes. |
| `handshake_findings` / `discovery_findings` | `handshake_absent`, `handshake_unrecognized`, `discovery_absent`, `discovery_auth_error`, `discovery_error`, `discovery_unreachable`, `discovery_unrecognized` | Non-fatal metadata disclosure diagnostics (never downgrade `exchange`). |

---

## 7. `verify_evidence` and `verify_handoff`

**Check families (`check_id`):** `evidence.identity`, `handoff.inventory`.

| Operation | Codes | Meaning |
| --- | --- | --- |
| `verify_evidence` | `evidence_file_changed`, `evidence_file_missing`, `evidence_file_text`, `evidence_file_unreadable`, `evidence_file_unstaged`, `evidence_layout_violation` | Local inspected metadata bytes no longer match the SHA-256 digests recorded at validation time. |
| `verify_handoff` | `handoff.file_changed`, `handoff.file_missing`, `handoff.file_unexpected` | Local handoff directory differs from the captured inventory record. |
