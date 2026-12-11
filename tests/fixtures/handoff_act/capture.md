# Tiny LeRobot fine-tuning capture

Captured on CPU with LeRobot v0.7.0 (`410c095eacc0011d998a73383eb94abed2715af0`) and
Torch 2.11.0. A seeded ACT policy (`torch.manual_seed(5)`) was saved and reloaded
from the local base fixture. One AdamW step (learning rate `0.001`, no action
padding) used the synthetic batch in `training_inputs/batch.json`. LeRobot's
native `save_pretrained` wrote the policy and both ACT processor pipelines.
The processor pipelines were saved without fitted dataset statistics.

`training_inputs/base-run.json` records the upstream base initialization.
The tests pin these training inputs by SHA-256 but stage only the fine-tuned
export under `payload`, with a nested dotfile added to exercise inventory
coverage. The capture is not meant for evaluation workloads and is not evidence
of runtime compatibility. No network, GPU, or robotics dataset was used.
