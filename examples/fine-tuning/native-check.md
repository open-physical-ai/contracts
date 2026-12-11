# Fine-tuning candidate: pinned LeRobot CPU check

Stage the policy `config.json` and dataset `meta/info.json` in separate local
directories. If payload files are not staged, supply a file listing for the
checkpoint revision. The JSON has a `files` array of root-relative paths and
a `complete` boolean, but no digests. An unlisted required file is unknown
in a partial listing, but missing in a complete one.

```sh
uv run --locked paitool check-compatibility "$BASE" "$DATASET" \
  --target lerobot-train@410c095eacc0011d998a73383eb94abed2715af0 \
  --load-mode weights --checkpoint-file-listing "$FILE_LISTING" \
  --dataset-repo-id HuggingFaceVLA/libero \
  --dataset-revision 86958911c0f959db2bbbdb107eb3e17c5f9c798e \
  --format json > report.json
"$TRAINER_PYTHON" examples/fine-tuning/check-native-config.py < report.json
```

Use the pinned [trainer environment](../../docs/research/survey/native-config-checks.md#trainer-lerobot-train-v070)
for `TRAINER_PYTHON`. This probe passes the candidate's JSON and argv to the
real `parser.wrap()` and `TrainPipelineConfig.validate()`. It forces CPU and
sets `HF_HUB_OFFLINE=1`. It does not call the training entry point.

Observed on macOS arm64, Python 3.12.8, at the indicated LeRobot commit: the
parser accepted the generated configuration using the cached
[`lerobot/pi05_base` config](https://huggingface.co/lerobot/pi05_base/blob/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0/config.json)
and a synthetic v3.0 dataset document with LIBERO's two camera keys. The parsed
policy was Pi05 on CPU with `resume=False`; it retained the dataset fields and
the `image` → `base_0_rgb`, `image2` → `left_wrist_0_rgb` renames. The export's
default publish setting fails native validation when no output repository is
supplied, so the probe passes `--policy.push_to_hub=false` alongside
`--policy.device=cpu` as its local launch flags.

This proves config decoding and the constraints covered by native validation.
The parser accepts undeclared camera targets, so mapping validation remains a
library check. The probe does not open weights or processors, resolve the
dataset revision, verify physical camera roles, or show that training can run.
No payload was fetched and no training was launched.

The unused right-wrist view is allowed based on the pinned
[`PI05Policy._preprocess_images`](https://github.com/huggingface/lerobot/blob/410c095eacc0011d998a73383eb94abed2715af0/src/lerobot/policies/pi05/modeling_pi05.py#L1362-L1438):
it requires at least one configured image key in the batch and appends a
padded image with a zero mask for each absent key. This is a source check;
the CPU config probe does not execute image preprocessing.
