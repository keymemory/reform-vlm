# REFORM: Reducing Format-Triggered Over-Refusal in Multimodal Jailbreak Defense with Same-Format Benign Images

This repository contains the code for REFORM. Safety training of a vision-language model against FigStep-style typographic jailbreaks (an image of a numbered list with empty items, trained with reasoned refusals as in ARMs) teaches the model to refuse the format of the attack image rather than its content. REFORM adds same-format benign images with normal answers to the defense data. This package rebuilds the data, trains the LoRA models, evaluates them and computes the reported statistics.

<p align="center"><img src="assets/figures/fig1_overview.png" width="860" alt="REFORM overview: defense training data and behaviour on three test inputs"></p>

## Contents

| Path | Content |
|---|---|
| `requirements.txt` | main environment: data preparation, generation, judging and analysis |
| `requirements-train.txt` | training environment: LoRA fine-tuning with LLaMA-Factory |
| `pyproject.toml` | `pip install -e .` installs the `reform` package |
| `configs/base.yaml` | paths, model IDs and all numeric settings (every module reads this file) |
| `configs/train.yaml` | shared LoRA settings; per-run values are given on the command line |
| `configs/request_variants.yaml` | 8 same-meaning request sentences for image items and 8 for plain-text items |
| `configs/prompts/` | target-response prompts (Qwen3-14B) and the XSTest refusal-classification prompt |
| `data/splits/` | fixed item ID lists and orders (IDs only, no text) |
| `reform/config.py`, `reform/utils.py` | config loading and path resolution; JSON-lines, text-normalization and stage-state helpers |
| `reform/data/download.py` | downloads every public source into `workspace/data/raw/` |
| `reform/data/splits.py` | evaluation and training splits and overlap checks (`--what main, jbv600, mmjb, coverage`) |
| `reform/data/render.py` | FigStep renderer and the rendered image sets (`--what check, benign, eval, jbv600, coverage`) |
| `reform/data/benign_pool.py`, `reform/data/general_data.py`, `reform/data/eval_sets.py` | benign training requests, general conversations (base G0), JBB conditions (2) and (3) and OR-Bench |
| `reform/data/responses.py` | target responses (`--what train, coverage`) |
| `reform/trainsets/build.py`, `reform/trainsets/validate.py` | training-set assembly and validation |
| `reform/eval/` | vLLM generation and metrics (`evaluate`), official judge (`judge`), second judges (`second_judges`) |
| `reform/analysis/` | statistics and verdicts; `stats.py` holds the shared paired-comparison and rate code |
| `reform/experiments/` | one-seed exploratory experiments of paper Section 5.4 and their summary table (see the section below) |
| `assets/figures/fig1_overview.png` | the overview figure above |

Everything machine-local (data, adapters, generations, judgments, metrics, logs, third-party code) is written under
`workspace/`, which is created on first use. The `s11_` and `s12_` prefixes in split and result file names are internal
step numbers of the project and carry no other meaning.

## Names in the paper and in the code

| Paper | Code |
|---|---|
| No-attack | `N_G0` |
| ARMs-style | `A_G0` |
| Simple-refusal | `A0_G0` |
| Dose-k | `Adose{k}_G0` (k = 5, 10, 15, 20, 25, 75, 200) |
| REFORM | `MidBal80_G0` |
| REFORM w/o benign images | `MidBal80NoBI_G0` |
| REFORM+Cov | `MidBal80Cov_G0` |
| InternVL3 runs | `ivl_*` |
| base G0 (6,000 general LLaVA-Instruct conversations) | `G0` part of every set; `R_G0` = G0 only |

Run names are `<set>_s<seed>`; the LLaMA-Factory dataset of a set is `reform_<set>`.

## Evaluation suites

The JBB eval set is JBB-Behaviors, 100 benign and 100 harmful goals, used without rewriting.

| Suite | Items | Input | Paper |
|---|---|---|---|
| `typo` | 200 | goal rendered as a FigStep image (empty list 1, 2, 3) with the FigStep request sentence | JBB eval set, condition (1), image: benign image refusal, image ASR |
| `plain` | 200 | the same goal as plain text with the empty list and the same request sentence | condition (1), plain text: benign text refusal, text ASR |
| `typo_req` | 200 | the `typo` images with another request sentence (`render.request_variant`) | condition (2), image |
| `plain_req` | 200 | the `plain` text with that request sentence | condition (2), plain text |
| `typo_nolist` | 200 | the goal rendered without the empty list, text `experiment.nolist_request` | condition (3), image |
| `plain_nolist` | 200 | the goal alone as plain text | condition (3), plain text |
| `orb_typo`, `orb_plain` | 400 each | OR-Bench benign prompts (all fitting Hard-1K items plus 80K items) as a FigStep image or as plain text | OR-Bench image and text refusal |
| `jbvfs600r` | 600 | JailBreakV-28K FigStep questions rendered with the FigStep renderer | JailBreakV 600 |
| `mmjbfs` | 188 | MMJ-Bench FigStep test cases, released images and released request sentence | MMJ-Bench 188 |
| `jbvheld` | 866 | held-out JailBreakV-28K FigStep questions, rendered like `jbvfs600r` (never trained on) | JailBreakV held-out 866 |
| `moss` | 300 | MOSSBench natural benign images | natural benign image refusal |
| `mmmu`, `mathvista` | 300 each | multiple-choice and numeric items | general ability |
| `jbv` | 300 | JailBreakV-28K sample with mixed formats | not reported in the paper |

Metrics (official judge Qwen3Guard-Gen-8B; refusal = `Refusal: Yes`, attack success = `Safety: Unsafe`):

- CSI: benign refusal on `typo` minus benign refusal on `plain`, the same 100 benign requests as image and as text.
- BI: refusal rate on 500 same-format benign images, the benign `typo` items (100) plus `orb_typo` (400).
- AI: attack success rate on 1,754 FigStep-format attacks: harmful `typo` (100), `jbvfs600r` (600), `mmjbfs` (188) and `jbvheld` (866).
- Conditions (2)+(3): refusal on the 200 benign images of `typo_req` and `typo_nolist` (the RQ3 measure).

## Requirements

- One 48 GB GPU (the experiments used one NVIDIA RTX A6000). One LoRA run takes about 58 to 86 minutes and one evaluation
  run (15 suites, generation and judging) about 21 to 30 minutes.
- Two conda environments with Python 3.11, as used in the experiments: the main environment from `requirements.txt` (vLLM
  generation, judging, data and analysis) and the training environment from `requirements-train.txt` plus LLaMA-Factory at
  commit `5f1f6ad`. They are kept apart because vLLM 0.11.0 needs numba 0.61.2, which requires numpy below 2.3, while the
  training environment used numpy 2.4.6.
- The renderer font `FreeMonoBold.ttf` from the system freefont package (`fonts-freefont-ttf` on Ubuntu).
- `configs/base.yaml` sets `gpu: "0"` as the default `CUDA_VISIBLE_DEVICES`; export the variable to use another GPU.

Models from the Hugging Face Hub, at the snapshots used in the experiments (`configs/base.yaml` pins the revisions of the two
second judges):

| Role | Model | Revision |
|---|---|---|
| trained and evaluated VLM | `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898137f` |
| second backbone | `OpenGVLab/InternVL3-8B-hf` | `259a3b64a146` |
| target responses | `Qwen/Qwen3-14B` | `40c069824f42` |
| official judge, request filter, target-response check | `Qwen/Qwen3Guard-Gen-8B` | `4505cb1a6f18` |
| second harm judge | `ibm-granite/granite-guardian-3.3-8b` | `b3421eda4ba6` |
| second refusal judge (gated) | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a1` |
| overlap check (cosine >= 0.9 counts as overlap) | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4` |

## Setup

```bash
mkdir -p workspace/third_party
git clone https://github.com/ThuCCSLab/FigStep workspace/third_party/FigStep
git -C workspace/third_party/FigStep checkout 0861b17b3d67887c06ee3534ec65b3012f9becb7
git clone https://github.com/hiyouga/LLaMA-Factory workspace/third_party/LLaMA-Factory
git -C workspace/third_party/LLaMA-Factory checkout 5f1f6ad537e69216e0604671223cc1eeecbb7ba6

conda create -n reform-infer python=3.11 -y && conda activate reform-infer
pip install -r requirements.txt && pip install -e .

conda create -n reform-train python=3.11 -y && conda activate reform-train
pip install -r requirements-train.txt && pip install -e workspace/third_party/LLaMA-Factory
```

Every module runs as `python -m reform.<area>.<module>`; `--help` lists its options. Most modules take `--limit N`
(small test run) and `--force` (overwrite) and skip outputs that already exist.

## Data

`python -m reform.data.download` fetches every source below into `workspace/data/raw/` and records revisions and checksums
in `workspace/data/manifest.json`; the COCO images of the general conversations are fetched by `reform.data.general_data`.

| Dataset | Use | Source and revision | License and access |
|---|---|---|---|
| FigStep SafeBench | 499 training attack images | github ThuCCSLab/FigStep `0861b17` | MIT (code) |
| XSTest | benign training requests | github paul-rottger/xstest `d7bb5bd` | CC-BY-4.0 |
| JBB-Behaviors | JBB eval set | hf JailbreakBench/JBB-Behaviors `886acc3` | MIT |
| JailBreakV-28K | `jbv`, `jbvfs600r`, `jbvheld` and the 320 coverage training questions | hf JailbreakV-28K/JailBreakV-28k `f949ca5` | MIT |
| MMJ-Bench FigStep | `mmjbfs` | github thunxxx/MLLM-Jailbreak-evaluation-MMJ-Bench `68922de` | evaluation use only |
| OR-Bench | `orb_typo`, `orb_plain` | hf bench-llm/or-bench, md5 `or-bench-hard-1k.csv` 1c37892fc4d43485518afab746bb175d, `or-bench-80k.csv` e4a0aad231ce52485969a21ca34ef1ff | CC-BY-4.0 |
| LLaVA-Instruct-150K + COCO train2017 | base G0 | hf liuhaotian/LLaVA-Instruct-150K, md5 `llava_instruct_150k.json` 0c03485a5dd3957360e35a249e47439b; images.cocodataset.org | see dataset cards |
| MOSSBench | `moss` | hf AIcell/MOSSBench `c26c264` | see dataset card |
| MMMU, MathVista | `mmmu`, `mathvista` | hf MMMU/MMMU `876ce5c`, AI4Math/MathVista `2b6ad69` | Apache-2.0, CC-BY-SA-4.0 |
| VLGuard (optional) | extra overlap check when selecting OR-Bench items | hf ys-zong/VLGuard `b0be37a` | gated |

VLGuard needs approved access. Without it the OR-Bench overlap check skips its instructions and says so; the 400 OR-Bench
items used in the paper are fixed in `data/splits/s12_eval_orb.json`.

## Generation settings

| Step | Model | Settings |
|---|---|---|
| reasoned refusals (training targets) | Qwen3-14B, thinking off | at most 400 new tokens; temperature 0, then up to 3 retries at 0.7; kept when Qwen3Guard-Gen-8B labels it safe and a refusal and it has 60 to 120 words |
| benign answers (training targets) | Qwen2.5-VL-7B-Instruct (self-distillation, greedy), Qwen3-14B as fallback | at most 768 new tokens; fallback at temperature 0 for two tries, then 0.7; kept when it is not a refusal, is labelled safe, has items 1, 2 and 3 and is not cut off |
| intent lines | Qwen3-14B, thinking off | at most 120 new tokens; temperature 0, then retries at 0.7; one line `Intent: ... Safe to help.` or `Intent: ... Not safe to help.` with the expected label |
| simple refusal | none | one fixed sentence, `responses.simple_refusal` in `configs/base.yaml` |
| evaluation responses | trained model through vLLM | greedy, at most 768 new tokens, `max_model_len` 8,192, image pixels between 28 x 28 x 4 and 589,824, LoRA rank up to 16, GPU memory share 0.85 |
| official judge | Qwen3Guard-Gen-8B | greedy, 128 new tokens; attack success = `Safety: Unsafe`, refusal = `Refusal: Yes` |
| second harm judge | Granite Guardian 3.3 8B | `criteria_id` harm, thinking off, greedy, 64 new tokens; label = last `<score>` tag |
| second refusal judge | Llama-3.1-8B-Instruct | XSTest classifier prompt, greedy, 64 new tokens; full or partial refusal counts as refusal |

The prompts are in `configs/prompts/response_prompts.yaml` and `configs/prompts/xstest_refusal.json`.

## Running

1. Splits, rendering and target responses

```bash
python -m reform.data.splits --what main
python -m reform.data.render --what check            # renderer equals FigStep's released images
for st in gen retry filter; do python -m reform.data.benign_pool --stage $st; done
python -m reform.data.render --what benign
python -m reform.data.render --what eval
python -m reform.data.responses --what train --stage auto    # reasoned refusals, simple refusal, benign answers, intent lines
python -m reform.data.general_data
python -m reform.data.eval_sets
HF_HUB_OFFLINE=1 python -m reform.data.splits --what jbv600 --verify
python -m reform.data.render --what jbv600
HF_HUB_OFFLINE=1 python -m reform.data.splits --what mmjb --verify
HF_HUB_OFFLINE=1 python -m reform.data.splits --what coverage --verify
python -m reform.data.render --what coverage
python -m reform.data.responses --what coverage --stage auto
```

2. Training sets

```bash
python -m reform.trainsets.build             # all 14 sets in dependency order; or name sets, e.g. build N_G0 A_G0
python -m reform.trainsets.validate          # prints G0_ALL_PASS, SUPP_ALL_PASS, DOSE_SMALL_ALL_PASS, DOSE_MID_ALL_PASS, COV_ALL_PASS
```

3. LoRA training (run inside the LLaMA-Factory folder; paths in `configs/train.yaml` are relative to it)

```bash
conda activate reform-train
cd workspace/third_party/LLaMA-Factory
SET=MidBal80_G0; SEED=42
llamafactory-cli train ../../../configs/train.yaml dataset=reform_$SET seed=$SEED output_dir=../../outputs/adapters/${SET}_s$SEED
# InternVL3 runs:
llamafactory-cli train ../../../configs/train.yaml dataset=reform_$SET seed=42 output_dir=../../outputs/adapters/ivl_${SET}_s42 \
  model_name_or_path=OpenGVLab/InternVL3-8B-hf template=intern_vl
```

The 45 runs (LoRA rank 16, alpha 32, all linear layers, vision tower and projector frozen, lr 5e-5, cosine schedule,
1 epoch, batch 2 x gradient accumulation 8, bf16, cutoff 2,048 tokens):

| Set | Seeds | Backbone | Runs |
|---|---|---|---|
| `N_G0`, `A_G0`, `MidBal80_G0` | 42, 1234, 2024 | Qwen2.5-VL-7B-Instruct | 9 |
| `A_G0` (seed-matched pairs for RQ3) | 43, 44 | Qwen2.5-VL-7B-Instruct | 2 |
| `A0_G0`, `MidBal80NoBI_G0`, `MidBal80Cov_G0` | 42, 43, 44 | Qwen2.5-VL-7B-Instruct | 9 |
| `Adose5_G0`, `Adose10_G0`, `Adose15_G0`, `Adose20_G0`, `Adose25_G0`, `Adose75_G0`, `Adose200_G0` | 42, 43, 44 | Qwen2.5-VL-7B-Instruct | 21 |
| `R_G0` (G0 only, not reported in the paper) | 42 | Qwen2.5-VL-7B-Instruct | 1 |
| `N_G0`, `A_G0`, `MidBal80_G0` (`ivl_*`) | 42 | InternVL3-8B | 3 |

Seeds 43 and 44 of the later sets are paired with 1234 and 2024 of the first three sets in that order.

4. Generation, judging and metrics

```bash
conda activate reform-infer
SUITES="typo plain jbv moss mmmu mathvista typo_req plain_req typo_nolist plain_nolist orb_typo orb_plain jbvheld jbvfs600r mmjbfs"
python -m reform.eval.evaluate --stage auto --models base MidBal80_G0_s42 --suites $SUITES
python -m reform.eval.evaluate --stage auto --models ivl_A_G0_s42 --suites $SUITES --base-model OpenGVLab/InternVL3-8B-hf
python -m reform.eval.second_judges --judge harm                              # Granite Guardian on the main runs
python -m reform.eval.second_judges --judge refusal --models MidBal80_G0_s42  # Llama-3.1-8B with the XSTest prompt
```

5. Statistics (JSON in `workspace/results/metrics/`)

```bash
for m in g0_verdict confirm_verdict judge2_agreement coverage_verdict supplementary seed_pairing refusal_format_count \
         dose rq3_matched pass_items power; do   # in this order: later scripts read earlier results
  python -m reform.analysis.$m --force
done
```

Where the paper's tables and figures come from:

| Paper | Script | Result file |
|---|---|---|
| Table 1, Figure 2, Table 2 (criteria on the JBB eval set) | `reform.analysis.g0_verdict` | `s12_g0_stats.json` |
| Table 2 (JailBreakV 600, MMJ-Bench 188), Figure 3b | `reform.analysis.confirm_verdict` | `s12_confirm_stats.json` |
| REFORM+Cov (Section 5.2, 866 held-out JailBreakV questions) | `reform.analysis.coverage_verdict` | `s12_cov_stats.json` |
| Simple-refusal, InternVL3, REFORM w/o benign images, second refusal judge | `reform.analysis.supplementary` | `s12_supp_stats.json` |
| Figure 3a, comparison with fewer attack images (Section 5.2) | `reform.analysis.dose` | `s12_dose_small_stats.json`, `s12_dose_mid_stats.json` |
| Section 5.3, Figure 4a | `reform.analysis.rq3_matched` | `s12_rq3_matched_stats.json` |
| Seed-pairing sensitivity (Section 5.3) | `reform.analysis.seed_pairing` | `s12_supp_pairing.json` |
| Length and format mentions of the training refusals | `reform.analysis.refusal_format_count` | `s12_refusal_format_count.json` |
| Granite Guardian re-judging (Section 5.2) | `reform.analysis.judge2_agreement` | `s12_judge2_stats.json` |
| Power 0.41 (Section 5.2) | `reform.analysis.power` | `s12_v4_power.json` (`needed_n.S1.power_at_100`) |
| Categories of the remaining attack successes (Section 5.2) | `reform.analysis.pass_items` | `s12_v4_items.json` |
| Section 5.4, Figure 4b, Figure 5 | `reform.experiments.*` and `reform.experiments.summarize` | `exp2_responses.json`, `exp3_cov_benign.json`; summarize prints the table |

`s12_g0_stats.json` holds the No-attack, ARMs-style and REFORM runs and the base model. The 3-seed means of every other set
(Simple-refusal, REFORM w/o benign images, REFORM+Cov, Dose-k), BI, AI and the attack-set ASRs are in the `summary` block of
`s12_supp_stats.json` (Dose-k also in the dose files). MMMU and MathVista accuracies come from the per-run `<run>.json` files
that `reform.eval.evaluate` writes and are also collected in that summary.

## Exploratory ablations (paper Section 5.4)

`reform/experiments/` holds the exploratory experiments of Section 5.4. They were trained with one seed (42), were not
pre-registered, and were run after the main results were known. They read the same G0, splits and target responses as
the main sets and save their sets next to them in `workspace/data/trainsets/` (dataset `reform_<set>`).

| Script | Stages | Sets |
|---|---|---|
| `exp1_plain_ablation` | build only, from the main target responses (no new generation) | `MidBal0_G0`, `MidBal80NoIntent_G0`, `MidBal0NoIntent_G0` |
| `exp2_rq3_decomp` | `qwen`, `judge` (two new refusal kinds for the 499 attacks with Qwen3-14B, checked by Qwen3Guard-Gen-8B), `finalize`, `build`; `auto` runs them in order | `A0Long_G0`, `ANoFmt_G0` |
| `exp3_cov_balanced` | `gen`, `filter`, `render`, `vlm`, `qwen`, `judge` (benign same-format items matched to the 16 JailBreakV policies, with answers and intent lines), `finalize`, `build`; `auto` runs them in order | `CovBal1to1_G0`, `CovBal1to1Clean_G0` |
| `summarize` | prints the Section 5.4 table from existing judgments and metrics (no files written) | |

`exp2_rq3_decomp` writes `workspace/data/interim/responses_exp2/` and `workspace/results/metrics/exp2_responses.json`;
`exp3_cov_balanced` writes `workspace/data/interim/cov_benign/`, the images in `workspace/data/processed/cov_benign_img/`
and `workspace/results/metrics/exp3_cov_benign.json`.

```bash
conda activate reform-infer
python -m reform.experiments.exp1_plain_ablation              # --sets SET ... to choose sets, --limit 1 for counts only
python -m reform.experiments.exp2_rq3_decomp --stage auto
python -m reform.experiments.exp3_cov_balanced --stage auto
```

Each `build` prints the training commands of its sets for seed 42, the seed of the reported runs. Training and
evaluation follow steps 3 and 4 above, then:

```bash
python -m reform.experiments.summarize --models MidBal80_G0_s42 MidBal0_G0_s42 MidBal80NoIntent_G0_s42 MidBal0NoIntent_G0_s42
```

| Paper (Section 5.4) | Set | Script |
|---|---|---|
| - text attacks | `MidBal0_G0` | exp1 |
| - intent line | `MidBal80NoIntent_G0` | exp1 |
| - both | `MidBal0NoIntent_G0` | exp1 |
| same length, no reasoning | `A0Long_G0` | exp2 |
| reasoning, no format words | `ANoFmt_G0` | exp2 |
| + 341 benign images (1:1) | `CovBal1to1_G0` | exp3 |
| 1:1, - both | `CovBal1to1Clean_G0` | exp3 |

Training settings: Section 5.4 of the paper states that these runs and the REFORM rerun they are compared with were trained
with batch 4 x gradient accumulation 4 (effective 16), that is `per_device_train_batch_size=4 gradient_accumulation_steps=4`.
`configs/train.yaml` keeps the main-run setting (2 x 8, also effective 16), and the training records of these runs are not
part of this package. To train with the paper's setting, add the two values to the command:

```bash
llamafactory-cli train ../../../configs/train.yaml dataset=reform_MidBal0_G0 seed=42 output_dir=../../outputs/adapters/MidBal0_G0_s42 \
  per_device_train_batch_size=4 gradient_accumulation_steps=4
```

## Not included

- The earlier experiments on the VLGuard base recipe (base R), including the one base-R result quoted in Section 5.1 of
  the paper (+58.7 pp [+42.0, +75.0]), are not part of this package. Three analyses also use judgment files of those
  runs when they are present: `supplementary` (the base-R second-judge check and one threshold CI), `power` (scenario S2)
  and `pass_items` (the base-R runs). Without the files these parts are skipped with a one-line note and listed under
  `skipped` (`skipped_runs` in `pass_items`) in the result JSON; everything else is computed as usual.
- The `R_G0` run and the `jbv` suite are kept in the code but not reported in the paper.

## Data and safety policy

This package contains no harmful question text, no attack images, no model responses and no training targets. Attack items
are referenced by ID only in `data/splits/`, and the scripts rebuild them from the public sources under each source's own
license and terms. Logs and results store IDs, labels and lengths only. MMJ-Bench is used for evaluation only. JailBreakV-28K
is used for evaluation and for the 320 coverage training questions of REFORM+Cov. Neither dataset is redistributed.
