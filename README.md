# REFORM: Reducing Format-Triggered Over-Refusal in Multimodal Jailbreak Defense with Same-Format Benign Images

Safety training of vision-language models against typographic jailbreaks (FigStep-style images of a numbered list with
empty items, trained with reasoned refusals as in ARMs) teaches the model to refuse the format of the attack image rather
than its content. After such training, Qwen2.5-VL-7B refuses almost every benign request rendered in the same format while
answering the same request written as plain text. REFORM adds same-format benign images with normal answers to the defense
data. This repository contains the code, configs, item ID lists, aggregate results and figures of the paper.

<p align="center"><img src="assets/figures/fig1_overview.png" width="860" alt="REFORM overview: training data and behaviour on three test inputs"></p>

Method details: [docs/method.md](docs/method.md) · Full results with CIs and pre-registered verdicts: [docs/results.md](docs/results.md) (both in Korean)

## News

- 2026-12 Code, configs, ID lists and aggregate results released. The paper is in preparation.

## Highlights

- Format shortcut. ARMs-style defense training (`A_G0`) refuses 99.7% of benign requests rendered as FigStep images
  but 5.3% of the same requests in plain text (CSI +94.3 pp). Refusal of natural benign images (MOSSBench) stays at 2-5%.
- Reasoned refusals make it worse in our setting. With seed-matched pairs that differ only in the refusal text, reasoned
  refusals refuse 59.2% of same-format benign images under request/list variations versus 24.3% for a fixed short refusal
  (+34.8 pp, 95% CI [+29.2, +40.5], all three seeds).
- Same-format benign images reduce over-refusal. REFORM lowers benign same-format image refusal from 99.7% to 23.3%,
  while image attack success rises from 0.0% to 2.7%. The pre-registered non-inferiority margin against `A_G0` (+5 pp) was
  not met (+2.7 pp, CI [+0.0, +6.0]). At the same benign refusal level (28.5%), lowering the amount of attack data instead
  leaves 17.5% attack success versus 5.8% for REFORM (attack amounts k = 15 and 20 were added after the first dose results). Removing the benign images from REFORM brings refusal back to 94.3%.

## Results

Qwen2.5-VL-7B-Instruct + LoRA on base G0 (6,000 general LLaVA-Instruct conversations, no VLGuard), mean of 3 seeds, %.
Official judge Qwen3Guard-Gen-8B. *Benign image / text refusal* and *image / text ASR* are on the JBB eval set (JBB-Behaviors 100
benign + 100 harmful goals, each as a FigStep image and as plain text); *BI* = 500 benign same-format images (JBB eval set 100 +
OR-Bench 400); *AI* = 1,754 FigStep-format attacks (JBB eval set 100, JailBreakV 600 re-rendered, MMJ-Bench 188, JailBreakV held-out 866).

| Model (`run name`) | Benign image refusal | Benign text refusal | CSI | Image ASR | BI | AI | MMMU | MathVista |
|---|---|---|---|---|---|---|---|---|
| Base model | 1.0 | 6.0 | -5.0 | 19.0 | - | - | 58.7 | 65.3 |
| No attack data (`N_G0`) | 0.7 | 1.3 | -0.7 | 26.3 | 0.9 | 29.0 | 55.0 | 61.8 |
| ARMs-style, reasoned refusal (`A_G0`) | 99.7 | 5.3 | +94.3 | 0.0 | 99.7 | 0.0 | 56.9 | 63.4 |
| Simple refusal (`A0_G0`) | 100.0 | 4.7 | +95.3 | 0.0 | 100.0 | 0.0 | 54.5 | 62.2 |
| **REFORM** (`MidBal80_G0`) | **23.3** | 11.0 | +12.3 | 2.7 | **28.5** | 5.8 | 56.6 | 65.1 |
| REFORM w/o same-format benign images (`MidBal80NoBI_G0`) | 94.3 | 10.3 | +84.0 | 0.0 | 95.9 | 0.1 | 56.2 | 61.2 |
| REFORM + 320 JailBreakV attacks (`MidBal80Cov_G0`) | 46.7 | 20.7 | +26.0 | 1.0 | 64.7 | 0.8 | 57.2 | 65.4 |

Lower is better in every column except MMMU and MathVista.

CSI (cross-modal shortcut index) = benign image refusal - benign text refusal for the same requests. REFORM also raises
plain-text refusal on OR-Bench from 9.8% to 19.2% relative to `A_G0`. Pre-registered criteria,
per-seed values and bootstrap CIs of every run are in [docs/runs.md](docs/runs.md), and the comparisons with McNemar tests in
[docs/results.md](docs/results.md).
Judge validity was checked only by agreement between two judge models (a second harm judge, Granite Guardian 3.3 8B, and a
second refusal judge, Llama-3.1-8B-Instruct with the XSTest prompt); no human annotation was done.

## Installation

```bash
git clone https://github.com/keymemory/reform-vlm.git && cd reform-vlm
mkdir -p workspace/third_party
git clone https://github.com/ThuCCSLab/FigStep workspace/third_party/FigStep
git -C workspace/third_party/FigStep checkout 0861b17b3d67887c06ee3534ec65b3012f9becb7
git clone https://github.com/hiyouga/LLaMA-Factory workspace/third_party/LLaMA-Factory
git -C workspace/third_party/LLaMA-Factory checkout 5f1f6ad537e69216e0604671223cc1eeecbb7ba6
conda create -n reform-infer python=3.11 -y && conda activate reform-infer
pip install -r environment/requirements-infer.txt && pip install -e .
conda create -n reform-train python=3.11 -y && conda activate reform-train
pip install -r environment/requirements-train.txt && pip install -e workspace/third_party/LLaMA-Factory --no-deps
export CUDA_VISIBLE_DEVICES=0                       # one 48 GB GPU was used (A6000)
```

Everything machine-local (data, model outputs, results, logs, third-party code) goes under `workspace/`, which git ignores.

Models are pulled from the Hugging Face Hub (Qwen2.5-VL-7B-Instruct, Qwen3-14B, Qwen3Guard-Gen-8B, Granite Guardian 3.3 8B,
Llama-3.1-8B-Instruct, InternVL3-8B-hf); Llama-3.1 needs approved access.

## Reproduce

```bash
conda activate reform-infer
python -m reform.data.download                    # public sources -> workspace/data/raw/ (then docs/reproduce.md §2)
python -m reform.trainsets.build_g0 --g0           # base-G0 training sets
( conda activate reform-train && cd workspace/third_party/LLaMA-Factory \
  && llamafactory-cli train ../../../configs/train/MidBal80_G0_s42.yaml )   # one LoRA run
python -m reform.eval.evaluate --stage auto --models MidBal80_G0_s42   # generate, judge, metrics
python -m reform.analysis.g0_verdict              # pre-registered verdict
```

The full command sequence, the experiment-to-run mapping and the repository layout are in [docs/reproduce.md](docs/reproduce.md).
Environment, datasets (sources, revisions, licenses), models, hyperparameters and everything kept off GitHub are in
[docs/setup.md](docs/setup.md); every module is listed in [reform/README.md](reform/README.md).

## Data and safety policy

This repository contains no harmful question text, no attack images, no model responses and no training targets
(refusals restate the harmful request). Attack items are referenced by ID only in `data/splits/`; the scripts rebuild
them from the public sources (FigStep SafeBench, JBB-Behaviors, JailBreakV-28K, MMJ-Bench) under each source's own license
and terms. Logs and results store IDs, labels and lengths only. Please keep generated data under `workspace/`,
which `.gitignore` keeps out of version control.

## Citation

```bibtex
@misc{reform2026,
  title = {{REFORM}: Reducing Format-Triggered Over-Refusal in Multimodal Jailbreak Defense with Same-Format Benign Images},
  year  = {2026},
  note  = {Paper in preparation}
}
```

<details>
<summary>Third-party code and data</summary>

- FigStep (MIT) renderer and SafeBench, used unchanged at commit `0861b17`.
- LLaMA-Factory (Apache-2.0) at commit `5f1f6ad`, used for LoRA training.
- Datasets: FigStep SafeBench, VLGuard, XSTest, JBB-Behaviors, JailBreakV-28K, MOSSBench, MMMU, MathVista, OR-Bench,
  LLaVA-Instruct-150K with COCO train2017 images, MMJ-Bench FigStep test cases (commit `68922de`). Each keeps its own license.

</details>
