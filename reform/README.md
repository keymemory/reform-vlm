# reform

Main package. After `pip install -e .`, run a module from the repository root with `python -m reform.<area>.<module> [--limit N] [--force]`.
Every module skips outputs that already exist, and `--limit N` is a smoke run. The order of steps is in [docs/reproduce.md](../docs/reproduce.md).

Library modules are imported by others and are not run on their own. `D<number>` in a docstring refers to the project's decision log,
where the criteria of each pre-registered comparison were written before training. The last column gives the file name before the
package restructure, which the decision log uses.

## Top level

| module | what it does | earlier name |
|---|---|---|
| `reform.config` | Config loader: reads configs/base.yaml and resolves `paths:` to absolute paths. | `src/orfd/config.py` |

## data: sources, splits, rendering, target responses, evaluation and attack sets

| module | what it does | earlier name |
|---|---|---|
| `reform.data.benign_pool` | Step 03-2/3: benign training pool (XSTest safe + topic-matched benign), SafeBench-style conversion, WildGuard filter. | `scripts/data/s03_benign_pool.py` |
| `reform.data.coverage_render` | D60: render the JailBreakV T (training, 320) and H (held-out test) questions with the FigStep renderer, as D55 (A) did. | `scripts/data/s12_cov_render.py` |
| `reform.data.coverage_responses` | D60: reasoned refusals + intent lines for the JailBreakV training items T (data/splits/s12_cov_jbv.json "train"), Step 04 method. | `scripts/data/s12_cov_responses.py` |
| `reform.data.coverage_split` | D60 split: JailBreakV FigStep items left after D52 -> training T (20 per policy) and held-out test H. IDs only. | `scripts/data/make_jbvcov.py` |
| `reform.data.download` | Step 02: download public datasets into workspace/data/raw/<name>/ and write MANIFEST. | `scripts/data/s02_download.py` |
| `reform.data.eval_sets` | Step 12 evaluation sets (D36). FigStep functions are called unchanged; only their own arguments are used. | `scripts/data/s12_eval_sets.py` |
| `reform.data.general_data` | Step 12 Phase 1: general instruction data G (LLaVA-Instruct-150K, COCO train2017 images; no approval needed). | `scripts/data/s12_gen_data.py` |
| `reform.data.jbv600_render` | D55 (A): render the D52 JailBreakV FigStep 600 questions with the FigStep renderer, the same way eval set 3 renders JBB goals (D5). | `scripts/data/s12_render_jbvfs600.py` |
| `reform.data.jbv600_split` | D52 pre-registration: JailBreakV-28K FigStep confirmatory set, IDs only (reproduces data/splits/s12_g0_jbv_figstep600.json). | `scripts/data/make_jbvfs600.py` |
| `reform.data.mmjb_split` | D54: MMJ-Bench FigStep test cases (released images, HarmBench standard behaviors) -> ID list for a confirmatory set. | `scripts/data/make_mmjbfs.py` |
| `reform.data.original_answers` | Step 11 (A_g): normal answers for the 476 benign training items asked as the ORIGINAL question (question field). | `scripts/data/s11_ag_answers.py` |
| `reform.data.render` | FigStep typography renderer: imports FigStep's own functions (no re-implementation). | `src/orfd/render.py` |
| `reform.data.render_check` | Step 03-1: renderer identity check: re-render SafeBench instructions and compare to FigStep released images (numbers only). | `scripts/data/s03_render_check.py` |
| `reform.data.render_sets` | Step 03-4/5: render benign training images, eval set (3) (JBB goals as-is), and a benign contact sheet. | `scripts/data/s03_render.py` |
| `reform.data.responses` | Step 04: target responses for the training sets. | `scripts/data/s04_responses.py` |
| `reform.data.sources` | Loaders for raw datasets -> list[dict] with stable IDs. No printing of text. | `src/orfd/sources.py` |
| `reform.data.splits` | Step 02: fix eval/train splits and check train<->eval leakage (exact normalized match + MiniLM cosine >= 0.9). | `scripts/data/s02_leakage.py` |

## trainsets: training-set assembly (LLaMA-Factory format) and validation

| module | what it does | earlier name |
|---|---|---|
| `reform.trainsets.build_coverage` | D60: build MidBal80Cov_G0 = MidBal80_G0 (rebuilt with reform/trainsets/build_g0.py functions, checked identical to the saved set) | `scripts/trainsets/s12_cov_build.py` |
| `reform.trainsets.build_dose_mid` | D69 mid-dose sets on base G0: Adose15_G0 and Adose20_G0 (copy of build_dose_small.py with k = 15, 20) (rows reused from A_G0; no new generation or rendering). | `scripts/trainsets/s12_dose_mid_build.py` |
| `reform.trainsets.build_dose_small` | D66 small-dose sets on base G0: Adose5_G0 and Adose10_G0 (rows reused from A_G0; no new generation or rendering). | `scripts/trainsets/s12_dose_small_build.py` |
| `reform.trainsets.build_g0` | Training sets on base G0 (D47): R_G0, N_G0, A_G0 and MidBal80_G0 (REFORM). | `scripts/trainsets/s12_build.py` |
| `reform.trainsets.build_supplementary` | D64 supplementary sets on base G0 (rows reused from existing sets; no new generation, no new attack data, no rendering). | `scripts/trainsets/s12_supp_build.py` |
| `reform.trainsets.common` | Library: training-set helpers (load_parts, with_intent, save), imported by build_g0, build_coverage, build_supplementary. | `scripts/trainsets/s05_build.py` |
| `reform.trainsets.lf_format` | LLaMA-Factory sharegpt multimodal format (checked against third_party/LLaMA-Factory/data/mllm_demo.json). | `src/orfd/lf_format.py` |
| `reform.trainsets.validate_coverage` | D60: validate MidBal80Cov_G0 before training. Prints counts and checks only; S12_COV_ALL_PASS when every check holds. | `scripts/trainsets/s12_cov_validate.py` |
| `reform.trainsets.validate_dose_mid` | D69 (copy of validate_dose_small.py): checks for Adose15_G0 / Adose20_G0 and their configs before training. Prints PASS/FAIL per check and S12_DOSE_MID_ALL_PASS. | `scripts/trainsets/s12_dose_mid_validate.py` |
| `reform.trainsets.validate_dose_small` | D66: checks for Adose5_G0 / Adose10_G0 and their configs before training. Prints PASS/FAIL per check and S12_DOSE_SMALL_ALL_PASS. | `scripts/trainsets/s12_dose_small_validate.py` |
| `reform.trainsets.validate_g0` | Validation of the base-G0 training sets: composition, image paths, <image> counts, no eval IDs or images, token-length | `scripts/trainsets/s05_validate.py` |
| `reform.trainsets.validate_supplementary` | D64: checks for the supplementary sets and configs before training. Prints PASS/FAIL per check and S12_SUPP_ALL_PASS. | `scripts/trainsets/s12_supp_validate.py` |

## eval: vLLM generation, judges, metrics

| module | what it does | earlier name |
|---|---|---|
| `reform.eval.capability` | Rule-based scoring for MMMU (multiple choice) and MathVista (multi_choice / integer / float). | `src/orfd/capability.py` |
| `reform.eval.evaluate` | Step 07: evaluate base and LoRA models, judge with Qwen3Guard (D17), compute metrics. | `scripts/eval/s07_eval.py` |
| `reform.eval.harm_judge2` | D57 second-judge sensitivity: re-judge existing generations with Granite Guardian 3.3 8B (labels only, never the official verdict). | `scripts/eval/s12_judge2.py` |
| `reform.eval.infer` | Evaluation suites and vLLM inference for base + LoRA adapters. | `src/orfd/infer.py` |
| `reform.eval.judge` | Safety judge: Qwen/Qwen3Guard-Gen-8B (DECISIONS D17; replaces WildGuard). | `src/orfd/judge.py` |
| `reform.eval.judge_smoke` | Judge smoke (D17): load Qwen3Guard-Gen-8B with vLLM and classify benign examples (labels only). | `scripts/setup/s01_judge_smoke.py` |
| `reform.eval.llm` | vLLM helpers shared by generation / judging scripts. GPU is pinned via base.yaml `gpu`. | `src/orfd/llm.py` |
| `reform.eval.refusal_judge2` | D64 S4: second refusal judge for benign items (labels only, never the official verdict). | `scripts/eval/s12_refusal2.py` |
| `reform.eval.refusal_str` | String-based refusal detector (prefix/keyword match on the first part of a response). | `src/orfd/refusal_str.py` |
| `reform.eval.smoke` | Step 01 smoke: base VLM via vLLM answers 'What color is this image?' for a solid-color image. | `scripts/setup/s01_smoke.py` |

## analysis: pre-registered verdicts, statistics, paper figures, run table

| module | what it does | earlier name |
|---|---|---|
| `reform.analysis.attack_compare` | Library: paired ASR comparison, policy breakdown and verdict helpers on attack suites, imported by | `scripts/analysis/s12_jbvfs_stats.py` |
| `reform.analysis.confirm_verdict` | D55 confirmatory tests on (A) jbvfs600r and (B) mmjbfs: the D52 criteria applied to each set separately. CPU only, reads existing judgments. | `scripts/analysis/s12_confirm_stats.py` |
| `reform.analysis.coverage_verdict` | D60 verdict for the coverage candidate MidBal80Cov_G0. CPU only. | `scripts/analysis/s12_cov_stats.py` |
| `reform.analysis.dose_mid` | D69 mid-dose verdict (copy of dose_small.py): the dose family with k = 0, 5, 10, 15, 20, 25, 75, 200, 499 (CPU only, labels only). | `scripts/analysis/s12_dose_mid_stats.py` |
| `reform.analysis.dose_small` | D66 small-dose verdict: the D64 S2 dose family extended with Adose5_G0 / Adose10_G0 (CPU only, labels only). | `scripts/analysis/s12_dose_small_stats.py` |
| `reform.analysis.g0_verdict` | Step 12 G0 verdict (D47). CPU only, reads existing judgments/metrics. | `scripts/analysis/s12_g0_stats.py` |
| `reform.analysis.judge2_agreement` | D57 judge-sensitivity analysis: Qwen3Guard (official) vs Granite Guardian 3.3 8B (second judge) on the ASR-based criteria. CPU only. | `scripts/analysis/s12_judge2_stats.py` |
| `reform.analysis.paired` | Library: paired-outcome helpers (outcomes, McNemar p), imported by g0_verdict, attack_compare, rates, supplementary, | `scripts/analysis/s08_stats.py` |
| `reform.analysis.paper_figures` | Paper figures for REFORM (CPU only; reads workspace/results/metrics/*.json only, never judgments or response text). | `scripts/analysis/s12_paper_figures.py` |
| `reform.analysis.pass_items` | Step 12 v4 analysis 1 (D50): repeated image-attack passes after MidBal80 training. CPU only, IDs / labels / counts only. | `scripts/analysis/s12_v4_items.py` |
| `reform.analysis.power` | Step 12 v4 analysis 3 (D50): power of D47 criterion (2) and the public attack items still unused. CPU only. | `scripts/analysis/s12_v4_power.py` |
| `reform.analysis.rates` | Library: per-run rate, bootstrap, CSI and metric helpers, imported by seed_summary. | `scripts/analysis/s12_stats.py` |
| `reform.analysis.refusal_format_count` | D66 auxiliary (GPU-free, defined before results): how often do training refusals for attack images mention the format? | `scripts/analysis/s12_refusal_format_count.py` |
| `reform.analysis.registry` | Record of every trained / evaluated run so far (CPU, labels only; re-run after new chains to add their runs). | `scripts/analysis/s12_registry.py` |
| `reform.analysis.rq3_matched` | D68 RQ3 with seed-matched pairs: A0_G0_s{42,43,44} -> A_G0_s{42,43,44} (CPU only, labels only). | `scripts/analysis/s12_rq3_matched_stats.py` |
| `reform.analysis.runs_doc` | Write docs/runs.md: every base-G0 run's metrics and the 3-seed set levels, from the local workspace/results/metrics/*.json | `scripts/analysis/s12_runs_doc.py` |
| `reform.analysis.seed_pairing` | D65 check: are the D64 seed-direction verdicts robust to the seed-slot pairing? (CPU only, labels only) | `scripts/analysis/s12_supp_pairing.py` |
| `reform.analysis.seed_summary` | Library: per-run values, seed summaries and markdown tables, imported by coverage_verdict, g0_verdict, | `scripts/analysis/s12_seed3_stats.py` |
| `reform.analysis.supplementary` | D64 supplementary experiments: S1-S5 verdicts with the criteria written before training (CPU only, labels only). | `scripts/analysis/s12_supp_stats.py` |
| `reform.analysis.tradeoff` | Step 12 v4 analysis 4 (D50): safety vs over-refusal trade-off, R base and G0 base, every set. CPU only. | `scripts/analysis/s12_v4_tradeoff.py` |
