# _unused

Paths in this folder are those of the layout before the restructure into the `reform/` package
(`src/orfd/` became `reform/`, `scripts/<stage>/sNN_*.py` became `reform/<area>/*.py`; the mapping is in `reform/README.md`).

Code that the REFORM pipeline does not use, kept at its original path so that nothing is lost. Nothing in the repository
imports from this folder, and nothing here is needed to reproduce the paper.

**Whole files moved here** (no longer in the live tree):

| file | why |
|---|---|
| `scripts/train/s06_loss.py` | loss-curve plots of earlier runs; not called by any step |
| `scripts/analysis/s11_stats.py` | Step 11 analysis on the earlier VLGuard base; nothing imports it any more |
| `data/splits/s12_liteplain_benign_plain.json` | ID list of the earlier LitePlain40 set; its builder was removed from `build_g0.py` |

**Original full versions of slimmed files.** The live file keeps only what the pipeline reaches (checked by static
reachability from every step in `docs/reproduce.md`). The copy here is the file before that cleanup.

| live file | removed from the live version |
|---|---|
| `configs/base.yaml` | keys no code reads (old Step 06 LoRA hyperparameters, D34 style variant, unused paths and counts) |
| `reform/trainsets/build_g0.py` | Phase 1 recipe sets with VLGuard (`--recipes`), the other recipe-R sets (`--phase2`, LitePlain40) |
| `reform/trainsets/validate_g0.py` | Step 05 / Step 11 checks and recipe-R set checks |
| `reform/trainsets/common.py` | Step 05 set builder (`build`, `main`); kept helpers: `load_parts`, `save`, `with_intent`, ... |
| `reform/analysis/paired.py` | Step 08 script body; kept helpers: `outcomes`, `mcnemar_p` |
| `reform/analysis/rates.py`, `seed_summary.py` | recipe-R analyses; kept helpers used by the G0 analyses |
| `reform/analysis/attack_compare.py` | verdict on the JailBreakV released-image set that was never obtained; kept comparison helpers |
| `reform/analysis/g0_verdict.py`, `supplementary.py` | one unused constant each |
| `reform/infer.py` | suite `jbvfs600` (released JailBreakV images, never obtained) and one unused constant |
| `reform/judge.py`, `llm.py`, `sources.py`, `lf_format.py` | an unused alias or helper each (`WildGuard`, `chat_text`, `sample`, `vlguard_samples`) |

After the cleanup every analysis, metric recomputation, `--verify` rebuild and set validation gave the same output as before,
and the paper figures were byte-identical.
