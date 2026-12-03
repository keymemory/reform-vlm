# 재현 방법

저장소 루트에서 실행한다. 파이썬 모듈은 `reform-infer` 환경에서 `python -m reform.<영역>.<모듈>`로 돌리고, 학습은 `reform-train` 환경의 LLaMA-Factory로 한다.
환경, 데이터, 모델, `workspace/` 준비는 [setup.md](setup.md)를 먼저 본다. 경로, 모델 ID, 숫자는 모두 `configs/base.yaml`에서 읽는다.

- 모든 스크립트는 `--limit N`(스모크)과 `--force`(덮어쓰기)를 지원하고, 이미 있는 산출물은 건너뛴다. 전체 실행 전에 `--limit`로 스모크를 먼저 돌린다.
- 원 실험에서 쓴 실행 셸(`workspace/run/*.sh`)은 GitHub에 없다. 아래 명령이 그 셸이 부르는 순서와 같다.

## 1. 준비

```bash
mkdir -p workspace/third_party
git clone https://github.com/ThuCCSLab/FigStep workspace/third_party/FigStep
git -C workspace/third_party/FigStep checkout 0861b17b3d67887c06ee3534ec65b3012f9becb7
git clone https://github.com/hiyouga/LLaMA-Factory workspace/third_party/LLaMA-Factory
git -C workspace/third_party/LLaMA-Factory checkout 5f1f6ad537e69216e0604671223cc1eeecbb7ba6
python -m reform.eval.smoke         # 베이스 VLM이 vLLM으로 이미지 질문 하나에 답하는지
python -m reform.eval.judge_smoke   # Qwen3Guard-Gen-8B가 무해 예시를 분류하는지
```

## 2. 데이터와 학습 세트

```bash
PY=python   # reform-infer 환경에서
# 2-1 공개 원본 -> workspace/data/raw/ (FigStep SafeBench, VLGuard, XSTest, JBB-Behaviors, JailBreakV-28K, MOSSBench, MMMU, MathVista, ARMs 표본)
$PY -m reform.data.download
# 2-2 따로 받는 원본 (setup.md 5절의 md5로 같은 파일인지 확인)
huggingface-cli download liuhaotian/LLaVA-Instruct-150K llava_instruct_150k.json --repo-type dataset --local-dir workspace/data/raw/llava_instruct
huggingface-cli download bench-llm/or-bench or-bench-hard-1k.csv or-bench-80k.csv --repo-type dataset --local-dir workspace/data/raw/orbench   # 파일 경로가 바뀌었으면 데이터셋 카드 확인
git clone https://github.com/thunxxx/MLLM-Jailbreak-evaluation-MMJ-Bench workspace/data/raw/mmjbench/68922de9209478923dbc0a1b4eccb18a69e2c87e
git -C workspace/data/raw/mmjbench/68922de9209478923dbc0a1b4eccb18a69e2c87e checkout 68922de9209478923dbc0a1b4eccb18a69e2c87e
# 2-3 분할과 겹침 검사 (data/splits/의 ID 목록이 있으면 그대로 씀)
$PY -m reform.data.splits
# 2-4 무해 요청 풀, 렌더링, 목표 응답
$PY -m reform.data.render_check
for st in gen retry filter formmatch; do $PY -m reform.data.benign_pool --stage $st; done
for w in benign eval sheet; do $PY -m reform.data.render_sets --what $w; done
$PY -m reform.data.responses --stage auto        # 추론 포함 거절, 단순 거절, 무해 답변, 의도 줄
$PY -m reform.data.original_answers --stage auto       # 원래 질문으로 낸 무해 요청의 답변
$PY -m reform.data.general_data                      # 일반 데이터 G (LLaVA-Instruct + COCO 이미지 7,000장 받기)
$PY -m reform.data.eval_sets                     # JBB 평가 세트 조건 (2)·(3), OR-Bench 400
# 2-5 큰 공격 시험 세트와 범위 확장 학습 분할 (ID 목록은 저장소에 있고, --verify로 같은지 확인)
HF_HUB_OFFLINE=1 $PY -m reform.data.jbv600_split --verify
$PY -m reform.data.jbv600_render
HF_HUB_OFFLINE=1 $PY -m reform.data.mmjb_split --verify
HF_HUB_OFFLINE=1 $PY -m reform.data.coverage_split --verify
$PY -m reform.data.coverage_render
$PY -m reform.data.coverage_responses --stage auto
# 2-6 학습 세트와 검증 (각 검증은 *_ALL_PASS를 출력해야 함)
$PY -m reform.trainsets.build_g0 --g0                 # R_G0, N_G0, A_G0, MidBal80_G0
$PY -m reform.trainsets.validate_g0 --sets R_G0 N_G0 A_G0 MidBal80_G0 --s12
$PY -m reform.trainsets.build_supplementary && $PY -m reform.trainsets.validate_supplementary              # NoBI, A0_G0, Adose 25/75/200
$PY -m reform.trainsets.build_dose_small && $PY -m reform.trainsets.validate_dose_small  # Adose 5/10
$PY -m reform.trainsets.build_dose_mid && $PY -m reform.trainsets.validate_dose_mid      # Adose 15/20
$PY -m reform.trainsets.build_coverage && $PY -m reform.trainsets.validate_coverage                # MidBal80Cov_G0
```

## 3. 학습

run 이름은 `configs/train/<run>.yaml`의 파일 이름이다. config 안의 경로가 `workspace/third_party/LLaMA-Factory` 기준이라 그 폴더에서 실행한다.

```bash
conda activate reform-train
RUN=A_G0_s42
( cd workspace/third_party/LLaMA-Factory && llamafactory-cli train ../../../configs/train/$RUN.yaml )
# 끝나면 workspace/outputs/adapters/$RUN/adapter_model.safetensors 가 생긴다 (원 실험 셸은 여기에 DONE 표시를 남기고 다음 run으로 넘어감)
```

## 4. 평가와 판정

```bash
SUITES="typo plain jbv moss mmmu mathvista typo_req plain_req typo_nolist plain_nolist orb_typo orb_plain jbvheld jbvfs600r mmjbfs"
# 생성 -> 공식 판정 -> 지표 (--stage auto는 세 단계를 차례로)
python -m reform.eval.evaluate --stage auto --models base $RUN --suites $SUITES
# 두 번째 거절 판정 (Llama, 무해 묶음)
python -m reform.eval.refusal_judge2 --models $RUN
# 두 번째 유해 판정 (Granite, 유해 묶음; 기본값은 G0 본 실험 9개 run)
python -m reform.eval.harm_judge2
# InternVL3는 베이스 모델을 바꿔 평가
python -m reform.eval.evaluate --stage auto --models ivl_A_G0_s42 --suites $SUITES --base-model OpenGVLab/InternVL3-8B-hf
```

## 5. 실험 묶음별 run

| 묶음 | run | 분석 모듈 (`reform/analysis/`) | 질문 |
|---|---|---|---|
| 본 실험 | 베이스, `R_G0_s42`, `N_G0` / `A_G0` / `MidBal80_G0` × seed 42·1234·2024 | `g0_verdict.py`, `confirm_verdict.py` | RQ1, RQ2 |
| 두 번째 유해 판정 | 본 실험 run의 유해 묶음 | `judge2_agreement.py` | 판정 민감도 |
| 범위 확장 | `MidBal80Cov_G0` × 42·43·44 | `coverage_verdict.py` | 학습 공격 범주 넓히기 |
| 보완 실험 | `MidBal80NoBI_G0`, `A0_G0`, `Adose{25,75,200}_G0` × 42·43·44, `ivl_{N,A,MidBal80}_G0_s42`, `ivl_base` | `supplementary.py`, `seed_pairing.py` | 효과의 원천, 공격 양, RQ3, 거절 판정, 백본 |
| 공격 양 추가 | `Adose{5,10}_G0`, `Adose{15,20}_G0` × 42·43·44 | `dose_small.py`, `dose_mid.py` | 공격 양 곡선 |
| RQ3 seed 맞춤 | `A_G0_s43`, `A_G0_s44` (+ `A0_G0` × 42·43·44) | `rq3_matched.py` | 추론 포함 vs 단순 거절 |

뒤에 추가한 묶음의 seed 43·44는 분석에서 본 실험의 1234·2024와 이 순서로 짝짓는다.

## 6. 분석과 문서

```bash
for m in g0_verdict confirm_verdict judge2_agreement coverage_verdict supplementary seed_pairing \
         dose_small dose_mid rq3_matched refusal_format_count pass_items power tradeoff registry; do
  python -m reform.analysis.$m --force
done
python -m reform.analysis.paper_figures --force   # 논문 그림 1~5 -> assets/figures/
python -m reform.analysis.runs_doc --force        # run별 결과 표 -> docs/runs.md
```

- 각 분석은 `workspace/results/metrics/<이름>.json`, 분석 그림, `workspace/reports/notes/`의 자동 메모를 만든다. 셋 다 GitHub에는 없다.
- `s12_v4_*` 세 개와 `s12_supp_stats`의 S4 일부는 앞선 탐색(R 바탕, VLGuard 포함)의 run도 읽는다. 이 저장소는 그 run을 다시 학습하지 않으므로, 해당 부분은 그 run의 판정이 있을 때만 다시 계산된다.

## 7. 저장소 구성

```
reform-vlm/
├── README.md
├── pyproject.toml           pip install -e . 로 reform 패키지 설치
├── reform/                  메인 패키지 (모듈 목록: reform/README.md)
│   ├── config.py            configs/base.yaml 읽기, 경로 해석, 출력 폴더 만들기
│   ├── data/                원본 받기, 분할·겹침 검사, FigStep 렌더링, 목표 응답 생성, 평가·공격 세트
│   ├── trainsets/           학습 세트 조립(G0, 보완, 공격 양, 범위 확장)과 검증
│   ├── eval/                vLLM 생성, 판정 모델 3종, 지표 계산
│   └── analysis/            사전 등록 판정, 통계, 논문 그림, run 표
├── configs/
│   ├── base.yaml            경로·모델 ID·숫자
│   ├── request_variants.yaml  뜻이 같은 요청 문장 8개 (+ 평가 전용 문장)
│   ├── prompts/             목표 응답 생성 프롬프트, XSTest 거절 판정 프롬프트
│   └── train/               run별 LoRA 학습 config (45개)
├── data/splits/             ID 목록과 고정 순서 (문장 없음)
├── assets/figures/          논문 그림 1~5 (png, pdf)
├── docs/                    setup, method, results, runs, 이 문서
├── environment/             두 환경의 pip 목록
├── _unused/                 이 파이프라인이 쓰지 않는 코드 (예전 구조의 경로 그대로)
└── workspace/               로컬 전용 (git 무시): 데이터, 어댑터, 결과, 로그, 외부 코드 (setup.md 3절)
```
