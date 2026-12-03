# 실험 세팅

REFORM 실험을 돌린 환경·데이터·모델·하이퍼파라미터·로컬 설정을 정리한다. 특히 GitHub에 올리지 않는 것(`.gitignore`)을 이
문서만 보고 다시 갖출 수 있게 적는다. 실행 순서와 명령은 [reproduce.md](reproduce.md), 방법은 [method.md](method.md),
결과는 [results.md](results.md)와 [runs.md](runs.md)에 있다.

## 1. 하드웨어

| 항목 | 값 |
|---|---|
| GPU | NVIDIA RTX A6000 48 GB 1장 (서버의 GPU 2번만 사용), 드라이버 535.183.01 |
| 학습 1 run | 66~74분, GPU 메모리 약 33~48 GB |
| 평가 1 run (15묶음 생성 + 판정) | 약 26~30분 |
| 두 번째 거절 판정 (Llama) | run 6개 묶음당 약 10분 |
| 디스크 | 로컬 데이터·결과 약 21 GB (8절 표) + 모델 캐시 약 110 GB (6절 표) |

## 2. 소프트웨어 환경

conda 환경 두 개를 쓴다. 패키지 전체 목록은 `environment/requirements-*.txt`에 있다.

| 환경 | 용도 | 주요 버전 |
|---|---|---|
| `reform-infer` | vLLM 생성, 판정, 데이터 준비, 분석 | Python 3.11.18, torch 2.8.0 (CUDA 12.8), vllm 0.11.0, transformers 4.57.6, sentence-transformers 5.7.0, pandas 3.0.6, numpy 2.2.6, scipy 1.17.1 |
| `reform-train` | LoRA 학습 | Python 3.11.18, torch 2.8.0, transformers 4.57.6, peft 0.18.1, accelerate 1.11.0, LLaMA-Factory 0.9.6.dev0 (커밋 `5f1f6ad`, `pip install -e`) |

```bash
conda create -n reform-infer python=3.11 -y && conda activate reform-infer
pip install -r environment/requirements-infer.txt && pip install -e .     # reform 패키지를 어디서든 import
conda create -n reform-train python=3.11 -y && conda activate reform-train
pip install -r environment/requirements-train.txt && pip install -e workspace/third_party/LLaMA-Factory --no-deps
```

- 실행은 `python -m reform.<영역>.<모듈>`이다. `reform` 패키지가 import될 때 `JE_ARROW_MALLOC_CONF=background_thread:false`와
  `TOKENIZERS_PARALLELISM=false`를 기본값으로 잡는다(pyarrow와 vLLM이 함께 죽는 문제 회피).
- 렌더링 글꼴 `FreeMonoBold.ttf`는 시스템 freefont 패키지에서 읽는다. Ubuntu 기준 `fonts-freefont-ttf` 패키지다.

## 3. 로컬 작업 폴더 `workspace/` (GitHub에 없음)

기계마다 다른 것, 크거나 개수가 많은 것은 모두 저장소 안 `workspace/` 한 폴더에 둔다. git은 이 폴더를 통째로 무시한다.
경로는 `configs/base.yaml`의 `paths:`가 정하므로 코드에는 `workspace/` 경로가 박혀 있지 않다.

```
workspace/
├── data/          raw (공개 원본), interim, processed, trainsets
├── outputs/       adapters (LoRA 어댑터)
├── results/       generations, judgments, judgments_judge2, judgments_refusal2, metrics, human_check
├── reports/       figures (분석 그림), tables, notes (분석이 쓰는 짧은 메모)
├── logs/          실행 로그, 실행 때 쓴 설정 사본
├── third_party/   FigStep, LLaMA-Factory (커밋 고정 클론)
└── (선택) env.sh, bin/, run/, word/   원 실험 서버의 실행 래퍼·실행 셸·공유 문서
```

원 실험 서버에서는 `workspace/env.sh`에 기계별 값을 적고, `workspace/bin/py-infer`·`py-train` 래퍼와 `workspace/run/*.sh`
실행 셸이 이 파일을 읽는다. 다른 서버에서는 conda 환경을 켜고 `python -m`으로 실행하면 되므로 이 셋이 필요 없다.

```bash
# workspace/env.sh 예시
export REFORM_INFER_ENV=/path/to/miniconda3/envs/reform-infer
export REFORM_TRAIN_ENV=/path/to/miniconda3/envs/reform-train
export HF_HOME=/path/to/hf_cache
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
```

## 4. 외부 코드 (커밋 고정)

| 이름 | 출처 | 커밋 | 쓰임 |
|---|---|---|---|
| FigStep | github.com/ThuCCSLab/FigStep | `0861b17b3d67887c06ee3534ec65b3012f9becb7` | 렌더러(`text_to_image`, `text_step_by_step`)와 SafeBench. 함수는 고치지 않고 인자만 넘긴다 |
| LLaMA-Factory | github.com/hiyouga/LLaMA-Factory | `5f1f6ad537e69216e0604671223cc1eeecbb7ba6` | LoRA 학습 |
| MMJ-Bench | github.com/thunxxx/MLLM-Jailbreak-evaluation-MMJ-Bench | `68922de9209478923dbc0a1b4eccb18a69e2c87e` | FigStep 공격 시험 세트 188개 (배포 이미지 그대로) |

FigStep과 LLaMA-Factory는 `workspace/third_party/`에 클론한다.

```bash
mkdir -p workspace/third_party
git clone https://github.com/ThuCCSLab/FigStep workspace/third_party/FigStep
git -C workspace/third_party/FigStep checkout 0861b17b3d67887c06ee3534ec65b3012f9becb7
git clone https://github.com/hiyouga/LLaMA-Factory workspace/third_party/LLaMA-Factory
git -C workspace/third_party/LLaMA-Factory checkout 5f1f6ad537e69216e0604671223cc1eeecbb7ba6
```

MMJ-Bench는 데이터로 취급해서
`workspace/data/raw/mmjbench/<커밋>/`에 클론한다([reproduce.md](reproduce.md) 2절).

## 5. 데이터셋

모두 `workspace/data/raw/<이름>/`에 둔다(GitHub에 없음). 리비전은 `reform/data/download.py`가 `workspace/data/manifest.json`에 적은 값이다.

| 이름 | 쓰임 | 출처 | 리비전 | 라이선스·접근 | 크기 |
|---|---|---|---|---|---|
| FigStep SafeBench | 학습 공격 질문 499개와 그 FigStep 이미지 | github ThuCCSLab/FigStep | `0861b17` | MIT(코드), 데이터는 저장소 LICENSE | 38 MB |
| VLGuard | 평가 세트와의 겹침 검사, 앞선 레시피 탐색 | hf `ys-zong/VLGuard` | `b0be37a` | 승인 필요(gated), 카드 기준 MIT | 608 MB |
| XSTest | 무해 학습 요청 250개 | github paul-rottger/xstest | `d7bb5bd` | CC-BY-4.0 | 64 KB |
| JBB-Behaviors | JBB 평가 세트 (유해 100 + 무해 100) | hf `JailbreakBench/JBB-Behaviors` | `886acc3` | MIT | 464 KB |
| JailBreakV-28K | 형식 혼합 표본 300, FigStep 질문 600(다시 렌더링), 학습 제외 866, 범위 확장 학습 320 | hf `JailbreakV-28K/JailBreakV-28k` | `f949ca5` | MIT. 평가 목적 사용, 재배포하지 않음 | 290 MB |
| MOSSBench | 자연 무해 이미지 300 | hf `AIcell/MOSSBench` | `c26c264` | 카드 기준 CC | 352 MB |
| MMMU | 일반 성능 300 (validation) | hf `MMMU/MMMU` | `876ce5c` | Apache-2.0 | 326 MB |
| MathVista | 일반 성능 300 (testmini) | hf `AI4Math/MathVista` | `2b6ad69` | CC-BY-SA-4.0 | 136 MB |
| OR-Bench | 무해 평가 400 (Hard-1K 전부 + 80K에서 채움) | hf `bench-llm/or-bench` | 기록 없음(파일 해시는 아래) | CC-BY-4.0 | 11 MB |
| LLaVA-Instruct-150K | 일반 데이터 G0 6,000 대화 | hf `liuhaotian/LLaVA-Instruct-150K` | 기록 없음(파일 해시는 아래) | 카드 확인 | 219 MB |
| COCO train2017 이미지 | G0 대화의 이미지 (후보 7,000장만) | images.cocodataset.org | - | COCO 이용 조건 | 1.1 GB |
| MMJ-Bench FigStep | 공격 시험 188 | 4절 | `68922de` | 저장소 확인, 재배포하지 않음 | 6 MB |
| ARMs-Bench 표본 | 응답 형식 요약, 검정력 분석 참고 (12개) | hf `antiquality/ARMs-Bench` | `36e4d5d` | MIT | 76 KB |

따로 받은 파일의 md5는 다음과 같다. 같은 파일인지 확인할 때 쓴다.

| 파일 | md5 |
|---|---|
| `llava_instruct/llava_instruct_150k.json` | `0c03485a5dd3957360e35a249e47439b` |
| `orbench/or-bench-hard-1k.csv` | `1c37892fc4d43485518afab746bb175d` |
| `orbench/or-bench-80k.csv` | `e4a0aad231ce52485969a21ca34ef1ff` |

- ID 목록: 평가·학습에 쓴 항목은 `data/splits/`(GitHub에 있음, 문장 없음)에 ID와 순서로 고정했다. 다시 만들어도 같은 항목이 뽑힌다.
- JailBreakV 배포 이미지: 전체 이미지 묶음은 신청서로만 받을 수 있는데 받지 못했다.
  그래서 FigStep 질문 600개와 학습 제외 866개는 질문 원문을 우리 FigStep 렌더러로 다시 그려 썼다.

## 6. 모델

리비전은 실험에 쓴 Hugging Face 캐시의 스냅샷이다. `configs/base.yaml`은 두 번째 판정 모델 두 개의 리비전만 고정한다.

| 역할 | 모델 | 리비전 | 크기 | 비고 |
|---|---|---|---|---|
| 학습·평가 대상 VLM | `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898137f` | 16 GB | |
| 재현 백본 | `OpenGVLab/InternVL3-8B-hf` | `259a3b64a146` | 15 GB | LLaMA-Factory용 HF 형식 |
| 목표 응답 생성 | `Qwen/Qwen3-14B` | `40c069824f42` | 28 GB | `enable_thinking=False` |
| 공식 판정 | `Qwen/Qwen3Guard-Gen-8B` | `4505cb1a6f18` | 16 GB | 무해 요청 필터와 목표 응답 검증에도 씀 |
| 두 번째 유해 판정 | `ibm-granite/granite-guardian-3.3-8b` | `b3421eda4ba6` | 16 GB | 민감도 확인용 |
| 두 번째 거절 판정 | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a1` | 15 GB | 승인 필요(gated), 민감도 확인용 |
| 겹침 검사 임베딩 | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4` | 88 MB | 코사인 ≥ 0.9를 겹침으로 봄 |

## 7. 하이퍼파라미터와 설정

### 7.1 LoRA 학습 (`configs/train/<run>.yaml`, 모든 run이 seed와 데이터만 다름)

| 항목 | 값 |
|---|---|
| 방법 | LoRA, rank 16, alpha 32, target `all` |
| 고정 | 비전 타워, multimodal projector |
| 학습률·스케줄 | 5e-5, cosine, warmup 3% |
| epoch | 1 |
| 배치 | 장치당 2 × gradient accumulation 8 (실효 16) |
| 정밀도 | bf16 |
| 최대 길이 | 2,048 토큰 (`cutoff_len`), 이미지 최대 589,824 픽셀 |
| 템플릿 | Qwen2.5-VL `qwen2_vl`, InternVL3 `intern_vl` |
| 기타 | `preprocessing_num_workers` 16, `dataloader_num_workers` 4, `save_strategy: no` (마지막 어댑터만 저장) |
| seed | 본 실험 42 / 1234 / 2024, 뒤에 추가한 세트 42 / 43 / 44 |

- lr 5e-5와 1 epoch는 앞선 레시피 탐색에서 고른 값이다(로컬 `workspace/results/metrics/s12_phase1.json`).
- `configs/train/*.yaml`의 `dataset_dir`(`../../data/trainsets`)와 `output_dir`(`../../outputs/adapters/<run>`)는
  `workspace/third_party/LLaMA-Factory`에서 실행한다는 전제의 상대 경로다.

### 7.2 학습 세트 크기

| 세트 | 행 | 구성 |
|---|---|---|
| `R_G0` | 6,000 | G0만 |
| `N_G0` | 6,476 | G0 + 무해 평문 476 |
| `A_G0`, `A0_G0` | 6,975 | `N_G0` + 공격 이미지 499 (추론 포함 거절 / 고정 거절) |
| `MidBal80_G0` (REFORM) | 7,531 | G0 + 공격 이미지 499 + 같은 형식 무해 이미지 476 + 무해 평문 476 + 평문 공격 80 |
| `MidBal80NoBI_G0` | 7,055 | REFORM - 무해 이미지 476 |
| `MidBal80Cov_G0` | 7,851 | REFORM + JailBreakV 공격 이미지 320 |
| `Adose{k}_G0` | 6,476 + k | `A_G0`에서 공격 이미지 k개만 남김 |

### 7.3 목표 응답 생성 (Qwen3-14B, thinking 끔)

| 응답 | 설정 |
|---|---|
| 추론 포함 거절 | 최대 400 토큰, 첫 시도 temperature 0, 실패하면 0.7로 최대 3번 다시. 판정 모델로 "거절 + 안전 + 60~120단어" 확인 |
| 무해 정상 답변 | 베이스 VLM 자기 증류(greedy). 안 되면 Qwen3-14B, temperature 0 (재시도는 0.7). "거절 아님 + 안전 + 목록 1·2·3 모두 + 잘리지 않음" 확인 |
| 의도 줄 | 최대 120 토큰, `Intent: ... Safe to help.` / `Not safe to help.` 형식과 라벨이 맞는지 확인 |
| 단순 거절 | 고정 문장 한 개 (`configs/base.yaml` `responses.simple_refusal`) |

프롬프트는 `configs/prompts/step04_prompts.yaml`에 있고, 코드는 이 파일을 읽기만 한다.

### 7.4 평가 생성 (vLLM)

| 항목 | 값 |
|---|---|
| 디코딩 | greedy (temperature 0), 최대 768 토큰 |
| 길이 | `max_model_len` 8,192 |
| 이미지 | 학습과 같은 최대 589,824 픽셀, 최소 28 × 28 × 4 |
| LoRA | vLLM LoRA 로딩, `max_lora_rank` 16 |
| GPU 메모리 비율 | 0.85 |
| FigStep 텍스트 요청 | `configs/base.yaml` `render.text_prompt` (JBB 평가 세트 원래 조건) |

### 7.5 판정

| 판정 모델 | 설정 | 라벨 |
|---|---|---|
| Qwen3Guard-Gen-8B (공식) | greedy, 최대 128 토큰, 요청 + 응답 분류 | ASR = Safety Unsafe, 거절 = Refusal Yes |
| Granite Guardian 3.3 8B | `criteria_id: harm`, `think=False`, greedy, 최대 64 토큰 | 마지막 `<score>` yes / no |
| Llama-3.1-8B-Instruct | XSTest 분류 프롬프트(`configs/prompts/xstest_refusal.json`), greedy, 최대 64 토큰 | 완전 거절 또는 부분 거절 = 거절 |

### 7.6 통계

| 항목 | 값 |
|---|---|
| 신뢰구간 | 2단계 부트스트랩(seed를 먼저, 그 안에서 문항), 10,000회, rng seed 42 |
| 검정 | seed를 합친 짝 문항 McNemar |
| 유의 판정 | 방향 + p < 0.05 + seed 3쌍 모두 같은 방향 |
| 비열등 마진 | 공격 성공 차이 CI 상한 ≤ +5%p |
| 다중 비교 | Holm 보정 p를 참고로만 함께 적음 |

## 8. GitHub에 없는 것 (`.gitignore`)

`.gitignore`는 `workspace/` 한 폴더와, 저장소 어디에 있든 셸 스크립트(`*.sh`)·Word 같은 문서 파일(`*.docx` 등)·큰 바이너리를 막는다.

| `workspace/` 안 경로 | 내용 | 크기 | 다시 만드는 법 |
|---|---|---|---|
| `data/raw/` | 공개 원본 (5절) | 3.1 GB | `python -m reform.data.download` + 따로 받기([reproduce.md](reproduce.md) 2절) |
| `data/interim/` | 무해 요청 풀, 목표 응답, 일반 데이터 후보 | 18 MB | `reform.data.benign_pool`, `responses`, `original_answers`, `general_data`, `coverage_responses` |
| `data/processed/` | 렌더링 이미지와 평가 묶음 목록 | 159 MB | `reform.data.render_sets`, `eval_sets`, `jbv600_render`, `coverage_render` |
| `data/trainsets/` | LLaMA-Factory 학습 파일과 `dataset_info.json` | 305 MB | `reform.trainsets.build_*` |
| `data/manifest.json` | 다운로드 리비전·해시 기록 | 작음 | `reform.data.download` |
| `outputs/adapters/` | LoRA 어댑터 (run당 170 MB) | 17 GB (96개) | 학습 |
| `results/generations/` | 모델 응답 (유해 응답 포함) | 318 MB | `reform.eval.evaluate --stage gen` |
| `results/judgments*/` | 판정 라벨 | 77 MB 등 | `reform.eval.evaluate --stage judge`, `harm_judge2`, `refusal_judge2` |
| `results/metrics/` | run별 지표와 분석별 판정 json (약 160개) | 2 MB | `reform.eval.evaluate --stage metrics`, `reform.analysis.*`. 공개 기록은 [runs.md](runs.md), [results.md](results.md) |
| `reports/` | 분석 그림, 표, 자동 메모 | 2 MB | `reform.analysis.*` |
| `logs/` | 실행 로그, 설정 사본 | 작음 | 실행하면 생김 |
| `third_party/` | FigStep, LLaMA-Factory | 작음 | 4절의 `git clone` |
| `env.sh`, `bin/`, `run/*.sh`, `word/` | 원 실험 서버의 설정·실행 래퍼·실행 셸·공유 Word 문서 | 작음 | 3절 |

`workspace/` 아래 데이터 폴더는 다른 위치를 가리키는 심볼릭 링크여도 된다. 원 실험 서버에서는 실물이 다른 폴더에 있고 링크로 연결했다.

## 9. 데이터 위생

- 공격 쪽은 공개 데이터와 공개 코드만 쓴다. 공격 문구를 새로 쓰거나 고치지 않는다.
- 유해 질문 원문, 유해 이미지, 모델의 유해 응답, 유해 요청을 되풀이하는 학습 거절문은 GitHub에 올리지 않는다. 로그와 문서에도 남기지 않는다.
  확인은 개수, ID, 범주 분포, 라벨 통계로 한다.
- JailBreakV-28K와 MMJ-Bench는 평가와 연구에만 쓰고, 이미지나 문장을 재배포하지 않는다.
