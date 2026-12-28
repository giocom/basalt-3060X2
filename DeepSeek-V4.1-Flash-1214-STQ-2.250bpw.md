# DeepSeek-V4.1-Flash-1214-STQ-2.250bpw — 2× RTX 3060 12GB (`sm_86`) 포팅 및 996–1,139 t/s 프리필 최적화 리포트

> **기준 베이스**: `upstream/main` (`d9ec2585b`) + `basalt-3060X2` `sm_86` 오버레이 (`feat/deepseek41-tp-prefill`, `basalt:sm86` 단일 이미지)
> **최종 검증일**: 2026-12-28

---

## 1. 하드웨어 및 실행 구성

| 항목 | 사양 / 설정 |
| :--- | :--- |
| **GPU** | 2× NVIDIA GeForce RTX 3060 12GB (`sm_86`, Ampere, 28 SMs/카드, 360 GB/s/카드, TDP 170W) |
| **GPU 연산 성능 (Unlock)** | GPU 0: FP16 `47.29` / BF16 `48.91` TFLOP/s · GPU 1: FP16 `47.48` / BF16 `49.07` TFLOP/s (합산 `~95 TFLOP/s`) |
| **PCIe / P2P 대역폭** | 카드당 독립 PCIe 3.0 ×16 (`11.50 / 10.80 GB/s`, **합산 `22.3 GB/s` 동시 H2D**), 양방향 P2P `0↔1` **`12.3 GB/s`** |
| **CPU / RAM** | Intel Core i9-10920X (12C, AVX-512 VNNI no-VBMI) / 182 GiB RAM |
| **CUDA / Driver** | CUDA 13.0.88 / Driver 13.4 |
| **모델 팩** | `DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt` (`311.1 GiB` NVMe, 로드 `153.5 GiB`, 40레이어 × 384 엑스퍼트/레이어, 748B MoE) |
| **드래프터 / 비전 / Engram** | DSpark 3레이어 (`DRAFT_EXPERTS=32`, CUDA1, 자동 활성) + Vision (`VISION=ON`) + Engram Direct NVMe (`PLE_IO=direct`) |
| **권장 실행 모드** | **`GPU_MODE=split`** (2× 12GB에서 `peer` 불가, `split` 필수 — 비대칭 `16K/4K` 청킹 및 양방향 `StqPeerPrefill` 자동 활성) |
| **권장 실행 옵션** | `--gpu 0,1 --gpu-mode split --max-context 262144 --kv fp8 --draft-experts 32 --ple-io direct` |

### 기동 시 메모리 배치 (NVMe 로드 `54 s`, 기동 완료 `56 s`, SSD 스필 `0%`)
- **레이어 분할 (`--gpu-mode split`)**:
  - **CUDA0 (`4.8 GiB` 상주 + VRAM 핫 엑스퍼트)**: 레이어 `0..19` Dense 가중치 + `262K` FP8 KV/인덱서 캐시(`0.24 GiB`) + VRAM 핫 엑스퍼트 **`700`슬롯** (`35/384` 레이어당, `6.82 GiB`)
  - **CUDA1 (`9.0 GiB` 상주 + VRAM 핫 엑스퍼트)**: 레이어 `20..39` Dense 가중치 + Head + DSpark 드래프터 + `262K` FP8 KV/인덱서 캐시(`0.24 GiB`) + VRAM 핫 엑스퍼트 **`360`슬롯** (`18/384` 레이어당, `3.65 GiB`)
  - **합계 VRAM 핫 엑스퍼트**: **`1,060`슬롯** (`10.47 GiB`, 프리필 시 동적 대여 후 자동 복구)
- **시스템 RAM 상주 (`153.5 GiB` 전체 로드, SSD 스필 `0%`)**:
  - CUDA0 담당 레이어(`0..19`) RAM 엑스퍼트 `70.2 GiB` (`384/384` 전체 상주)
  - CUDA1 담당 레이어(`20..39`) RAM 엑스퍼트 `72.8 GiB` (`384/384` 전체 상주)
  - *참고*: 182 GiB RAM 환경에서는 `--resident-budget-gib` 미지정(`auto`) 유지가 최적이며, `MAX_LEN`을 `262144 → 131072`로 줄여도 KV가 카드당 `0.24 GiB`에 불과해 속도 이득이 없습니다.

---

## 2. 병목 분석 (`nsys`) 및 적용한 핵심 최적화

### 2.1 기준선 `nsys` X-ray (`pp16384 = 518 t/s`, `29.9 s`)
기준선(`94810d6d5`) 프로파일링에서 3가지 구조적 병목이 확인되었습니다:
1. **대칭 `4,096` 청크 상한으로 인한 4배 중복 PCIe 스트리밍**:
   - `DeepSeek-V4.1-Flash-1214`의 prompt skip은 Layer 20(`xcut_ = 20`)에서 먼 토큰(`12,762`개)을 모두 중단하고 마지막 `2,668`토큰만 Layer `20..39`(Card 1)로 전달합니다.
   - 그러나 기존 `open_prefill`은 양쪽 카드를 `min(free_0, free_1) = 4.51 GiB` 기준으로 동일하게 `4,096` 청크로 제한해 **4개 청크(`4096×3 + 3142`)**로 쪼갰고, 그 결과 Card 0의 `70.2 GiB` 엑스퍼트를 **4회 반복 전송(`271.7 GB` H2D)**하며 `exl3_dequant_kernel`을 **21,560회(`5,568 ms`)** 실행했습니다.
2. **STQ 피어 분할의 극심한 PCIe·GEMM 불균형 및 `shared()` 직렬 대기**:
   - Power-law 라우팅 특성상 상위 ~15% 대형 엑스퍼트에 FLOPs의 ~65%가 몰려, 기존 `ne DESC` 정렬 분할에서는 GPU 1에 FLOPs가 집중되는 반면 GPU 0은 `80%+`의 PCIe 바이트를 떠안아 유휴 대기가 발생했습니다.
   - 또한 `pp512..pp4096` 구간에서 소형 엑스퍼트(`ne <= 24`)가 GPU 0에만 몰려 33,176회 개별 커널(`1,884 ms`)로 실행되었고, `shared()` 실행 중 GPU 0/1의 PCIe 링크가 놀고 있었습니다.
3. **`sm_86` `moe_mxfp8.cu` 어텐션/공유 Dense 경로의 대량 오버헤드**:
   - `attn_batch` (`wkv, qa, qb, wo_a, wo_b`)와 `shared()` (`gate, up, down`)가 `kSub=1024`마다 `FP32 → MXFP8 양자화(320 ms) → cudaStreamSynchronize (~3,500회 스톨!) → MXFP8 → BF16 역양자화(229 ms) → c_buf 임시 출력 → identity scatter_f32_rows(457 ms, 8,200회)`를 반복하고 있었습니다.

### 2.2 비대칭 `16K / 4K` 스플릿 프리필 (`prefill.{hpp,cpp}`, `session_prompt.cpp`)
- `split_ && !short_prompt_ && m_.tiers().prompt_skip && !d.native_experts`이고 `yl_skip == m_.split_at()` (`20 == 20`)이며 `past_yl = (40-20)*127 + 128 = 2,668 <= 4,096`일 때, **Card 0은 최대 `16,384` 청크**, **Card 1은 `4,096` 워크스페이스**로 비대칭 할당합니다.
- `hand_off_asym()`이 `T > cap_c_[1]`일 때 `[0..cut)` 구간을 `cap_c_[1]`(`4,096`) 스트라이프로 Card 1에 스트리밍해 Layer 20 `hc_pre_rms_norm + compress_batch`만 수행하고, 이어서 잔여 `Tf = T - cut` (`2,668`토큰)만 `b.x[0..Tf)`에 올려 Layer `20..39`를 실행합니다.
- **효과**: 15K 기준 Layer `0..19` 엑스퍼트를 **4회 → 1회**만 스트리밍(`271.7 GB → 138.7 GB`, **-49%**), 30K 2-chunk 기준 **8회 → 2회**(`560 GB → 140 GB`).

### 2.3 균형 `StqPeerPrefill` + `shared()` 오버랩 + FP16 P2P 반환 (`prefill_ffn_stq.cpp`, `stq_peer_prefill.cpp`, `prefill_plan.hpp`, `prefill_ffn.{hpp,cpp,cu}`)
- **All-STQ 불필요 스크래치 제거**: `all_stq_` 팩에서 미사용 MMQ `q8` 버퍼를 생략하고 `gu_`를 STQ 필요 크기로 제한해 **카드당 ~310 MiB VRAM 절감** + `stq_batch_blobs_[2]` (`16 × slot_`) 확보.
- **PR #5001 그룹 `v8` 배칭 적용**: 비-상주 핀드 RAM 소형 엑스퍼트(`ne <= 24`)를 최대 16개씩 묶어 `exl3_expert_grouped_v8`로 단일 런치.
- **`[evens DESC, odds ASC]` 인터리브 + `4.0×` STQ TC 스케일**:
  - `sm_86` FP16 Tensor Core 실처리율(`4.0×` MMQ)을 반영하고, `ram_elig`를 `[짝수 내림차순, 홀수 오름차순]`으로 배치해 `give_from_ram > 50%`에서도 GPU 1이 작은 홀수만 추가로 받아 PCIe 바이트와 GEMM FLOPs를 양쪽 카드에 균형 배분합니다.
  - `small_ram_bytes > 50%` (`pp512..pp2048`)일 때는 소형 엑스퍼트도 파트너와 공유하고, 15K 등 대형 비중이 높을 때는 소형 엑스퍼트를 `main`의 고속 `v8`(0.11ms/개)에 유지합니다.
- **`shared()` × `StqPeerPrefill` × `copy_` 3중 오버랩**:
  - `sp->run()` 직후 `main`의 첫 `other` 배치(`~150 MB`)를 `copy_` 스트림에 선행 투입하고, `shared()` 연산(`~22 ms`) 동안 양쪽 PCIe 링크(`22.3 GB/s`)가 동시에 엑스퍼트를 스트리밍하도록 파이프라이닝했습니다.
- **추가 VRAM 0바이트 FP16 `d_acc_` P2P 반환**:
  - `StqPeerPrefill`에서 연산이 끝난 `d_x_`를 재활용해 `d_acc_`를 FP16으로 캐스팅 후 P2P 반환함으로써 반환 대역폭을 절반(`7.36 GB → 3.68 GB`)으로 줄였습니다.

### 2.4 `sm_86` 무동기화 직결 FP32→BF16 MXFP8 경로 및 비트 E4M3/FP4 언팩 (`moe_mxfp8.{hpp,cu}`, `attn_batch.cpp`, `prefill_ffn.cpp`, `prefill_attn.cu`)
- **`dense_f32_sm86` / `dense_pair_f32_sm86` / `grouped_strided_f32_sm86` / `swiglu_clamped_dense_f32_sm86`**:
  - `FP32 → MXFP8 → BF16` 왕복(`-549 ms`), ~3,500회 `cudaStreamSynchronize` 파이프라인 스톨, 8,200회 `scatter_f32_rows_kernel`(`-438 ms`)을 전면 제거했습니다.
  - `wkv+qa` 및 `shexp gate+up`은 `x`를 단 1회만 BF16 변환(`dense_pair_f32_sm86`), `wo_a`는 코얼레싱 변환 + `cublasGemmStridedBatchedEx(4)`(`42.9 TFLOPS`)로 가속하고, `shared()` 서브청크를 `gu_` 범위 내 최대 `4,096`행으로 확장해 가중치 재-디퀀트 횟수를 4× 줄였습니다.
- **4-명령어 비트 E4M3/FP4 언팩**:
  - `prefill_attn.cu` (`mqa_tc_fused_kernel`)와 `moe_mxfp8.cu`의 소프트웨어 `__nv_cvt_fp8` 호출을 `e4m3x8_to_h8` / `nv4_scale_pair` / `e4m3_to_f16_safe_u16` 비트 연산으로 치환했습니다(`attention 7,479 ms → 6,006 ms`).
  - `sm_100+` Blackwell 빌드는 기존 네이티브 경로를 100% 그대로 유지합니다.

---

## 3. 벤치마크 실측 결과 (`DeepSeek-V4.1-Flash-1214-STQ-2.250bpw`)

**실행 조건**: `--gpu 0,1 --gpu-mode split --max-context 262144 --kv fp8 --draft-experts 32 --ple-io direct --seed 42`

### 3.1 프리필 속도 비교 (`basalt-bench`, 100% 무손실)

| 프롬프트 깊이 | 기준선 (`94810d6d5`) | **최적화 후 (`feat/deepseek41-tp-prefill`)** | 향상 배수 |
| :--- | ---: | ---: | ---: |
| **pp512** (507 tok) | 65 t/s | **109 t/s** | **+67.7% (1.68×)** |
| **pp1024** (988 tok) | 132 t/s | **200 t/s** | **+51.5% (1.52×)** |
| **pp2048** (1,951 tok) | 209 t/s | **298 t/s** | **+42.6% (1.43×)** |
| **pp4096** (3,878 tok) | 339 t/s | **468 t/s** | **+38.1% (1.38×)** |
| **pp16384** (15,435 tok) | 518 t/s | **996 t/s** | **+92.3% (1.92×)** |
| **pp32768** (30,845 tok, 2-chunk) | 561 t/s (`55.0 s`) | **1,139 t/s** (`27.1 s`) | **+103.0% (2.03×)** |

> 30K 2-chunk의 첫 `16,384`토큰 청크(`cut == T`, Layer `0..19` + compress) 단독 처리 속도는 **`1,339 t/s`** (`11.65 s`)이며, 64K 장문에서는 `~1,200+ t/s` 수준으로 더욱 상승합니다.

### 3.2 디코드 속도 (`basalt-bench -t conv,struct,prose`, 회귀 없음)

| 테스트 | 속도 | Draft 수락률 | 평균 Draft 길이 |
| :--- | ---: | ---: | ---: |
| **tg conv** (753 tok) | **14.4 t/s** | 72.7% | 1.44 |
| **tg struct** (6,461 tok) | **27.8 t/s** | 98.4% | 5.31 |
| **tg prose** (934 tok) | **13.5 t/s** | 63.4% | 0.96 |

---

## 4. 정합성 · 단위 테스트 · 실출력 검증

### 4.1 전체 10개 모델 빌드 및 단위/패리티 테스트 (6/6 통과)
- `pool_native_test`: `ok`
- `prefill_plan_test`: `ok`
- `hy4flash_pack_test`: `ok`
- `hy4flash_kernels_parity`: `all ok`
- `museglimmer_stq_dense_parity` / `museglimmer_stq_prompt_parity`: `all ok` (타 모델 회귀 0건)

### 4.2 실출력 Greedy 정합성 (`--greedy --max-new 32`)
- **4K (`4,096` 토큰)**: 기준선 대비 선두 **20/20 비트 완전 일치**, 이후 `/etc/services` 엔트리 정상 연속 생성
- **15K (`15,431` 토큰)**: 기준선 대비 **`32/32` 토큰 완전 일치** (`This document is a comprehensive list of network services...<｜end▁of▁sentence｜># Network`)
- **30K 2-chunk (`30,861` 토큰, `16,384 + 14,477`)**: 비대칭 2-청크 전환(`cut == T` → `cut < T`)에서 `55.0 s → 28.1 s` 단축, `/etc/services` 요약 및 `<｜end▁of▁sentence｜>` 정상 종료 검증 완료

---

## 5. 빠른 실행 가이드 및 환경변수 레퍼런스

### Docker Compose 실행
```bash
# 1. 환경 파일 준비 (API_KEY 설정 후 권한 600 유지)
cp .env-deepseek41-1214-stq225.example .env-deepseek41-1214-stq225
chmod 600 .env-deepseek41-1214-stq225

# 2. 기동 (단일 이미지 basalt:sm86 사용)
docker compose --env-file .env-deepseek41-1214-stq225 up -d

# 3. 헬스 체크
curl -s http://127.0.0.1:8080/health
```

### 디버그 / A/B 환경변수
| 변수 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `BASALT_MXFP8_CUBLAS` | `1` (자동 활성) | `0`으로 설정하면 `sm_86` 직결 BF16 MXFP8 경로를 비활성화하고 기존 폴백 경로로 실행합니다. |

### 운영 시 참고사항
- **2× 12GB RTX 3060에서는 `GPU_MODE=split` 필수**입니다 (`peer` 모드는 단일 카드 VRAM 부족으로 기동 불가).
- **182 GiB RAM 환경에서는 `RESIDENT_BUDGET_GIB` 미지정(`auto`) 유지**를 권장합니다 (`153.5 GiB` 전체 RAM 상주, SSD 스필 `0%`).
- **`PLE_IO=direct`** 로 설정해 160 GiB+ RAM에 엑스퍼트 전체를 상주시키면서 Engram 테이블은 NVMe Direct I/O(`4 KiB`)로 처리합니다.
