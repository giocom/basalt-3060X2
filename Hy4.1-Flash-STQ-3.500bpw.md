# Hy4.1-Flash-STQ-3.500bpw — 2× RTX 3060 12GB (`sm_86`) 포팅 및 1,171 t/s 프리필 최적화 리포트

> **기준 베이스**: `upstream/main` (`d9ec2585b`, PR #5001 · #4710 · #3502 · Hy4.1-Flash 공식 라우팅 프로필 포함) + `basalt-3060X2` `sm_86` 오버레이 (`e0e6487bc`, PR #18 머지 완료, `basalt:sm86` 단일 이미지)
> **최종 검증일**: 2026-12-28

---

## 1. 하드웨어 및 실행 구성

| 항목 | 사양 / 설정 |
| :--- | :--- |
| **GPU** | 2× NVIDIA GeForce RTX 3060 12GB (`sm_86`, Ampere, 28 SMs/카드, 360 GB/s/카드, TDP 170W) |
| **GPU 연산 성능 (Unlock)** | GPU 0: FP16 `47.29` / BF16 `48.91` TFLOP/s · GPU 1: FP16 `47.48` / BF16 `49.07` TFLOP/s (합산 `~95 TFLOP/s`) |
| **PCIe / P2P 대역폭** | 카드당 독립 PCIe 3.0 ×16 (`10.36 GB/s` 단독 / **`20.73 GB/s` 동시 H2D**), 양방향 P2P `0↔1` **`12.3 GB/s`** |
| **CPU / RAM** | Intel Core i9-10920X (12C, AVX-512 VNNI no-VBMI) / 182 GiB RAM |
| **CUDA / Driver** | CUDA 13.0.88 / Driver 13.4 |
| **모델 팩** | `Hy4.1-Flash-STQ-3.500bpw-exp.basalt` (`~131 GB` 디스크, 로드 `68.5 GiB`, 42레이어: Dense 2 + MoE 40 × 512 엑스퍼트/레이어, STQ 엑스퍼트 총 `65.4 GB`) |
| **드래프터 / 비전 / Engram** | DFlash 5레이어 (`0.56 GiB`, CUDA1, 자동 활성) + SigLIP2 비전 + Engram RAM 상주 (`--ple-io ram`) |
| **권장 실행 모드** | **`GPU_MODE=split`** (256토큰 이상 프리필 시 **Token-Parallel Single-Pass Prefill** 자동 활성) |
| **권장 실행 옵션** | `--gpu 0,1 --gpu-mode split --kv fp8 --max-context 262144 --vram-reserve-mib 300 --ple-io ram --expert-profile /opt/basalt/data/profiles/hy41flash-42x512.prof` |

### 기동 시 메모리 배치 (로드 시간 `~7–8 s`, SSD 스필 0%)
- **레이어 분할 (`--gpu-mode split`)**:
  - **CUDA0 (`10.1 GiB`)**: 레이어 `0..19` Dense 가중치 + KV/인덱서 캐시 + VRAM 핫 엑스퍼트 **`2,755`슬롯** (`~144/512` 레이어당, 28%)
  - **CUDA1 (`10.2 GiB`)**: 레이어 `20..41` Dense 가중치 + Head + DFlash 드래프터(`0.56 GiB`) + KV/인덱서 캐시 + VRAM 핫 엑스퍼트 **`2,002`슬롯** (`~90/512` 레이어당, 18%)
  - **합계 VRAM 핫 엑스퍼트**: **`4,757`슬롯** (`~13.9 GiB`, 업스트림 `eddc9535d` all-STQ MMQ 스크래치 제거로 추가 슬롯 확보)
- **시스템 RAM 상주 (`60.9 GiB`, SSD 스필 `0%`)**:
  - CUDA0 담당 레이어 RAM 엑스퍼트 `26.2 GiB` (`512/512` 전체 상주) + CUDA1 담당 레이어 RAM 엑스퍼트 `34.7 GiB` (`512/512` 전체 상주)
- **프리필 시 동적 VRAM 대여 (`partial_lend`)**:
  - Token-Parallel 경로는 카드당 프롬프트 행 수를 절반(`R/2`)으로 줄여 버퍼 VRAM을 `~2.5 GiB/카드` 절감하며, 프리필 중에도 **`1,600~2,700+`개** 핫 엑스퍼트를 VRAM에 유지한 채 실행 후 즉시 복구(`reclaim`)합니다.

---

## 2. `sm_86` 포팅 · 버그 수정 · 최적화 아키텍처

### 2.1 `sm_86` 기본 지원 및 치명적 버그 수정
1. **`dfly_kernels.cu` `sm_86` 폴백 (PR #16)**:
   - 드래프터 greedy 경로에 `sm_86` unfused 폴백 추가 및 `docker-compose.yml`에 `PLE_IO` 전달 연결.
2. **페어 `Q8_PLANES` 스케일 오프셋 NaN 버그 수정 (`session_ops.cpp`, `session_moe.cpp`, PR #18)**:
   - 페어 `Q8_PLANES` 텐서(`attn_q_a/attn_kv_a_mqa`, `ffn_gate/ffn_up`, `ffn_gate_shexp/ffn_up_shexp`)는 두 텐서의 int8 코드 뒤에 공용 FP16 스케일을 배치(`w->q8_planes_scales`)합니다.
   - 초기 PR #17에서 이를 무시하고 `w->ptr + n_out * n_in`을 읽으면서 128토큰 이상 프롬프트(예: OpenWebUI 시스템 프롬프트 포함 요청)에서 라우터 NaN → 511/512 엑스퍼트 스킵 → `T 0` (`'!!!!'`) 반복 출력이 발생하던 문제를 4개 호출 지점 모두에서 수정했습니다.
3. **`stq_peer_prefill.cpp` sticky CUDA 에러 수정**:
   - `cudaDeviceEnablePeerAccess`가 `cudaErrorPeerAccessAlreadyEnabled`를 반환할 때 `cudaGetLastError()`를 호출하지 않아 이후 `copy_from_mapped` 런치가 실패하던 업스트림 버그를 수정했습니다 (`BASALT_HY4_TP_PREFILL=0` 폴백 안정화).

### 2.2 `sm_86` Dense · Attention · MoE 커널 최적화
- **`src/models/hy4flash/kernels/ops.cu` & `session_ops.cpp`**:
  - 정수 나눗셈 없는 2D `dim3` 벡터화 `dequant_q8_planes_to_f16_kernel` 및 `pack_heads_f32_to_f16_kernel` 구현.
  - `q8_f16_gemm` (FP16→FP32 cuBLAS Tensor Core): `sm_86`에서 업스트림 `q8_gemm.cu` 대비 실제 정상 출력 기준 **+21%** 빠름 (`585 → 710 t/s`).
  - `heads_product`를 Strided-Batched FP16 cuBLAS로 가속.
- **`src/models/hy4flash/session_moe.cpp`**:
  - `moe_router` BF16 cuBLAS + `router_select` 경로 적용, `moe_head` 가중치 외부 루프 1회 디퀀트화.
- **`src/models/hy4flash/kernels/mla.cu`**:
  - `QK^T`는 FP32 정밀도를 유지하면서 `PV`에 FP16 MMA 및 `__expf` 적용.

### 2.3 핵심 돌파구 — Token-Parallel Single-Pass STQ Prefill (`src/models/hy4flash/session_tp_prefill.cpp`)
기존 `--gpu-mode split`의 근본 병목은 `nsys` 프로파일링으로 확인되었습니다:
- 단일 청크 + `StqPeerPrefill`에서는 MoE(~25%)만 공유되고 나머지 **Dense + Attention + HC(~75%)가 1장의 GPU에서만 직렬 실행**되어, 다른 카드가 **88% 유휴 상태**로 대기했습니다(`710 t/s` 상한).
- 반대로 멀티청크 2-스테이지 파이프라인은 `65.4 GB` STQ 엑스퍼트를 청크 수 `M`배만큼 PCIe로 재전송·재디퀀트해야 해 `~692 t/s`에서 막혔습니다.

**Token-Parallel Single-Pass Prefill**은 두 장벽을 동시에 제거합니다:
1. **토큰 50/50 분할 (`>= 256`토큰 자동 활성, `P_pool=4` 정렬)**:
   - 청크 `R`(최대 `16,512`토큰)을 Half 0(`R0`, GPU 0)과 Half 1(`R1`, GPU 1)으로 나누어 42개 전 레이어를 **양쪽 GPU에서 동시 병렬 실행**합니다.
2. **P2P 더블 버퍼링 레이어 가중치 스트리밍**:
   - 소유 카드의 레이어 Dense 가중치(`~80–100 MiB`, 최대 `205 MiB` 아레나 × 2슬롯)를 P2P(`12.3 GB/s`, `~6–8 ms`)로 게스트 카드에 비동기 전송하여 이전 레이어 연산(`~200 ms`) 뒤에 100% 은닉합니다. `Session::T(l, s)` / `F(l, s)`의 경량 `layer_override_` 훅으로 기존 커널을 그대로 재사용합니다.
3. **Sparse 레이어 Step 2a 양쪽 병렬화 (`tp_skip_idx_kv_`)**:
   - 21개 Sparse 레이어에서 GPU 0(Half 0)과 GPU 1(Half 1)이 동시에 `tp_fill_sparse_kv_and_pools`를 수행하고, Half 0의 KV 및 `ipool_`(`g_.idx_dim * sizeof(uint16_t)` stride)만 GPU 1로 P2P 복사한 뒤 Step 2b에서 중복 인덱서 KV 연산을 생략합니다.
   - 멀티청크/멀티턴(`chunk_pos0 > 0`)에서도 이전 프리픽스 링이 덮어쓰이지 않도록 `swa_tail_tmp` / `ival_tail_tmp` / `igate_tail_tmp`와 크로스-스트림 `ev_tmp_free` 이벤트를 사용합니다.
4. **비중복 50/50 단일 패스 STQ MoE + 로컬 `wsum_tokens` 환원**:
   - 레이어당 512개 엑스퍼트를 소유 카드 VRAM 상주 엑스퍼트 우선 배치 + 나머지 RAM 엑스퍼트 LPT 50/50 분할하여 **양쪽 독립 PCIe 3.0 ×16 링크(`20.0 GB/s` 실측)** 로 단 1회만 스트리밍합니다.
   - 각 GPU가 자신의 담당 엑스퍼트만 `wsum_tokens_kernel`(`if (m >= 0)`)로 먼저 로컬 합산한 뒤, 상대방 슬라이스(`[R0..R)` / `[0..R0)`)만 양방향 P2P로 교환(`14.0 GB → ~1.7 GB`, **8× 감소**)합니다.
5. **업스트림 PR #5001 × TP 시너지 (`<= 8K` 청크)**:
   - `max_chunk <= 8192` 구간에서는 `xlat_f32_full`을 함께 공급해 `pp512 / pp1024 / pp2048 / pp4096`에서도 양쪽 GPU가 동시에 PR #5001의 비-상주 소형 엑스퍼트 그룹 `v8` 배칭(`exl3_expert_grouped_v8`, 최대 16개 묶음)을 실행합니다.

### 2.4 `nsys` 프로파일링 검증 (14K 프리필)
- **GPU 연속 가동률**: GPU 0 **`83.9%`** (`9.63 s` busy) / GPU 1 **`85.1%`** (`9.77 s` busy) — 양쪽 부하 불균형 **1.2% 이내**
- **듀얼 PCIe H2D 실측**: GPU 0 `29.8 GB @ 10.12 GB/s` + GPU 1 `30.2 GB @ 9.88 GB/s` = **동시 `20.00 GB/s` (하드웨어 이론치 96.5%)** — `3.0 s` 전송 시간이 듀얼 GPU 연산 뒤에 완전 은닉

---

## 3. 벤치마크 실측 결과 (`Hy4.1-Flash-STQ-3.500bpw-exp`)

### 3.1 단계별 프리필 가속 추이 (100% 무손실 · 정상 출력 기준)

| 단계 | `pp4096` (3,569 tok) | `pp16384` (14,155 tok) | 비고 |
| :--- | ---: | ---: | :--- |
| 초기 기준 (`basalt-3060X2` 패치 전) | 335 t/s | 519 t/s | 무손실 |
| 업스트림 `q8_gemm.cu` 기준 | 395 t/s | 585 t/s | 무손실 |
| 수정된 `q8_f16_gemm` (TP 미적용) | 445 t/s | 710 t/s | `w->q8_planes_scales` 수정 (+21%) |
| **최종 (`Token-Parallel` + PR #5001 + `upstream/main` + GPU Unlock)** | **610 t/s** | **1,171 t/s** | 초기 대비 **2.26×**, 업스트림 대비 **2.00×** |

> **참고**: 초기 PR #17 직후 기록되었던 `pp4096 710 / pp16384 780 t/s` 수치는 `w->q8_planes_scales` 누락으로 MoE 엑스퍼트가 스킵되던 버그 상태의 비정상 수치였으며, 위 표는 모두 실출력 정합성이 검증된 100% 무손실 기준입니다.

### 3.2 최종 `basalt-bench` 전체 결과 (`e0e6487bc`, 10개 전체 모델 빌드)

실행 명령:
```bash
./bin/basalt-bench --model /mnt2/basalt/models/Hy4.1-Flash-STQ-3.500bpw-exp.basalt \
  -p 512,1024,2048,4096,16384 -t conv,struct,prose --seed 42 \
  -- --gpu 0,1 --gpu-mode split --max-context 262144 --kv fp8 --vram-reserve-mib 300
```

| 테스트 항목 | 엔진 속도 (`t/s`) | Wall (`t/s`) | Draft Accept % | Draft Len | 비고 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`pp512`** (481 tok) | **131** | 128 | - | - | TP + PR #5001 `v8` |
| **`pp1024`** (922 tok) | **234** | 230 | - | - | TP + PR #5001 `v8` |
| **`pp2048`** (1,804 tok) | **408** | 402 | - | - | TP + PR #5001 `v8` |
| **`pp4096`** (3,569 tok) | **610** | 603 | - | - | 단일 청크 TP |
| **`pp16384`** (14,155 tok) | **1,171** | 1,164 | - | - | 단일 청크 TP |
| **`pp28k`** (28,301 tok, 2-청크 참고) | **1,185** | - | - | - | 2-청크 TP 실측 |
| **`tg conv`** (1,200 tok) | **23.5** | - | 64.8% | 1.80 | 공식 Hy4.1 프로필 |
| **`tg struct`** (6,461 tok) | **44.0** | - | 99.3% | 6.81 | DFlash 5레이어 |
| **`tg prose`** (1,200 tok) | **21.1** | - | 52.5% | 1.17 | 공식 Hy4.1 프로필 |

### 3.3 튜닝 프리셋 비교 (`.env-hy41-flash-stg35.example` 내장)

| 프리셋 | 주요 옵션 | 프리필 | 디코드 기대치 | 품질 영향 |
| :--- | :--- | :--- | :--- | :--- |
| **Arm 1 (기본 권장)** | `MAX_LEN=262144`, `KV_CACHE=fp8`, 공식 프로필 | `pp4096 610` / `pp16384 1,171 t/s` | `conv 23.5 / struct 44.0 / prose 21.1 t/s` | **무손실 (0%)** |
| **Arm 2** | `MAX_LEN=131072`, `KV_CACHE=nvfp4` | Arm 1 동일 | 장문 누적 시 VRAM 여유 유리 | 라우팅 무손실 (KV만 NVFP4) |
| **Arm 3** | `ROUTE_PRIOR=0.01` | Arm 1 동일 | 디코드 +10~15% (`conv ~26 / struct ~50`) | 미세 손실 (KLD +0.014) |
| **Arm 4** | `ROUTE_PRIOR=0.03`, `ROUTE_TAIL_SKIP=12` | Arm 1 동일 | 디코드 +25~35% (`conv ~29 / struct ~58`) | 경량 손실 (KLD +0.04) |

---

## 4. 정합성 · 품질 · 라이브 기능 검증

### 4.1 단위 및 패리티 테스트 (전체 10개 모델 빌드, 6/6 통과)
- `pool_native_test`: 737 runs over 11 formats (0 mismatches) + 2,564 trellis runs (0 mismatches)
- `prefill_plan_test`: `ok`
- `hy4flash_pack_test`: PR #5001 staged small batching 4종 + `eddc9535d` MMQ scratch 5종 포함 전체 `ok`
- `hy4flash_kernels_parity`: `all ok`
- `museglimmer_stq_dense_parity` / `museglimmer_stq_prompt_parity`: `all ok` (타 모델 회귀 0건)

### 4.2 실출력 Greedy 정합성 (`TP=1` vs `TP=0`)
- **4K (`4,199` 토큰)**: **48 / 48 비트 완전 일치**
- **14K (`14,150` 토큰)**: **선두 25토큰 비트 완전 일치** (`25/32`, 이후 FP32 합산 순서 1-ULP 타이브레이크)
- **17K 2-청크 (`chunk_pos0 > 0`)**: **선두 8토큰 비트 완전 일치** (`TP=0` 29.9s vs `TP=1` 17.6s, 루프·깨짐 0건)

### 4.3 라이브 Docker 컨테이너 검증 (`basalt:sm86`, `d3408de7d933`)
1. **`/health`**: `200 OK` (`model: hy4.1-flash`, `images: true`, `api_key: true`)
2. **OpenWebUI 스타일 한국어 채팅 (175토큰 시스템 프롬프트)**:
   - 출력: `"만나서 반가워요, 오늘도 기분 좋게 도와드릴게요! 😊"` (`'!!!!'` 버그 완전 해소)
3. **12,841토큰 한국어 장문 니들 테스트**:
   - 프리필 + 91토큰 생성 합계 `15.27초` (실서비스 HTTP 프리필 `~1,150 t/s`), 문서 중간의 `"BASALT-3060-OK"` 정확 추출
4. **SigLIP2 비전 테스트** (파란 배경 + 중앙 빨간 정사각형 256×256 PNG):
   - 출력: `"배경은 선명한 파란색이고, 가운데에는 빨간색 정사각형이 놓여 있습니다."` 정확 인식

---

## 5. 빠른 실행 가이드 및 환경변수 레퍼런스

### Docker Compose 실행
```bash
# 1. 환경 파일 준비 (API_KEY 설정 후 권한 600 유지)
cp .env-hy41-flash-stg35.example .env-hy41-flash-stg35
chmod 600 .env-hy41-flash-stg35

# 2. 기동 (단일 이미지 basalt:sm86 사용)
docker compose --env-file .env-hy41-flash-stg35 up -d

# 3. 헬스 체크
curl -s http://127.0.0.1:8080/health
```

### 디버그 / A/B 환경변수
| 변수 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `BASALT_HY4_TP_PREFILL` | `1` (자동 활성) | `0`으로 설정하면 Token-Parallel Single-Pass Prefill을 끄고 기존 `StqPeerPrefill` 경로로 폴백합니다 (`>= 256`토큰 split STQ 대상). |

### 운영 시 참고사항
- **2× 12GB RTX 3060에서는 `GPU_MODE=split`이 권장**입니다 (`peer` 모드는 단일 카드에 Dense/KV가 집중되어 장문 및 `pp16384`에서 `531 t/s`에 그칩니다).
- **`PLE_IO=ram`** 을 유지해야 Engram 테이블 조회가 182 GiB 시스템 RAM에서 즉시 처리되어 장문 프리필 및 디코드 지연을 방지할 수 있습니다.
- **`EXPERT_PROFILE=/opt/basalt/data/profiles/hy41flash-42x512.prof`** 가 기본 설정되어 있어 업스트림 Hy4.1-Flash 전용 라우팅 프로필이 자동 적용됩니다.
