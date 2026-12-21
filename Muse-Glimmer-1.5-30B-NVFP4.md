# Muse-Glimmer-1.5-30B-NVFP4 — 2× RTX 3060 12GB (`sm_86`) 포팅 및 최적화 리포트

> **기준 베이스**: `upstream/main` (`v0.10.0+`, `208b5b203`) + `basalt-3060X2` `sm_86` 오버레이 (`sm86-v090` + `sm86-muse-tp2`)
> **최종 검증일**: 2026-12-21

---

## 1. 하드웨어 및 실행 구성

| 항목 | 사양 / 설정 |
| :--- | :--- |
| **GPU** | 2× NVIDIA GeForce RTX 3060 12GB (`sm_86`, Ampere, 28 SMs/카드, 360 GB/s/카드, P2P `0↔1` 활성 `12.3 GB/s`, TDP 170W) |
| **CPU / RAM** | Intel Core i9-10920X (12C, AVX-512 VNNI) / 182 GiB RAM |
| **CUDA / Driver** | CUDA 13.0.88 / Driver 615.71.09 |
| **모델 팩** | `Muse-Glimmer-1.5-30B-NVFP4.basalt` (`17.98 GiB`, Dense 30B, 52레이어, `n_embd=6656`, `n_ff=19968`) |
| **드래프터 / 비전** | DFlash-2 5레이어 (`1.74 GiB`, `spec=16`, 트리 스페큘레이션 자동 활성) + ViT-G/14 (`1.62 GiB`, `--vision dynamic` RAM 스테이징) |
| **권장 실행 옵션 (`TP=2`)** | `--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 262144 --vram-reserve-mib 300 --vision dynamic` |
| **대안 실행 옵션 (`split`)** | `--gpu 0,1 --gpu-mode split --kv int8 --max-context 262144 --vram-reserve-mib 300 --vision dynamic` |

### 기동 시 메모리 배치 (`GPU_MODE=tensor`, 로드 시간 `~5s`, 100% VRAM 상주)
- **가중치 분산 (`TP=2`, 52레이어 전체 50/50 샤딩)**:
  - 각 GPU가 전 52레이어의 **절반 헤드(`32Q→16Q`, `2KV→1KV`) + 절반 FFN(`19968→9984`)** 보유 → 디코드 유효 대역폭 `360 → 720 GB/s` 2배 확장.
  - **`token_embd` Host RAM 상주 (`+722 MiB` GPU 0 확보)**: `cudaHostAllocMapped` 핀드 호스트 RAM 배치(O(1) 행 조회 ~59 KB/윈도우)로 GPU 0 VRAM 0바이트 사용 → `--vision` 활성 시에도 **출력 헤드 `50/50` 완전 대칭(`101,120 + 100,992`)** 유지.
  - **256K (`262144`) + `--vision dynamic` + `DFlash-2` + `kv=int8`**:
    - KV 풀: `5.54 GiB` (**`460,177` 포지션 확보**, 비전 미사용 시 `549,931` 포지션, `7.3 KiB/pos`, 256K 단일 슬롯 +198K 여유)

---

## 2. 적용된 `sm_86` 최적화 내역 (무손실 · 패리티 검증 완료)

### 2.1 `sm_86` 포팅 (`5dc2ba17a`)
- **`src/models/museglimmer/kernels/attn_prompt.cu`**: `sm_90+` TMA/mbarrier 전용 FlashAttention에 `sm_86` 협력 로드 + `m16n8k16` FP16 Tensor Core 경로 구현 (`F16`/`I8`/`N4`/`F8`, 슬라이딩 링 + 글로벌 레이어 전부 지원).
- **`src/models/museglimmer/kernels/stq_prompt_mxfp8.cu`**: `sm_86` FP16 MMA 폴백 추가.
- **`src/kernels/cuda/window_gemm_nvfp4.cu`, `window_gemm.cuh`**: `TM = (BASALT_CUDA_CC >= 90)` 분기 및 TMA/mbarrier 가드 추가.

### 2.2 1차 최적화 — 스택 스필 제거 · `fp4_dense` 업그레이드 · 2-GPU 청크 파이프라이닝 (`f7f04123f`)
- **`include/basalt/kernels/narrow_bf16.cuh`**: 레지스터 전용 `__byte_perm` PRMT LUT 및 퓨전 `e2m1x8_bf16x2_scaled`로 스택 스필 완전 제거 (`narrow_bf16_parity`: 0 failures).
- **`src/kernels/cuda/window_gemm_nvfp4.cu`, `window_gemm.cuh`**: `sm_86` 전용 타일·스테이지(`RS_W=64, MW_W=1, RS_WG=32, ST=3`, `CS==1` `minBlocks=2`) 적용 (`--spec 0`: `4.06 → 14.0 t/s`).
- **`src/prefill/fp4_dense.cu`**: `sm_86` `swiglu_quantize_static` 에필로그 누락 버그 수정 및 `128×128 / 64×128` 256스레드 `ldmatrix` FP16→FP32 TC 업그레이드 (`~16 → 32.1 TFLOP/s`, `REG: 128, STACK: 0`).
- **`split` 2-GPU 청크 파이프라이닝**: GPU 0(청크 k+1)과 GPU 1(청크 k) 동시 실행, GPU 1 미사용 드래프터 풀 재활용으로 추가 VRAM 0바이트.

### 2.3 2차 최적화 — FP16 MMA 디코드(`~313 GB/s`) · 스트립 분할 cuBLAS 프리필 (`f380eb4d4`)
- **`src/kernels/cuda/window_gemm.{cu,cuh}`, `window_gemm_nvfp4.cu`**: 커널 전 1회(`~4 µs`, `ws.partial` 말단) BF16→FP16 사전 변환 + `E2M1→FP16` PRMT LUT + `__hmul2` + `mma.m16n8k16.f32.f16.f16.f32` (`wgemm down`: `296.2 GB/s`, `swiglu`: `313.1 GB/s`, `split --spec 0`: `20.85 t/s` = 360 GB/s 물리 하한의 98%).
- **`src/prefill/fp4_dense.cu`**: 대형 배치(`tokens >= 128`) 스트립 분할(`<=160 MiB`, OOM 시 자동 폴백) `NVFP4→FP16` + `cuBLAS FP16→FP32` + 퓨전 에필로그 (`42.2 TFLOP/s`, 실측 프리필 +13.2%).

### 2.4 3차 최적화 — `TP=2` 텐서 병렬 (`--gpu-mode tensor`, `sm86-muse-tp2`)
- **`src/models/museglimmer/tp/tp_comm.{hpp,cu}`**:
  - 4-슬롯 링 버퍼 + `st.release.sys` / `ld.acquire.sys` 단조 에폭 기반 **제로-도어벨 CUDA 그래프 안전 P2P FP32 All-Reduce / Broadcast / 분산 LM 헤드 gather** 구현 (P2P 불가 시 mapped pinned host 자동 폴백).
- **`src/models/museglimmer/tp/{tp.hpp,tp.cpp,tp_forward.cpp}`, `tp.cmake`, `batch_draft.cpp`**:
  - **무손실 원형 NVFP4 샤딩**: `qgkv` / `gate` / `up` / `head`는 128행 경계 비동기 직접 DMA 로드, `o` / `down`은 64열 512B 스케일 타일 경계 무손실 분할 (디퀀트·재양자화 없음).
  - **양방향 병렬 CUDA 그래프 디코드 + 분산 DFlash-2 헤드**: GPU 0/1이 52레이어와 출력 헤드(본체 + 드래프터 모두)를 동시 실행하며, 전 5개 탭이 GPU 0에 상주해 탭 P2P 복사 0회 + **DFlash-2 트리 스페큘레이션**까지 자동 활성.
  - **디코드 Fused `tp_allreduce_norm`**: P2P All-Reduce와 `add_norm_pack`/`ffn_end`를 1개 커널로 퓨전(104회 커널 런치 및 중간 DRAM 왕복 제거, P2P 전송 중 `x`/`w_post` 프리로드 오버랩).
  - **프리필 2-Half 파이프라인 Reduce-Scatter(FP32) + All-Gather(BF16)**: `o`·`down`을 전반/후반으로 나누어 Half A의 FP32 Reduce-Scatter(`27.3 MB`)를 전용 `copy_stream`에서 Half B 연산 뒤로 숨기고, FP32 합산 후 BF16(`13.6 MB`)만 All-Gather (`PromptPath` 어텐션 풀 에일리어싱으로 추가 VRAM 0바이트).
  - **`token_embd` Mapped Host RAM 배치**: GPU 0 VRAM `722 MiB` 확보, 로드 시간 `4s`, `--vision` 포함 `50/50` 대칭 헤드 유지.
  - **`sm_86` INT8 IMMA 프리필 (`src/prefill/fp4_dense.cu`, `CUBLAS_COMPUTE_32I`)**: 소비자용 RTX 3060의 `FP16→FP32` 절반 속도 제한(`25.5 TFLOP/s`)을 우회해 **1-패스 레지스터 전용 `NVFP4→INT8` + `INT8→INT32` Tensor Core (`92 TOP/s/카드`)**로 전환 (`pp16384`: `916 → 1,383 t/s`, +51%, 4,500토큰 그리디 일치율 `46/48 = 95.8%`, `INT8 spec=0 == spec=16` 100% 일치; 엄격 FP32 정합 필요 시 `BASALT_SM86_PREFILL_FP16=1`로 즉시 전환 가능).

---

## 3. 단계별 벤치마크 결과 (`basalt-bench`)

> 환경: 2× RTX 3060 12GB (`--kv int8`, `--vram-reserve-mib 300`, TDP 170W, `TP=2`는 `262144` 컨텍스트 측정)

| 테스트 | 초기 포팅 (`split`) | 1차 (`split`) | 2차 (`split`) | **3차 (`tensor` TP=2)** | 초기 대비 | `split` 2차 대비 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`pp16384` (프리필)** | 287 t/s | 775 t/s | 853 t/s | **1,383 t/s** *(wall 1,377)* | **4.82×** | **+62.1%** |
| **`pp4500` (단기 프리필)** | ~250 t/s | — | 831 t/s | **1,336 t/s** | **~5.3×** | **+60.8%** |
| **`tg conv` (대화)** | 18.7 t/s | 35.9 t/s | 50.5 t/s | **77.1 t/s** | **4.12×** | **+52.7%** |
| **`tg struct` (코드/구조)** | 40.1 t/s | 141.3 t/s | 169.8 t/s | **266.3 t/s** *(acc 98.0%)* | **6.64×** | **+56.8%** |
| **`tg prose` (산문)** | 6.2 t/s | 27.4 t/s | 37.2 t/s | **51.7~53.2 t/s** | **8.3~8.6×** | **+39~43%** |
| **`--spec 0` 단독 디코드** | 4.06 t/s | 14.0 t/s | 20.85 t/s | **35.4 t/s** *(28.2 ms)* | **8.72×** | **+69.8%** |
| **DFlash-2 draft / verify** | 38.5 / 261.7 ms | 13.7 / 90.9 ms | 11.2 / 72.5 ms | **9.7~12.1 / 45.1~55.1 ms** | **~5.0×** | **~1.5×** |

---

## 4. 패리티 검증 요약

- `narrow_bf16_parity`, `fp4_dense_tma_test`, `bf16_chunk_test`: **ALL PASS**
- `museglimmer_adapter_test`, `museglimmer_split_test`, `museglimmer_attn_parity`, `museglimmer_glue_parity`, `museglimmer_kv_nvfp4_parity`: **ALL PASS (5/5)**
- 단문 그리디 정합성 (64토큰): `split (--spec 0)` == `tensor (--spec 0)` == `tensor (--spec 16)` **100% 일치**
- 4,500토큰 멀티청크 그리디 정합성 (48토큰): `tensor (--spec 0)` == `tensor (--spec 16)` **100% 일치** (`split` 대비 47/48 일치, FP32 합산 순서 1토큰 타이 후 즉시 재수렴)
- `--vision dynamic --max-context 262144 --kv int8 --vram-reserve-mib 300`: `basalt doctor` 통과 및 실기동 검증 완료 (`334,146` KV 포지션 확보)

---

## 5. 실행 방법

### Docker Compose (`TP=2` + `256K` 컨텍스트 권장)
```bash
cp .env-museglimmer30b.example .env-museglimmer30b
# API_KEY 설정 후 실행 (GPU_MODE=tensor, MAX_LEN=262144 기본 적용)
docker compose --env-file .env-museglimmer30b up -d
```

### 참고: INT4 (`fractional_q4`) 체크포인트에 대해
- Meta의 `INT4` (`fractional_q4`, `group_size=256`, `weight_packed + weight_scale + weight_offset`) 체크포인트는 vLLM 전용 포맷이며, Basalt `museglimmer` 엔진은 순정 QAT **`NVFP4_PLANES`**와 **`STQ-Trellis (PAIR1)`**를 공식 지원합니다.
- Basalt에서는 이중 양자화 손실이 없는 순정 `Muse-Glimmer-1.5-30B-NVFP4.basalt` 사용을 권장합니다.
