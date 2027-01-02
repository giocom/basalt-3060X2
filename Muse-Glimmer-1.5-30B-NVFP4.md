# Muse-Glimmer-1.5-30B-NVFP4 — 2× RTX 3060 12GB (`sm_86`) 포팅 및 최적화 리포트

> **기준 베이스**: `upstream/main` (`v0.12.0+`) + `basalt-3060X2` `sm_86` 오버레이 (`main`, `basalt:sm86` 단일 이미지)
> **최종 검증일**: 2027-01-02 (`ffe7cfb7f`, DFlash-2 `TP=2` 드래프터 샤딩 + 2-bit 스크리닝 헤드 + `conv` NVFP4)

---

## 1. 하드웨어 및 실행 구성

| 항목 | 사양 / 설정 |
| :--- | :--- |
| **GPU** | 2× NVIDIA GeForce RTX 3060 12GB (`sm_86`, Ampere, 28 SMs/카드, 360 GB/s/카드, P2P `0↔1` `12.3 GB/s` 활성, TDP 170W) |
| **CPU / RAM** | Intel Core i9-10920X (12C, AVX-512 VNNI) / 182 GiB RAM |
| **CUDA / Driver** | CUDA 13.0.88 / Driver 615.71.09 |
| **모델 팩** | `Muse-Glimmer-1.5-30B-NVFP4.basalt` (`17.98 GiB`, Dense 30B, 52레이어, `n_embd=6656`, `n_ff=19968`) |
| **드래프터 / 비전** | DFlash-2 5레이어 (`1.74 GiB`, `spec=16`, 자동 활성) + ViT-G/14 (`1.61 GiB`, `--vision dynamic` RAM 스테이징) |
| **권장 실행 모드** | **TP=2 권장** (`GPU_MODE=tensor`) / Split 폴백 (`GPU_MODE=split`) — 단일 이미지 `basalt:sm86` 통합 지원 |
| **권장 실행 옵션** | `--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 262144 --vram-reserve-mib 300 --vision dynamic` |

### 기동 시 메모리 배치 (로드 시간 `~6s`, 100% VRAM 상주)
- **TP=2 (`GPU_MODE=tensor`, `262144` 컨텍스트, `kv=int8`, `vision=dynamic`, `vram-reserve=300`)**:
  - **텍스트 + DFlash-2 가중치**: 총 `15.63 GiB` (`CUDA0 8.68 GiB`, `CUDA1 6.94 GiB`, 52개 전 층 Q/K/V·O·FFN 및 LM Head 50/50 샤딩)
  - **`token_embd.weight` (`~722 MiB`)**: Mapped Pinned Host RAM 배치 (윈도우당 `~59 KB` O(1) PCIe 조회, GPU 0 VRAM 722 MiB 절약)
  - **ViT-G/14 비전 인코더**: `CUDA1` 오프로드 (`CUDA0`의 `vision_extra ~307 MiB` 제거)
  - **KV 풀**: 2장 합산 **`417K+` 포지션** 확보 (`262K` 단일 컨텍스트 + 비전 동시 사용 여유 충분)
- **Split (`GPU_MODE=split`, `262144` 컨텍스트, `kv=int8`, `vram-reserve=300`)**:
  - **텍스트 + DFlash-2 가중치**: 총 `16.33 GiB` (`CUDA0`: 레이어 `0..22` + 임베딩 + 헤드 + DFlash-2, `CUDA1`: 레이어 `23..51`)
  - **KV 풀**: `4.55 GiB` (`592,739` 포지션 확보, `6.9 KiB/pos`)

---

## 2. 적용된 `sm_86` 기본 최적화 (`main` 브랜치, `GPU_MODE=split`)

### 2.1 `sm_86` 포팅 (`5dc2ba17a`)
- **`src/models/museglimmer/kernels/attn_prompt.cu`**: `sm_90+` TMA/mbarrier 전용 FlashAttention에 `sm_86` 협력 로드 + `m16n8k16` FP16 Tensor Core 경로 구현 (`F16`/`I8`/`N4`/`F8`, 슬라이딩 링 + 글로벌 레이어 전부 지원).
- **`src/models/museglimmer/kernels/stq_prompt_mxfp8.cu`**: `sm_86` FP16 MMA 폴백 추가.
- **`src/kernels/cuda/window_gemm_nvfp4.cu`, `window_gemm.cuh`**: `TM = (BASALT_CUDA_CC >= 90)` 분기 및 TMA/mbarrier 가드 추가.

### 2.2 1차 최적화 — 스택 스필 제거 · `fp4_dense` 업그레이드 · 2-GPU 청크 파이프라이닝 (`f7f04123f`)
- **`include/basalt/kernels/narrow_bf16.cuh`**:
  - `kMag[8]` 배열이 유발하던 `ld.local` 스택 스필(`STACK: 16..32`, `REG: 255`, 점유율 1 block/SM)과 소프트웨어 FP8 변환을 레지스터 전용 `__byte_perm` PRMT LUT 및 퓨전 `e2m1x8_bf16x2_scaled`로 교체 (`narrow_bf16_parity`: 0 failures).
- **`src/kernels/cuda/window_gemm_nvfp4.cu`, `window_gemm.cuh`**:
  - `sm_86` 전용 타일·스테이지(`RS_W=64, MW_W=1, RS_WG=32, ST=3`, `CS==1` `minBlocks=2`)로 레지스터 압력 및 스택 스필 완전 제거 (`--spec 0` 디코드 `4.06 → 14.0 t/s`).
- **`src/prefill/fp4_dense.cu`**:
  - 기존 `sm_86` 경로에서 누락되어 있던 **`swiglu_quantize_static` 에필로그 버그**를 수정 (프리필 MLP 출력 손상 및 `prose` 조기 종료 해결).
  - `kernel_sm86`을 `128×128 / 64×128` 256스레드 `ldmatrix` FP16→FP32 Tensor Core + 2-stage 더블 버퍼링 + 0-스필 PRMT LUT로 업그레이드 (`~16 → 32.1 TFLOP/s`, `REG: 128, STACK: 0`).
- **`src/models/museglimmer/{prompt,drafter,split_run,split_forward,session_internal,session_prompt}.*`**:
  - 2-GPU `split` 프리필에서 기존 직렬 실행(`GPU 0 → 대기 → GPU 1`)을 **GPU 0(청크 k+1)과 GPU 1(청크 k) 동시 파이프라이닝**으로 전환.
  - GPU 1의 드래프터 탭(`L25, L37, L49`) 저장은 GPU 1 `PromptPath` 내 미사용 드래프터 영역을 재활용해 GPU 1 추가 VRAM 0바이트로 동작, 100% 비트 동일한 순서로 커밋.

### 2.3 2차 최적화 — FP16 MMA 디코드(`~313 GB/s`) · 스트립 분할 cuBLAS 프리필 (`f380eb4d4`)
- **`src/kernels/cuda/window_gemm.{cu,cuh}`, `window_gemm_nvfp4.cu`**:
  - `sm_86`의 16-wide XU 파이프(`cvt.rn.bf16x2.f32`) 병목을 없애기 위해, 커널 진입 전 1회(`~4 µs`, `ws.partial` 말단, CUDA 그래프 안전) BF16 활성화를 FP16으로 변환하고, NVFP4 가중치는 `E2M1→FP16` PRMT LUT + 하드웨어 `__hmul2` + `mma.m16n8k16.f32.f16.f16.f32`로 연산.
  - `NT==2`에서 `kAhead` 해제 및 `SwiGLU` `ST_G=2` 적용으로 3 blocks/SM 확보:
    - `wgemm down T=1`: **`296.2 GB/s` (360 GB/s의 82%)**
    - `wgemm swiglu T=1`: **`313.1 GB/s` (360 GB/s의 87%)**
    - `--spec 0` 엔드투엔드 디코드: **`48.0 ms/tok (20.85 t/s)`** — `split` 모드 360 GB/s 물리 하한(`47.2 ms`)의 **98% 도달**.
- **`src/prefill/fp4_dense.cu`, `cmake/cpu_prefill_libs.cmake`**:
  - `sm_86` 대형 배치(`tokens >= 128`)용 스트립 분할(`<=160 MiB` 스크래치, OOM 시 `kernel_sm86` 자동 폴백) `NVFP4→FP16` 디퀀트 + `cuBLAS FP16→FP32` + 퓨전 에필로그(`plain`/`add`/`bf16`/`swiglu`/`swiglu_quantize_static`) 추가.

---

## 3. 고성능 `TP=2` (`--gpu-mode tensor`) 최적화 내역 (`main` 통합)

업스트림(`jesdga95/basalt`) 병합 충돌을 최소화하기 위해 `TP=2` 핵심 텐서 병렬 코드는 `src/models/museglimmer/tp/` 및 `tp.cmake`에 격리되어 있으며, `sm86-muse-tp2` 브랜치에서 검증을 마친 뒤 `main` (`basalt:sm86` 단일 이미지)으로 통합되었습니다.

### 3.1 TP=2 v1 — 2-GPU 텐서 병렬 및 분산 DFlash-2 헤드 (`7a465f5c3`, `ffbb77fd9`)
- 52개 전 층의 Attention (`32Q/2KV → 16Q/1KV` 헤드/카드) + FFN (`19968 → 9984`/카드) + LM Head (`101120 + 100992` 행/카드) 50/50 샤딩으로 실효 메모리 대역폭 **2배(`360 → 720 GB/s`)** 확장.
- P2P AllReduce(CUDA 그래프 안전 제로-도어벨 스핀 배리어) 및 분산 DFlash-2 드래프터 헤드 적용 (`--spec 0`: `20.85 → 35.0 t/s`, `tg struct`: `169.8 → 264.7 t/s`).

### 3.2 TP=2 v2 — 퓨전 디코드 AllReduce+Norm · Host-RAM 임베딩 (`b047bb34b`)
- `token_embd.weight` (`~722 MiB`)를 Page-locked Mapped Host RAM으로 이전해 GPU 0 여유 VRAM을 대폭 확보.
- 디코드 경로에 `tp_allreduce_norm` 퓨전 커널(P2P AllReduce + Post-Norm + Residual Add + Next-Norm 단일 커널화, DRAM 왕복 0회) 도입.
- 프리필 파이프라인 Reduce-Scatter / All-Gather 통신 추가.

### 3.3 TP=2 v3 — `sm_86` INT8 IMMA (`CUBLAS_COMPUTE_32I`) 프리필 (`2e0d84e6c`)
- `src/prefill/fp4_dense.cu`에 `sm_86` INT8 Tensor Core (`CUBLAS_COMPUTE_32I`, 이론 피크 102 TOP/s — FP16의 2배) 경로를 도입해 `pp16384` 프리필 속도를 `881 → 1,383 t/s` (+51%)로 끌어올림.

### 3.4 Vision GPU 1 오프로드 및 메모리 안정화 (`9ff5631a4`)
- TP=2에서 ViT-G/14 `ImageEncoder`를 **GPU 1 (`CUDA1`)**로 오프로드(`vision/encoder.cpp` 전 구간 `core::OnDevice` 가드)해, GPU 0의 `vision_extra` (`~307 MiB`) 점유 및 이미지 처리 OOM을 완전히 해소하고 256K + Vision 동시 KV 풀을 `329K → 417K` 포지션으로 확대.
- `tp_graphs_` (`GraphLru<..., 24>`) 및 `tp.batch` (`graph_cap(slots)`) 그래프 캐시 상한 적용, `fp4_dense::release_scratch()` 해제 추가, `PromptPath::park()/unpark()` 후 댕글링 `TpShared` 포인터 버그 수정.

### 3.5 TP=2 v4 — 프리필 4대 최적화 (`db9879a29`, **`1,646 ~ 1,751 t/s`**)
1. **단일 스트립 가중치 디퀀트 캐시 (`Sm86BlasCtx::cached_w_ptr`)**: Half B에서 디퀀트한 INT8 가중치 타일을 Half A에서 재사용해 레이어당 가중치 디퀀트 횟수를 **9회 → 5회**로 절감 (`QKV`, `O_proj`, `gate`, `up`, `down`).
2. **직통 W4A8 INT8 활성화 (`quantize_i8`, `rms_norm_quantize_i8`, `product_i8_act`, `product_i8_act_silu`, `product_i8_act_mul_q_i8`)**: FP32→NVFP4→FP32→INT8 왕복을 완전히 없애고 FP32에서 직접 대칭 INT8 양자화(체크포인트 정적 클램핑 `w.in_gate_up`/`w.in_down` 반영, `(tokens+3)&~3` 패딩).
3. **반폭 FP16 통신 (`tp_pack_f16`, `tp_add_f16_pack_f16`, `tp_add_f16_to_f32`, `tp_unpack_f16_to_f32`)**: Reduce-Scatter / All-Gather 및 단문(`rows <= 1024`) All-Reduce를 10-bit 가수 정밀도의 **FP16** (`13.0 MiB`)으로 전환해 PCIe 전송량을 절반으로 줄이면서 BF16 대비 8배 정밀도·완벽한 패리티 확보.
4. **`copy_stream` 풀 All-Gather 오버랩**: `O_proj` AG ↔ `add_norm + gate Half B`, `FFN_down` AG ↔ `ffn_end + next.qgkv Half B`를 동시 실행 (`rs_recv`/`ag_recv`가 시간 비겹침 버퍼 `qp_`를 재사용, `send`는 `att_` 사용 → **추가 VRAM 0바이트**).

### 3.6 컨트롤 벡터 / `REFUSAL=ON|OFF` 지원 (`e3887a301` + `8fcbb16e8`)
- `data/flags.toml`에 `museglimmer`용 컨트롤 벡터 5종 플래그(`--control-vector-scaled`, `--control-vector`, `--control-vector-layer-range`, `--cvec-mode`, `--cvec-dir`) 활성화 및 플래그 테이블/스키마 재생성.
- `src/models/museglimmer/{cvec.hpp,cvec.cpp,kernels/cvec.cu}` 구현:
  - llama.cpp 호환 GGUF (`Muse-Glimmer-1.5-30B-refusal-direction.gguf`, `direction.1..51`, `6656` F32) 로드 및 `project` ($h \leftarrow h - s_l (h \cdot v_l) v_l$) / `add` ($h \leftarrow h + d_l$) 지원.
  - 단일 GPU / Split / TP=2 디코드 및 프리필(fast-i8 오버랩·폴백 포함) 전 경로 주입 (`tp_allreduce_norm`의 `w_next==nullptr` 가드 포함), DFlash-2 탭(`drafter_tap`) 직전 적용.
  - GPU당 `~1.3 MiB` VRAM, 디바이스 플래그 기반 요청별 `cvec=0|1` 토글(CUDA 그래프 안전), 디코드 verify 오버헤드 `48.29 → 48.34 ms` (`+0.1%`, 사실상 0%).
- `docker-compose.yml`에서 `REFUSAL=ON|OFF` (+ `REFUSAL_SCALE`, `REFUSAL_VECTOR`, `REFUSAL_LAYER_RANGE`) 자동 매핑:
  - `REFUSAL=ON` 기본값: `/data/control-vectors/Muse-Glimmer-1.5-30B-refusal-direction.gguf:1.0`, `cvec-mode=project`, `cvec-dir=per-layer`, `layer-range=[1, 51]`.

### 3.7 `sm_86` 48 KiB 이중 버퍼 FlashAttention (`attn_prompt.cu`, `41b7fa25a`, PR #5)
- **`sm_86` 2배율 `mma.f16.f16` PV (4-way `dt` ILP) + FP32 `QK^T` / FP32 외부 누산**: `sm_86`의 2배율 Tensor Core (`102 TFLOP/s`)를 `PV`에 적용하면서 `QK^T`와 타일 간 누산은 FP32로 유지해 패리티(`rel rms 0.00030~0.00041`) 100% 통과.
- **48 KiB SMEM 절벽 회피 (`<= 48 KiB` 3-슬롯 `F16` / `34 KiB` `I8` 단일 파트 `cp.async` 링)**: `sm_86`에서 SMEM > 48 KiB 초과 시 발생하는 2× 성능 급락을 회피하면서 글로벌 레이어 `kKeys=64`, SWA `kKeys=48`, 8-warp 균형 스케줄링으로 **커널 단독 1.40~1.89× 가속**(`I8 Global 64K`: `66.2 → 41.0 ms`, `F16 Global 32K`: `33.8 → 17.8 ms`).
- **실측 엔드투엔드 TP=2 프리필 (`kv=int8`)**: **`16K: 1,774.4 t/s` (`9.23 s`) · `32K: 1,674.6 t/s` (`19.57 s`, 94.4% 유지) · `64K: 1,508.6 t/s` (`43.44 s`, 85.0% 유지)**.

### 3.8 마지막 층(51층) KV-only 프리필 스킵 (`8e2b65aed`, PR #6)
- **원리**: `PromptPath` 프리필(`head_rows_ = 0`)은 로짓을 생성하지 않고(마지막 토큰 1개는 별도 `decode_window`로 평가) DFlash-2 드래프터 탭도 49층(`kTapLayers = {1, 13, 25, 37, 49}`)까지만 참조하므로, 마지막 글로벌 어텐션 층(51층)의 Q·Gate·글로벌 어텐션·`O_proj`·FFN·TP All-Reduce 2회·`cvec(51)`을 전부 생략하고 **K·V 프로젝션 및 KV 캐시 기록만 수행** (`--no-prompt-skip` 플래그로 비활성화 가능).
- **구현**:
  - `fp4_dense::product_i8_act_rows()`: `NVFP4_PLANES` 가중치에서 128행 정렬 슬라이스(rank당 K·V `256 / 4,352`행, 5.9%)만 디퀀트·GEMM (`Sm86BlasCtx::cached_w_row0` 캐시 키로 Half B → Half A 재디퀀트 0회, 추가 VRAM 0).
  - `museglimmer::attn_prep()`: `p.q == nullptr || p.q_out == nullptr` 시 K·V 헤드만 런치해 캐시에 기록.
  - TP=2 `fast-i8`(50층 lookahead K·V 슬라이스), TP=2 폴백, 단일 GPU/Split(`l1 == g.n_layers`) 전 경로 적용.
- **무손실 실측 A/B 프리필 (`--no-prompt-skip` vs 기본값, `kv=int8`, `batched prefill`)**:
  - **`16K` (`16,384`)**: `8,896 → 8,725 ms` (**`1,841.7 → 1,877.8 t/s`**, **`-1.92%`**)
  - **`32K` (`32,768`)**: `18,924 → 18,456 ms` (**`1,731.6 → 1,775.5 t/s`**, **`-2.47%`**)
  - **`64K` (`65,536`)**: `42,473 → 41,183 ms` (**`1,543.0 → 1,591.3 t/s`**, **`-3.04%`**, `-1.29 s`) — 256K 구간 추정 `-4.8%` (`-13.3 s`).

### 3.9 DFlash-2 드래프터 3종 종합 가속 (`ffe7cfb7f`, `perf/museglimmer-draft-opt`)
기존 `TP=2`에서도 5레이어 DFlash-2 드래프터(`dflash.blk.0..4`)와 `draft_head`는 GPU 0 단독(비그래프) + 6.1 MB FP32 P2P 로짓 푸시 구조여서 윈도우당 **`11.10 ms`**를 소모했습니다. 아래 3가지 최적화를 통해 **100% 무손실**을 유지하며 드래프터 지연을 **`6.48 ms` (`-41.6%`, 1.71× 가속)**까지 단축했습니다.

1. **2-bit Lloyd-Max GPU0 스크리닝 `draft_head` (`src/kernels/cuda/head_topk_nvfp4_screen.cu`, 기본 ON, `BASALT_MG_DRAFT_HEAD_SCREEN=0`으로 비활성화)**:
   - 로드 시 NVFP4 `output.weight`(단일 또는 `TP=2` 2-샤드 P2P)를 CUDA0에 청크-메이저 2-bit Lloyd-Max 코드로 패킹(`321.4 MiB`, `cos=0.941`, 패킹 `~354 ms`).
   - `sm_86` `m16n8k32.s8.s8` INT8 Tensor Core로 202K 어휘 전체를 스크리닝(`kChunkStride=144` SMEM 뱅크 충돌 제거, `STACK:0`), 결정론적 2단계 히스토그램으로 top-64 후보를 선별한 뒤 원본 NVFP4 가중치로 정밀 재채점(`worst rel err 1.43e-07`, 단일·2-샤드 비트 일치).
   - 전체 202K GEMM + 6.1 MB P2P 로짓 푸시를 제거하고 `TP=2` 드래프터 CUDA Graph 캡처를 해금 (`head+tree 2.66 → 1.26 ms`).
2. **DFlash-2 `conv_a`/`conv_f` NVFP4 양자화 (`nvfp4p::from_bf16`, 기본 ON, `BASALT_MG_DRAFT_CONV_NVFP4=0`으로 비활성화)**:
   - 5레이어 × 2개 BF16 `[1664][6656]` 동적 컨볼루션 프로젝션을 로드 시 NVFP4로 압축 (`221.5 → 62.3 MiB`, `-159 MiB` VRAM, `-0.55 ms/win`).
3. **5레이어 DFlash-2 드래프터 `TP=2` 샤딩 (기본 ON, `BASALT_MG_TP_DRAFTER=0`으로 비활성화)**:
   - `dflash.blk.0..4`의 `attn_q/k/v/o`·`ffn_gate/up/down`을 `CUDA0 + CUDA1`에 50/50 샤딩(`32Q/8KV → 16Q/4KV`, `FFN 19968 → 9984/GPU`), `conv_a/f` 및 norm 복제, 드래프터 KV 링 50/50 분할(`10.6 MiB/GPU`).
   - 듀얼 랭크 락스텝 CUDA Graph (`TpSoloGraph`: `draft_solo`·`draft_commit`), 비그래프·배치 폴백 동시 스레드 제출(`run_tp_direct`), 프리필 `PromptPath::draft_commit` 시 Rank 1 유휴 프롬프트 버퍼 + `wgemm` 오버랩 커밋.
   - GPU 0/1 가중치 VRAM 균형화 (`STQ-3.50bpw-Attn4.00-KO-DFlash2` 기준): `CUDA0 7.43 / CUDA1 5.61 GiB` → **`CUDA0 6.60 / CUDA1 6.28 GiB`** (2-bit 스크리너 `321.4 MiB`를 포함해도 **CUDA0 순 `-529 MiB`** 절감).

---

## 4. 단계별 벤치마크 종합 (`basalt-bench` & 실서버)

> 환경: 2× RTX 3060 12GB (`--kv int8`, `--vram-reserve-mib 300`, TDP 170W)

| 테스트 | 초기 포팅 (`5dc2ba17a`, split) | Split 최종 (`f380eb4d4`) | TP=2 v1 (`7a465f5c3`) | TP=2 v3 (`2e0d84e6c`) | **TP=2 v4 최종 (`8e2b65aed`)** | 초기 대비 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`pp16384` (프리필)** | 287 t/s | 853 t/s | 881 t/s | 1,383 t/s | **1,878 t/s** *(`32K`: **1,776 t/s**, `64K`: **1,591 t/s**)* | **6.54×** |
| **`tg conv` (대화)** | 18.7 t/s | 50.5 t/s | 67.6 t/s | 67.6 t/s | **~68 t/s** | **3.6×** |
| **`tg struct` (코드/구조)** | 40.1 t/s | 169.8 t/s | 264.7 t/s | 265 t/s | **266 t/s** *(acc 97.4%)* | **6.63×** |
| **`tg prose` (산문)** | 6.2 t/s *(조기종료)* | 37.2 t/s | 53.2 t/s | 53.2 t/s | **~53 t/s** | **8.5×** |
| **`--spec 0` 단독 디코드** | 4.06 t/s (246.5 ms) | 20.85 t/s (48.0 ms) | 35.0 t/s (28.6 ms) | 35.0 t/s | **35.0 t/s (28.6 ms)** | **8.62×** |
| **DFlash-2 draft / verify** | 38.5 / 261.7 ms | 11.2 / 72.5 ms | 11.1 / 48.3 ms | 11.1 / 48.3 ms | **11.0 / 48.3 ms** *(REFUSAL=ON 동일)* | **5.4×** |

### 4.1 `STQ-3.50bpw-Attn4.00-KO-DFlash2` (`TP=2`) DFlash-2 3종 가속 A/B 실측 (`ffe7cfb7f`)

> 환경: 2× RTX 3060 12GB (`--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --vram-reserve-mib 300`, `BASALT_STQ_PROMPT_MODE=i8`, `basalt-bench --seed 42`)

| 지표 | 베이스라인 (OFF) | **최적화 적용 (ALL ON, `ffe7cfb7f`)** | 변화 |
| :--- | ---: | ---: | ---: |
| **드래프터 지연 (`conv`, 128t 그리디)** | `11.10 ms/win` | **`6.48 ms/win`** | **`-41.6%` (`1.71×`)** |
| **드래프터 지연 (`struct`, 128t 그리디)** | `11.13 ms/win` | **`6.64 ms/win`** | **`-40.3%` (`1.68×`)** |
| **`basalt-bench tg conv`** | `84.0 tok/s` *(acc `21.3%`)* | **`91.2 tok/s`** *(acc `21.0%`)* | **`+8.6%` (`+7.2 t/s`)** |
| **`basalt-bench tg struct`** | `383.0 tok/s` *(acc `95.8%`)* | **`396.6 tok/s`** *(acc `95.8%`)* | **`+3.6%` (`+13.6 t/s`)** |
| **`basalt-bench tg prose`** | `55.9 tok/s` *(acc `11.9%`)* | **`61.1 tok/s`** *(acc `11.9%`)* | **`+9.3%` (`+5.2 t/s`)** |
| **가중치 배치 (`CUDA0 / CUDA1`)** | `7.43 / 5.61 GiB` | **`6.60 / 6.28 GiB`** *(+`0.31 GiB` screen)* | **CUDA0 순 `-529 MiB`** |

---

## 5. 패리티 및 안정성 검증 요약

- `narrow_bf16_parity`: **PASS** (0 failures)
- `fp4_dense_tma_test`: **PASS** (`plain max err 5.26e-08`, `swiglu_quantize_static` 비트 일치)
- `bf16_chunk_test`: **PASS** (전 항목 비트 일치)
- `museglimmer_adapter_test` / `museglimmer_split_test` / `museglimmer_vision_test` / `museglimmer_glue_parity` / `museglimmer_attn_parity` / `museglimmer_kv_nvfp4_parity`: **ALL PASS**
- 4,500토큰 멀티청크 그리디 검증: `--spec 0 == --spec 16` **16토큰 전체 비트 일치**
- 실서버 복합 검증 (`TP=2`, `256K`, `VISION=ON`): 13.5K 장문 프리필 (`1,711 t/s`) + `1024×768` PNG 이미지 비전 요청 (`HTTP 200`, 정확한 내용 인식) + 후속 텍스트 턴 연속 통과
- `REFUSAL=ON` 검증: `basalt config check` 통과, `control vector mode = project, dir = per-layer, layers 1..51 (51 steered)` 로드 및 1,200토큰 fast-i8 프리필·디코드 정상 통과
- 마지막 층 KV-only 프리필 비트 패리티 (`--no-prompt-skip` vs 기본값): `2,300`토큰(fast-i8 + fallback + 16생성, 3,232,768 FP32 로짓), `1,200`토큰 + `REFUSAL=ON` cvec 1..51(1,616,384 로짓), `16,384` 프리필(202,048 로짓) **전 항목 `bitwise_equal=True`, `max_abs_diff=0.000e+00`**
- **DFlash-2 3종 가속 (`ffe7cfb7f`) 회귀·패리티 검증**:
  - 단위 테스트: `head_topk_nvfp4_screen_test` (`worst rel err 1.43e-07`, 0 failures, 단일 vs 2-샤드 비트 일치), `head_topk_parity`, `museglimmer_split_test`, `museglimmer_draft_ring`, `museglimmer_stq_dense_parity`, `museglimmer_stq_prompt_parity` **ALL PASS**
  - 100% 무손실 그리디 패리티 (`--spec 0` 대비): `conv.ids` **128/128**, `struct.ids` **128/128**, 장문 `2,500t` 프리필 **64/64**, 멀티청크 `5,000t` 프리필 **64/64**, `BASALT_MG_DRAFT_HEAD_SCREEN=0` 폴백 **32/32** 완전 일치
  - `PT_TLS`: `0x3220` (`12,832 B < 16 KiB` 안전 마진 유지)

---

## 6. 실행 방법

### Docker Compose (`256K` 컨텍스트 + `TP=2` 권장)
```bash
cp .env-museglimmer30b.example .env-museglimmer30b
# API_KEY 설정 (필요 시 REFUSAL=ON 변경)
docker compose --env-file .env-museglimmer30b up -d
```

### 주요 `.env-museglimmer30b` 옵션
```env
MODEL=Muse-Glimmer-1.5-30B-NVFP4
MODEL_ALIAS=muse-glimmer-1.5-30b
GPUS=0,1
GPU_MODE=tensor                     # tensor(TP=2 권장) | split (기본 이미지 basalt:sm86 통합)
MAX_LEN=262144
PARALLEL=1
KV_CACHE=int8
VRAM_RESERVE_MIB=300
SPEC=AUTO                           # DFlash-2 기본 윈도우 16 자동 적용
VISION=ON                           # ViT-G/14 dynamic (TP=2 시 GPU 1 오프로드)
REFUSAL=OFF                         # ON 시 Muse-Glimmer-1.5-30B-refusal-direction.gguf (project, 1..51) 자동 적용
REFUSAL_SCALE=1.0                   # 선택: 투영 강도 (기본 1.0)
# REFUSAL_LAYER_RANGE=1 51          # 선택: 적용 레이어 범위 오버라이드
# DFlash-2 드래프터 가속 토글 (기본 모두 ON; A/B 비교 시 0으로 비활성화 가능)
# BASALT_MG_TP_DRAFTER=1            # 5레이어 DFlash-2 TP=2 샤딩 + 듀얼 랭크 CUDA Graph
# BASALT_MG_DRAFT_HEAD_SCREEN=1     # 2-bit Lloyd-Max GPU0 스크리닝 draft_head
# BASALT_MG_DRAFT_CONV_NVFP4=1      # DFlash-2 conv_a/conv_f NVFP4 양자화
```

### 참고: INT4 (`fractional_q4`) 체크포인트에 대해
- Meta의 `INT4` (`fractional_q4`, `group_size=256`, `weight_packed + weight_scale + weight_offset`) 체크포인트는 vLLM 전용 포맷이며, Basalt `museglimmer` 엔진은 순정 QAT **`NVFP4_PLANES`**와 **`STQ-Trellis (PAIR1)`**를 공식 지원합니다.
- Basalt에서는 이중 양자화 손실이 없는 순정 `Muse-Glimmer-1.5-30B-NVFP4.basalt` 사용을 권장합니다.
