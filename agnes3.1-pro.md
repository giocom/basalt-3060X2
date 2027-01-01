# Agnes-3.1-Pro — 2× RTX 3060 12GB (`sm_86`) 루프 레이어 전문가 중복 제거 및 튜닝 리포트

> **기준 베이스**: `basalt-3060X2/main` (`523bb1324`, `v0.12.0` + PR #30) + **PR #31 (`feat/qwen4exp-looped-layer-dedup`)**
> **대상 모델 팩**: `d0p3/Agnes-3.1-Pro-NVFP4-Basalt` (`110.00 GiB`, `qwen4exp` 56레이어 × 512 전문가) — `d0p3/Agnes-3.1-Pro-EXL3-z256-Basalt` (`94.98 GiB`, EXL3 `mul1` 3.48 bpw)에도 동일하게 자동 적용
> **최종 검증일**: 2027-01-01

---

## 1. 하드웨어 및 권장 실행 구성

| 항목 | 사양 / 설정 |
| :--- | :--- |
| **GPU** | 2× NVIDIA GeForce RTX 3060 12GB (`sm_86`, Ampere, 28 SMs/카드, 360 GB/s/카드, TDP 170W) |
| **GPU 연산 성능 (Unlock)** | GPU 0: FP16 `47.29` / BF16 `48.91` TFLOP/s · GPU 1: FP16 `47.48` / BF16 `49.07` TFLOP/s (합산 `~95 TFLOP/s`) |
| **PCIe / P2P 대역폭** | 카드당 독립 PCIe 3.0 ×16 (`22.3 GB/s` 동시 H2D), 양방향 P2P `0↔1` **`12.3 GB/s`** |
| **CPU / RAM** | Intel Core i9-10920X (12C, AVX-512 VNNI no-VBMI, CPU 전문가 AVX2) / **182 GiB RAM** |
| **CUDA / Driver** | CUDA 13.0.88 / Driver 615.71.09 |
| **모델 아키텍처** | `qwen4exp` (56레이어 unrolled / 48고유 레이어, 512 전문가/레이어, top-10 + 1 shared, hidden 2560, vocab 248,320) |
| **드래프터 / 비전 / PLE** | DFlash2 (56레이어용 탭 `[5, 15, 33, 43, 53]` 내장) + Qwen3-VL Vision (`0.845 GiB`) + IQ4_NL Engram PLE (`--ple-io ram`) |
| **권장 실행 모드** | **`GPU_MODE=peer`** (`split` 대비 디코드 `+15~20%` 우수, 8개 루프 레이어 전체 중복 제거) |
| **권장 실행 옵션** | `--gpu 0,1 --gpu-mode peer --kv int8 --max-context 262144 --vram-reserve-mib 400 --peer-reserve-mib 600 --ple-io ram --expert-profile /opt/basalt/data/profiles/qwen4exp-56x512.prof --vision` |

### 기동 시 메모리 배치 (`Agnes-3.1-Pro-NVFP4.basalt`, SSD 스필 `0%`)
- **자동 루프 레이어 중복 제거**: `56 → 48` 고유 레이어 (`24→20`, `25→21`, `26→22`, `27→23`, `28→20`, `29→21`, `30→22`, `31→23`), **`10.55 GiB` RAM 절감**
- **CUDA 0 (Primary)**: Dense 가중치 + 탄력 KV(`4,096` 기본, 최대 **`262,144` 풀 컨텍스트** 지원, 경고 없음) + Vocab Head `155,904`행 + VRAM 핫 전문가 **`2,051`슬롯** (`381 MiB` 여유)
- **CUDA 1 (Peer)**: Peer 핫 전문가 **`4,117`슬롯 (`10.60 GiB`)** + Vocab Head `92,416`행 분산 + 장문 프롬프트 분산(`prompt split`, 레이어 `28–55`) 유지 (`593 MiB` 여유)
- **시스템 RAM 상주 (`64.37 GiB` page-locked + PLE `26.8 GiB`, 총 로드 `111.6 GiB` / `39 s`)**: SSD 스필 **`0.0 GiB (0%)`**
- **논리 전문가 커버리지 (GPU0 + GPU1)**: **`31~32%`** (`VRAM 10% + Peer 21~22%`, 중복 제거 전 `21%` 대비 `+10~11%p` 증가)

---

## 2. 핵심 최적화 아키텍처 (Plan B: 100% 무손실 루프 레이어 중복 제거)

### 2.1 모델 구조적 발견 (SHA-256 100% 바이트 동일성 검증)
`Agnes-3.1-Pro`는 48레이어 기반 모델의 중간 4개 레이어 블록(`20..23`)을 3회 반복(looped depth)해 56레이어로 펼친 구조이며, `.basalt` 파일 내 `experts` 섹션(`79,272,804,352 B` = `56 × 1,415,585,792 B`)의 레이어별 SHA-256 검증 결과 아래 그룹이 **바이트 단위로 100% 동일**합니다:

| 정규(Canonical) 레이어 | 동일 복제(Alias) 레이어 | 레이어당 용량 | 절감량 |
| :---: | :---: | ---: | ---: |
| Layer `20` | Layer `24`, `28` | `1.318 GiB` | `2.637 GiB` |
| Layer `21` | Layer `25`, `29` | `1.318 GiB` | `2.637 GiB` |
| Layer `22` | Layer `26`, `30` | `1.318 GiB` | `2.637 GiB` |
| Layer `23` | Layer `27`, `31` | `1.318 GiB` | `2.637 GiB` |
| **합계** | **8개 복제 레이어 제거** | — | **`10.55 GiB` RAM + `~860` VRAM 슬롯** |

### 2.2 구현 설계 — Canonical-Index 불변 조건
기존 엔진은 `24..31`을 별개 레이어로 취급해 RAM에 `10.55 GiB`를 중복 적재하고 GPU 0/1 VRAM에도 동일 전문가를 최대 3벌씩 중복 캐싱했습니다. 단순 테이블 미러링은 탄력 KV 축소/복원(`kv.cpp`, `memory.cpp`), 프리필 슬롯 대여(`prompt_read.cpp`, `vision.cpp`), `PeerExperts::lend/adapt`에서 이중 대여·이중 축출 버그를 유발하므로, 다음 불변 조건으로 깔끔하게 구현했습니다:

1. **호스트 소유권은 정규 레이어(`canon[l] == l`)에만 존재**:
   - `host_res`, `PeerExperts::res_`, `FileExpertSource`의 RAM 보완 오프셋(`complement_offsets_`), 적응형 사용량(`drive.d.usage`)은 오직 정규 레이어에만 슬롯/오프셋을 보유하며, 별칭 레이어(`24..31`)는 항상 `-1` / `kNoComplement` / `0.0f`를 유지합니다.
2. **자동 감지 + 100% 바이트 검증 (`FileExpertSource::detect_layer_aliases`)**:
   - `qwen4exp` 로드 시 3-point 64 KiB 샘플 해시(`< 5 ms`, 비-루프 모델은 즉시 반환)로 후보를 추린 뒤, 충돌 버킷만 멀티스레드 `pread_all` + `memcmp`로 **100% 전체 바이트 동일성**을 확인합니다.
   - `split` 모드에서는 파이프라인 스테이지 경계(`layer_group`)를 존중해 동일 GPU 스테이지 내부에서만 별칭을 허용합니다.
   - `BASALT_DEDUP_LOOPED_LAYERS=0` 환경 변수로 언제든 A/B 토글 가능합니다(기본값 ON).
3. **프로파일 정규화 및 3× 우선순위 합산 (`qwen4exp/load/sources.cpp`)**:
   - 초기 `qwen4exp-56x512.prof` (`28,672`쌍)를 정규 레이어 기준 `24,576`쌍으로 접으며, 역순위 가중치 `1 / (rank + 64)`를 합산해 **토큰당 3회 실행되는 `20..23`번 레이어 전문가가 자연스럽게 최상위 VRAM 슬롯에 우선 배치**되도록 합니다.
4. **GPU 디바이스 테이블 미러링 + 전 경로 리다이렉션**:
   - `res_put`(`token_path.cpp`)과 `Verifier::dm_sync`(`expert_plan.cpp`)에서 GPU로 업로드할 때만 정규 레이어 슬롯을 별칭 레이어 행으로 `memcpy` 미러링(`< 2 μs`)해 디바이스 커널은 수정 없이 56레이어 전체에서 캐시 히트를 누립니다.
   - `PeerExperts`, `expert_dispatch.cpp`, `prefill/*`, `SwapRanker`, `seed_usage_from_prompt`, `save_profile`(저장 시 56레이어 표준 포맷으로 재확장), 웹 UI 전문가 맵(`serve/commands.cpp`)을 모두 일관되게 연동했습니다.
5. **Docker Compose 개선 (`docker-compose.yml`)**:
   - `is_qwen4` 모델 판별에 `"agnes"` 추가 (`qwen4exp` 엔진 플래그 및 `learned-agnes-3.1-pro.prof` 자동 활성).
   - `./data/profiles:/opt/basalt/data/profiles:ro` 볼륨 마운트 추가로 프로파일 파일을 `/models/`에 중복 복사할 필요가 없어졌습니다.

---

## 3. 검증 및 A/B 벤치마크 실측

### 3.1 단위 테스트 및 100% 무손실 동등성 검증
- **단위 테스트 통과**: `file_expert_source_test` (`layer_alias` 보완 계획 검증 포함), `qwen4exp_tier_rank_test` (`1088` 패리티), `qwen4exp_peer_deal_test` 전부 `PASS`.
- **그리디 토큰 동등성 검증** (`data/bench/conv.ids`, `--greedy --max-new 64`, `BASALT_DEDUP_LOOPED_LAYERS=0` vs `1`):
  - **64 / 64 토큰 100% 완전 일치** (`first_diff=None`), RAM 보완 `71.85 → 61.29 GiB` (`-10.56 GiB`).

### 3.2 Plan B & Plan A 종합 A/B 벤치마크 (`basalt-bench`, `--seed 42`)

공통 옵션: `Agnes-3.1-Pro-NVFP4.basalt`, `qwen4exp-56x512.prof`, `--kv int8`, `--max-context 262144`, `--ple-io ram`, `--vision`, `--resident-experts`

| 구성 | 로드 용량 (가중치 시간) | GPU0/GPU1 슬롯 | 탄력 KV 최대 | 캐시 적중률 (`conv`/`struct`/`prose`) | `pp16384` | `tg conv` (1.2K) | `tg struct` (7.2K) | `tg prose` (1.1K) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **기준선** (`dedup=0`, `peer`, `700/600`, `AUTO`) | `121.8 GiB` (`46 s`) | `1,929` / `4,109` | `258,304` (경고) | `59.6%` / `66.2%` / `71.4%` | `1,381 t/s` | `33.3 t/s` | `34.3 t/s` | `30.9 t/s` |
| **Plan B** (`dedup=1`, `peer`, `700/600`, `AUTO`) | `111.3 GiB` (`42 s`) | `1,937` / `4,117` | `259,584` (경고) | `69.4%` / `75.0%` / `78.5%` | `1,365 t/s` | **`37.2 t/s`** | `36.4 t/s` | `32.4 t/s` |
| **Plan A+B 최종 (`dedup=1`, `peer`, `400/600`, `AUTO`)** | **`111.6 GiB` (`39 s`)** | **`2,051` / `4,117`** | **`262,144` (완전)** | **`71.7%` / `76.1%` / `80.1%`** | **`1,410 t/s`** | **`36.2 t/s`** | **`37.1 t/s`** | **`33.2 t/s`** |
| *비교: `peer`, `400/200`, `AUTO`* | `112.0 GiB` (`41 s`) | — | `262,144` | — | `1,072 t/s` ⚠️ | `35.4 t/s` | — | `34.2 t/s` |
| *비교: `peer`, `400/200`, `--spec 5`* | `112.0 GiB` (`42 s`) | — | `262,144` | — | — | `36.1 t/s` | — | `32.4 t/s` |
| *비교: `peer`, `400/200`, `--spec 6`* | `112.0 GiB` (`42 s`) | — | `262,144` | — | — | `34.4 t/s` | — | `33.7 t/s` |
| *비교: `split`, `400`, `AUTO`* | `114.9 GiB` (`41 s`) | — | `262,144` | — | `1,432 t/s` | `31.1 t/s` | — | `30.8 t/s` |

> **Plan A 튜닝 핵심 교훈**:
> - `--vram-reserve-mib 700 → 400` (GPU 0만 축소): GPU 0 전문가 슬롯 `+114`개 확보, `381 MiB`의 안전한 VRAM 여유 유지, `elastic KV < 262144` 경고 완전 해소.
> - `--peer-reserve-mib 600` 유지 필수: `200 MiB`로 줄이면 CUDA 1 여유가 `193 MiB`로 떨어져 `prompt split`(최소 `256 MiB` 필요)과 `vocab head split`이 모두 꺼지면서 `pp16384`가 `1,410 → 1,072 t/s`로 급락합니다.
> - `GPU_MODE=peer` + `SPEC=AUTO`: `split` 대비 디코드 `+15~20%` 빠르고 `--spec 5/6`보다 일관되게 우수합니다.

---

## 4. 운영 `.env-agnes31-pro` 권장 설정 및 참고 사항

```dotenv
# /mnt2/basalt/.env-agnes31-pro (API_KEY 제외, chmod 600 유지)
MODEL=Agnes-3.1-Pro-NVFP4
MODEL_ALIAS=agnes-3.1-pro
GPUS=0,1
GPU_MODE=peer
GPU_SHARE=
MAX_LEN=262144
PARALLEL=1
VRAM_RESERVE_MIB=400
KV_RESIDENT=0
KV_CACHE=int8
SPEC=AUTO
DRAFTER=
VISION=ON
PLE_IO=ram
EXPERT_PROFILE=/opt/basalt/data/profiles/qwen4exp-56x512.prof
HANJA_FILTER=OFF
HANJA_PENALTY=5.0
REFUSAL=OFF
FORCE_CALL_ON_REOPEN=ON
CACHE_EVICTION=value
```

### 참고: `Agnes-3.1-Pro-EXL3-z256-Basalt` 호환성
- `d0p3/Agnes-3.1-Pro-EXL3-z256-Basalt` (`94.98 GiB`, EXL3 `mul1` 평균 3.48 bpw, 고유 전문가 `49.37 GiB`) 역시 동일한 56레이어(`24..31 == 20..23`) 구조이며 `basalt-3060X2`의 `qwen4exp` EXL3 GPU/Peer/CPU 커널 및 본 PR의 루프 레이어 자동 중복 제거(`-9.45 GiB` 절감)가 그대로 동작합니다. 다운로드 후 `MODEL=Agnes-3.1-Pro-EXL3-z256`으로 교체하면 바로 기동할 수 있습니다.

---

## 5. `sm_86` 무손실 디코드·프리필 3단계 최적화 (`3fdaa90aa` ~ `719987c0b`)

`Agnes-3.1-Pro-NVFP4.basalt` (`vx-p6-ko-dflash2-gen3` 한국어 DFlash2 드래프터 패치 적용)를 대상으로 2× RTX 3060 12GB(`sm_86`)에서 **100% 무손실** 엔진 최적화를 3단계로 구현·검증·운영 반영했습니다.

### 5.1 적용된 커밋 (`basalt-3060X2/main`, 최신 `719987c0b`)
1. **Phase 1 — DFlash2 드래프트 고속화 (`3fdaa90aa`)**:
   - `Q8_0` 2-bit screened top-16 드래프트 헤드 + solo/batch CUDA Graph 캡처(101 노드).
   - 텍스트 기반 `--draft-vocab` 로더 및 한국어 DFlash2 어휘 목록 `data/draft-vocab/agnes31-ko-dflash2.txt` (30,936 IDs, 전체 248,320 대비 `~8×` 축소).
   - `--exp df2_block=N` 드래프트 블록 길이 오버라이드 지원.
   - 효과: 드래프트 지연 `8.70 ms → 2.51 ms` (`b16`) / `1.99 ms` (`b8`), GPU0 캐시 슬롯 `2,045 → 2,124` (`+79` 슬롯).
2. **Phase 2 — Verifier `hc_fused_ada` 활성화 (`2d20bf58c`)**:
   - `sm_86+` 검증 경로(`verify/`)에 `hc_fused_ada_read` 연결 (`verify_hc_ada=1` 기본 ON, `glue_on`/`sh_read`/`mid_chain_ada` 보존).
   - 효과: `T=6..8` verify 윈도우 `-3.7 ~ -6.0 ms` 단축, Phase 1+2 + `df2_block=8`에서 `conv 37.3 → 45 t/s (+20.6%)`, `prose 33.6 → 39 t/s (+16.1%)`.
3. **Phase 3 — NVFP4 프리필 최적화 및 `prompt_split` auto 버그 수정 (`eeb3c6f08`)**:
   - INT8 Tensor Core 융합 MoE 커널 `v2_kernel<T_NVFP4>` (`table4_half` + `__constant__ float k_nvfp4_scale[128]` LUT, `fused_nvfp4=1` 기본 ON on `CC < 100`): 단일 레이어 512 전문가 커널 속도 MMQ 대비 **`1.24× ~ 1.73×` 고속화** (`T=2048: 27.07 → 15.65 ms`, `T=8448: 55.93 → 42.27 ms`, `T=16384: 92.39 → 74.48 ms`; `v2 vs MMQ rel RMS 7.39e-05`, permutation invariance `0 / 1,868,800` 차이).
   - `layout.cpp`: `!mmq_plan().fallback`일 때 미사용 `dq_gu`/`dq_d` 버퍼 제거 (`-78.6 MiB`) → auto 청크 `12,800 → 16,384` 확장.
   - `expert_fused.cpp`: 배치당 1회 `cudaEventRecord` 및 `per = min(ring/3, 32)` 배치 파이프라인 최적화.
   - `load/prompt_split.cpp`: `o.prefill_auto == true`일 때 `o.prefill_chunk` 미확정(`65536`)으로 인해 멀티 GPU `prompt split`이 꺼지던 버그 수정 (`startup_read_cap()` 도입 → CUDA1 `layers 28-55` 정상 활성화).
   - 효과 (`basalt-bench -p 16384,32768 --seed 42`):
     - **`pp16384`**: `1,102 t/s` → **`1,419 t/s` (`+28.8%`)**
     - **`pp32768`**: `1,149 t/s` → **`1,790 t/s` (`+55.8%`)**
4. **Docker Compose 연동 (`719987c0b`)**:
   - `docker-compose.yml`에 `DRAFT_VOCAB` (`/opt/basalt/data/draft-vocab/<name>` 자동 매핑) 및 `EXP_FLAGS` (`eng["exp"]`) 환경변수 추가.

### 5.2 단위 테스트 · 100% 무손실 검증 · 라이브 한국어 실측
- **단위 테스트 전부 PASS**: `qwen4exp_dflash2_checks_test`, `qwen4exp_draft_list_test`, `qwen4exp_dflash2_proposal_test`, `prompt_split_state_test` (26개 구성), `prefill_layout_test` (5모드 `12,554` 케이스 0 실패), `prefill_fused_iq_test --only=NVFP4`.
- **100% 무손실 그리디 패리티** (`--greedy --adapt-every 0`, `ROUTE_PRIOR` 미적용):
  - `all_on` (Phase 1+2+3 + `--draft-vocab`) vs `--spec 0` (드래프트/최적화 전부 OFF 기준선): `short` **48/48 토큰 완전 일치**, `long8k` **8/8 토큰 완전 일치**.
- **라이브 한국어 3종 검증** (`basalt:sm86` `a652f06d4e34`, `ROUTE_PRIOR=0.25`, `DRAFT_VOCAB=agnes31-ko-dflash2.txt`, `EXP_FLAGS=df2_block=8`, 콜드 스타트 직후):
  - `KO-tech`: `34.8 t/s`, `acc=52%`, `dl=1.7`, `hit=75.2%`
  - `KO-code`: `38.1 t/s`, `acc=54%`, `dl=2.0`, `hit=71.9%`
  - `KO-prose`: `33.4 t/s`, `acc=42%`, `dl=1.5`, `hit=76.0%`

### 5.3 현재 운영 `.env-agnes31-pro` 추가 항목 및 `ROUTE_PRIOR` 선택 가이드
```dotenv
# 100% 무손실 최적화 옵션 (권장)
DRAFT_VOCAB=agnes31-ko-dflash2.txt
EXP_FLAGS=df2_block=8

# 선택적 근사 가속 옵션 (유손실): VRAM 상주 전문가로 라우팅을 약간 편향
# 100% 원본 품질(완전 무손실)을 원하면 아래 줄을 주석 처리(#ROUTE_PRIOR=0.25) 후 재기동
ROUTE_PRIOR=0.25
```
- `DRAFT_VOCAB` + `EXP_FLAGS=df2_block=8` + Phase 1/2/3 엔진 최적화는 **100% 무손실**입니다(`ROUTE_PRIOR` 없이도 `pp16384 1,419 t/s`, `pp32768 1,790 t/s`, `tg conv 45 t/s`, `tg prose 39 t/s`).
- `ROUTE_PRIOR=0.25`는 캐시 적중률을 높여 디코드 속도를 추가로 올리지만 라우팅을 미세하게 변경하는 **유손실(근사) 옵션**입니다.

---

## 6. `basalt-bench` 실행 방법

> **주의**: `basalt-bench`는 두 장의 RTX 3060 VRAM과 RAM(~111 GiB)을 모두 사용하므로, 실행 전 운영 `basalt` 컨테이너를 반드시 중지(`docker stop basalt`)하고 종료 후 다시 시작(`docker start basalt`)하세요. 엔진 옵션은 반드시 `--` 구분자 뒤에 전달합니다.

### 6.1 Docker 이미지(`basalt:sm86`)로 실행 (권장)

**① 100% 무손실 풀 벤치마크 (프리필 16K/32K + 디코드 `conv/struct/prose`)**
```bash
cd /mnt2/basalt
docker stop basalt

docker run --rm --gpus all --ipc=host   --ulimit memlock=-1 --ulimit stack=67108864   -v /mnt2/basalt/models:/models:ro   -v /mnt2/basalt/data/profiles:/opt/basalt/data/profiles:ro   -v /tmp/bench_logs:/tmp/bench_logs   --entrypoint /opt/basalt/bin/basalt-bench   basalt:sm86   --model /models/Agnes-3.1-Pro-NVFP4.basalt   -p 16384,32768 -t conv,struct,prose --seed 42   --logs /tmp/bench_logs   --   --kv int8 --gpu 0,1 --gpu-mode peer   --vram-reserve-mib 400 --peer-reserve-mib 600   --expert-profile /opt/basalt/data/profiles/qwen4exp-56x512.prof   --ple-io ram   --draft-vocab /opt/basalt/data/draft-vocab/agnes31-ko-dflash2.txt   --exp df2_block=8

docker start basalt
```

**② `ROUTE_PRIOR=0.25` 포함 비교 측정**
- 위 명령의 맨 끝에 `--route-prior 0.25`만 추가하면 됩니다.

**③ 프리필만 빠르게 측정 / 디코드만 측정**
- 프리필만: `-p 16384,32768` (`-t ...` 생략)
- 디코드만: `-t conv,struct,prose` (`-p ...` 생략)
- 상세 엔진 로그 확인: `/tmp/bench_logs/engine.log`

### 6.2 호스트 빌드 바이너리(`/mnt2/basalt-v090`)로 직접 실행
```bash
docker stop basalt
cd /mnt2/basalt-v090

./bin/basalt-bench   --model /mnt2/basalt/models/Agnes-3.1-Pro-NVFP4.basalt   -p 16384,32768 -t conv,struct,prose --seed 42   --logs /tmp/bench_agnes   --   --kv int8 --gpu 0,1 --gpu-mode peer   --vram-reserve-mib 400 --peer-reserve-mib 600   --expert-profile /mnt2/basalt/data/profiles/qwen4exp-56x512.prof   --ple-io ram   --draft-vocab /mnt2/basalt-v090/data/draft-vocab/agnes31-ko-dflash2.txt   --exp df2_block=8

docker start basalt
```

