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
