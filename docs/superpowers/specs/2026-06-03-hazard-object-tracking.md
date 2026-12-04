# 도로 위험물 Object Tracking (영속 ID 부여) — 설계·구현 정리

> 작성일 2026-06-03 · 브랜치 `fix/road-mask-union-bloat`
> 목적: 프레임마다 독립 검출만 하던 SAM3 도로 위험물 파이프라인에, 같은 물리적 위험물을
> 프레임 간 **같은 ID**로 인식하도록 multi-object tracking을 추가. → 중복 알림 방지 / 고유
> 개수 집계 / 체류시간(dwell) 측정.

---

## 1. 참고 논문 / 연구

운영 조건(**고정 CCTV + 정지형 위험물 + 시간 기반 샘플링**)에 어떻게 들어맞는지까지 매핑해 조사함.
표준 MOT는 25~30 FPS 밀집 비디오를 가정 → 본 파이프라인의 희소 샘플링(기본 10초)에서는 칼만
등속 가정이 깨지므로 "어떤 논문을 참고하느냐"가 달라진다.

### Tier 1 — Tracking-by-Detection 기본기 (채택 경로의 토대)
- **SORT** — Bewley et al., ICIP 2016, arXiv:1602.00763. IoU+헝가리안 매칭의 최소 골격. 연관 로직의 원형.
- **DeepSORT** — Wojke et al., ICIP 2017, arXiv:1703.07402. 외형 임베딩 Re-ID (향후 가림/재등장 강화 시).
- **ByteTrack** — Zhang et al., ECCV 2022, arXiv:2110.06864. 저신뢰 검출까지 2단계 연관 → SAM3 score가 흔들리는 약한 위험물 유지.

### Tier 2 — 저프레임레이트/희소 관측 (본 조건에 더 근접)
- **OC-SORT** — Cao et al., CVPR 2023, arXiv:2203.14360. 가림·비선형 운동·희소 관측에 강건, 등속 가정 완화.
- **ColTrack** — Frame-Rate-Insensitive MOT, ICCV 2023, arXiv:2308.05911. 저FPS에서 표준 MOT가 무너지는 이유를 정면으로 다룸.

### Tier 3 — 마스크 기반 추적 (이미 SAM 마스크 보유 → 직접 관련)
- **McByte / "Temporally Propagated Masks and Bounding Boxes"** — arXiv:2409.14220 (2024). 마스크를 연관 단서로 융합 → box 대신 mask IoU를 쓰는 근거.
- **SAM2MOT** — arXiv:2504.04519 (2025). "Tracking by Segmentation". · **Seg2Track-SAM2** — arXiv:2509.11772 (2025).

### Tier 4 — 모델 내장 추적 (향후 승급 경로)
- **SAM 2** — Ravi et al., 2024, arXiv:2408.00714. memory bank 비디오 추적.
- **SAM 3 / 3.1** — Meta, 2025-11-19. 개념 분할 + 다중 객체 비디오 추적. 코드베이스에 이미 `Sam3TrackerPredictor` 임포트됨.

---

## 2. 설계 결정 (프로젝트에 맞는 방식 고민)

| 결정 | 선택 | 근거 |
|---|---|---|
| 추적 패러다임 | **Tracking-by-detection (가벼운 연관 모듈)** | SAM3 프레임별 검출 유지, 변경 최소. SAM3 내장 비디오 추적기는 *조밀한 시간 연속성*을 가정해 10초 샘플링에선 굶주림 → 과함 |
| 모션 모델 | **없음 (예측 위치 = 직전 위치)** | *대체로* 고정 CCTV + 정지 위험물 기준 → 칼만 등속 예측은 10초 갭에서 노이즈만 주입. (예외: 카메라 PTZ·흔들림·이동 위험물 → §7) |
| 연관 단서 | **카테고리별 mask IoU (greedy) + centroid 거리 fallback** | 마스크 보유(McByte). 카테고리당 N≈1~3이라 헝가리안 불필요(scipy 의존 X, 결정적) |
| 트랙 수명 | **경과 초(sec) 기준** (프레임 수 X) | 샘플링이 시간 기반이고 가변 → dwell 측정과 직결 |
| 확정 게이트 | `min_hits=2` | 한 프레임 깜빡임 오검출을 unique/알림에서 제외 |
| 스트림 격리 | **카메라별 tracker 1개** (`MultiStreamContext` 필드) | `RoadMaskState`/`TemporalConfirmation` 패턴 미러 → 카메라 간 ID 혼선 방지 |

핵심 코드: [tracking.py](../../../scripts/task2_road_hazard_lib/tracking.py) `HazardTracker.update()` —
①시간 기반 age-out → ②카테고리별 그리디 IoU 매칭 → ②b centroid fallback → ②c 신규 트랙 생성 →
③`min_hits` 도달 시 확정/알림(1회) → ④요약 반환.

**산출물(JSONL, 가산적 — 기존 키 불변):** 검출별 `track_id`, 프레임별 `unique_hazard_count`,
`unique_hazard_count_by_category`, `new_hazard_track_ids`(알림 dedup), `active_tracks`(각 `dwell_sec`).
오버레이 라벨 `category#id`, 상단 배지 `unique=N`.

---

## 3. 구현 & 커밋 내역

### (a) 커밋됨 — `21d2ea7 "object tracking 적용"` (648 insertions / 12 files)
| 파일 | 내용 |
|---|---|
| `tracking.py` (+258, 신규) | `HazardTracker` + `_Track` + `build_hazard_tracker` |
| `processing.py` (+12) | `process_frame`에 `tracker` 파라미터 + 본경로/도로미검출 분기 양쪽 `tracker.update` |
| `results.py` (+8) | 검출별 `track_id` + `tracking_summary` 상위 키 |
| `visualization.py` (+8) | 오버레이 라벨에 `#track_id` |
| `video.py` (+13) | `MultiStreamContext.tracker` + 단일/다중 4개 인스턴스화 + 3개 호출부 + `frame_label` unique 배지 |
| `cli.py` (+28) | `--track-max-age-sec` 등 인자 |
| `constants.py` (+10) | `DEFAULT_TRACK_*` |
| `test_hazard_tracker.py` (+229, 신규) / `test_tracking_integration.py` (+77, 신규) | 단위·통합 테스트 |

이 커밋에는 다각도 **적대적 리뷰 워크플로(26개 에이전트, 22발견/17확인)** 결과 반영분도 포함:
비단조 타임스탬프 가드(음수 dwell·age-out 정지 방지), centroid fallback 해상도 가드,
`_unique_seen` set→정수 카운터(무한 증가 제거) 등.

### (b) 미커밋 (워킹트리) — max_age 튜닝 + 계층적 은퇴
out_night_3 분석(§4) 이후 추가. `constants.py`, `tracking.py`, `cli.py`, `test_hazard_tracker.py`:
- 확정 트랙 수명을 길게(운영자가 `DEFAULT_TRACK_MAX_AGE_SEC=43200` 12h로 설정)
- **미확정(노이즈) 트랙은 짧게 은퇴** (`DEFAULT_TRACK_UNCONFIRMED_MAX_AGE_SEC=300`, 효과값 `min(this, max_age)`)
- `--track-unconfirmed-max-age-sec` 인자 + 계층 테스트 2개

---

## 4. 검증 & 근거 (out_night_3 실측)

12개 카메라 라이브 RTSP 야간 런(`out_night_3/`). 카메라 03·04에 고정된 낙하 나무 **1그루씩**.

### 발견: 기본 `max_age=30초`에서 **심각한 ID 파편화**
야간 SAM3의 `fallen_tree` 검출이 **40~150초씩 깜빡이며 드롭아웃** → 30초 은퇴 창보다 길어
나무가 사라질 때마다 새 ID 재생성 → **고정 나무 1그루가 unique 6(cam04)/3(cam03)으로 과다 카운트.**

![max_age sweep](images/2026-06-03-hazard-object-tracking/fig1_maxage_sweep.png)

![cam04 track_id timeline](images/2026-06-03-hazard-object-tracking/fig2_id_timeline.png)

기록된 검출(박스)을 의사 마스크로 복원해 실제 `HazardTracker`로 재생(replay)한 결과:

| max_age | cam04 (나무 1) | cam03 (나무 1) |
|---|---|---|
| **30s (구 기본값)** | unique=**6** ❌ | unique=**3** ❌ |
| 120s | 1 | 2 |
| **300s** | **2** ✅ | **1** ✅ |
| 600s | 2 | 1 |

(cam04의 잔여 2는 SAM3가 한 나무를 큰 박스+하단 박스로 **과분할**한 것 — 추적이 아닌 검출/dedup 영역.)

### 수정: 계층적 은퇴로 12시간을 안전하게
- 확정 위험물 = 길게 유지(12h), 미확정 노이즈 = 300초에 은퇴 → 12시간 설정에도 **메모리가
  "진짜 위험물 개수 × 2MB"로 한정**(노이즈 누적 차단). 1920×1080 마스크 = 약 2.07MB/트랙.
- max_age=43200(12h) 재생 검증: cam04 unique=2 / **peak 살아있는 트랙 2개**, cam03 unique=1 / **peak 1개**.

### 테스트
- conda `sam3` 환경 unittest: **55개 전부 통과** (단위 + 통합 + 계층 은퇴 테스트).
- 실제 6프레임 E2E: 파이프라인 완주, 모든 검출 `track_id` 부여, **음수 dwell 0건**, JSONL JSON 직렬화 OK.

실행:
```bash
PYTHONPATH=scripts python -m unittest discover -s test -p "test_*.py"
```

---

## 5. 운영 가이드
```
# 12시간 동안 같은 위험물을 같은 ID로 유지
--track-max-age-sec 43200
# (--track-unconfirmed-max-age-sec 는 기본 300초 자동 적용 → 노이즈만 빠르게 정리)
```
- `max_age` = "안 보인 지 N초 지나면 트랙(ID) 폐기" → **위험 객체 ID 수명**. 도로 ROI(`--road-refresh-interval-seconds`)·검출과는 독립.
- 마스크 흔들림이 크면 `--track-iou-match-threshold`↓ 또는 `--track-centroid-match-dist`↑. 첫 검출부터 즉시 카운트하려면 `--track-min-hits 1`.

## 6. 알려진 한계 / 후속
- **과분할**: 한 위험물이 여러 마스크로 쪼개지면 별 ID로 카운트(검출/within-frame dedup 영역, 추적 무관).
- **장기 재식별 없음**: `max_age` 초과로 사라졌다 재등장하면 새 ID. 임의 길이 가림에 강건하려면 **위치 기반 re-ID(은퇴 버퍼)** 가 다음 단계(리뷰 #9).
- **승급 경로**: 이동 카메라/조밀 추적이 필요해지면 이미 임포트된 `Sam3TrackerPredictor`(memory bank) 활용.

---

## 7. 카메라 움직임 · 이동 위험물 (요구사항 갱신 2026-06-03)

운영 조건 보정: 카메라는 **대체로 고정이나 가끔 수동 PTZ 재배치·흔들림**이 있고, 위험물은
**대체로 정지하나 느리게~빠르게 이동할 수도** 있음. 처리 FPS는 **일부 스트림 조밀화 가능**.

| 요인 | 빈도/성격 | 현재 영향 | 대응 |
|---|---|---|---|
| 카메라 흔들림(작은 떨림) | 가끔, 일시적 | IoU 약간↓, 보통 다음 샘플에 복귀 | 현 IoU(0.3)+centroid가 흡수. 필요시 `--track-centroid-match-dist`↑ |
| 카메라 수동 PTZ 재배치 | 드묾(하루~며칠) | 시야 이동 → 옛 위치 트랙 오연관 → 카운트 오염 | **ROI overlap 급락 감지 → 트랙 리셋** (아래 제안) |
| 위험물 느린 이동 | 상황별 | 10초 내 변위가 마스크 이내면 연관 유지 | centroid fallback; 조밀화 시 안정 |
| 위험물 빠른 이동 | 가끔 | 10초 갭 변위 과대 → 연관 실패, 새 ID | **근본 한계** → 해당 스트림 1-2fps 조밀화 또는 SAM3 비디오 추적기 |
| 긴 가림 후 같은 자리 복귀 | — | — | ✅ 긴 `max_age`(12h)가 위치로 자동 재연관 |

### 제안: 카메라 재배치 시 트랙 리셋 (무거운 CMC 대신 경량)
- **신호**: `RoadMaskState.temporal_overlap_ratio` — 정상 시 ~0.99(검증: out_night_3 cam03=0.989), 재배치 시 급락.
- **동작**: overlap < 임계(예 0.5)인 프레임에서 해당 스트림 tracker의 **live 트랙만 비움**(`unique_count`·`next_id`는 유지).
  재배치 후엔 새 시야이므로 옛 위치 연관을 끊어 카운트 오염을 방지.
- **한계**: 신호는 도로 갱신 프레임(주기 ~60초)에만 갱신 → 감지 최대 ~60초 지연(드문 수동 재배치엔 허용).
- 무거운 CMC(BoT-SORT 호모그래피 워핑)는 *주기적 PTZ 순찰*일 때만 필요 — 현재 불요.

### 빠른 이동 위험물
- 10초 샘플링에선 어떤 연관도 한계(변위 과대). **"일부 조밀화 가능"** 답변에 맞춰, 이동 추적이 중요한
  스트림/시간대만 1-2fps로 올리면 mask-IoU 연관이 다시 신뢰성↑. 그래도 부족하면 `Sam3TrackerPredictor`로 승급.
