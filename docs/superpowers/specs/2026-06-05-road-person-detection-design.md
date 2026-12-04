# 도로 위 사람 감지 (`road_person`) 설계

**작성일:** 2026-06-05
**브랜치:** fix/road-mask-union-bloat

## 목표

도로 위에 사람이 있으면 **5번째 위험 카테고리 `road_person`**으로 감지하여, 기존 위험물(물·돌·토사·쓰러진나무)과 **동일하게** 취급한다:
- `detected/` 오버레이에 박스 표시
- `events.log` / `detections.jsonl` 기록
- HazardTracker가 `track_id` / `dwell` 부여
- 위험 프레임으로 간주되어 결과 영상에 포함

## 결정 사항 (사용자 승인)

| 항목 | 결정 |
|---|---|
| 취급 | 위험물과 동일 (5번째 카테고리) |
| 감지기 | SAM3 텍스트 프롬프트 |
| depth 필터 | 사람은 **우회**(미적용) |
| 도로 판정 | **"발이 도로"** — 마스크 하단 band가 도로와 겹치면 도로 위 |

## 핵심 문제와 해결

사람은 발만 도로에 닿고 몸통은 도로 *위쪽* 공간에 솟아 있다. 그래서:
1. **depth 일관성 필터**가 사람을 "허상(phantom) 마스크"로 오인해 제거할 위험이 크다 (`phantom_only` 모드는 도로 밖 비율이 높은 마스크를 거부).
2. **전체 마스크 겹침** 기준의 `filter_by_road_roi`로는 발만 닿은 사람이 탈락할 수 있다.

→ 사람을 기존 4종 필터 경로에서 **분리(pop)** 하여 depth/도로겹침을 건너뛰고, 자체 **발-도로 판정**만 거친 뒤 다시 **합친다(merge)**. 기존 필터 함수는 한 줄도 바뀌지 않는다.

## 아키텍처 (pop / merge)

`process_frame` 내부 흐름:

```
base_state = set_image_once(...)
road_mask  = get_road_mask_for_frame(...)
if road_mask is None: 사람 포함 전부 skip (기존과 동일)

hazard_results = detect_hazard_evidence(...)        # road_person 포함 검출 (HAZARD_PROMPTS)

# (옵션) tile pass: _merge_per_category 가 HAZARD_PROMPTS 순회 → road_person 타일분도 병합

person_raw     = hazard_results.pop("road_person")  # tile까지 합쳐진 사람을 분리 (depth/road-roi 우회)
                                                    # ※ pop은 반드시 tile pass 이후, filter_by_road_roi 직전

# ── 기존 4종만 ──
hazard_results = filter_by_road_roi(hazard_results, road_mask, ...)   # 무수정
hazard_results = <depth 필터>(hazard_results, ...)                    # 무수정, 사람 안 봄

# ── 사람 독립 경로 ──
hazard_results["road_person"] = persons_on_road(person_raw, road_mask, args)

# 이후 limit / yolo / temporal / tracker / serialize → 전부 자동
```

### 자동 처리되는 하류 (검증 완료)

`hazard_results.items()`로 일반 순회하므로 road_person이 자동 포함된다:
- `results.hazard_counts` / `serialize_results` — 집계·직렬화
- `hazards.TemporalConfirmation.update` — `HAZARD_PROMPTS` 순회 → 등록만 하면 확정 처리
- `tracking.HazardTracker.update` — `hazard_results.items()` 순회, 카테고리별 독립 추적
- `event_log.iter_detection_events` — 카테고리 무관 순회
- `visualization.render_overlay` — `hazard_results.items()` 순회 (색만 추가 필요)

## 판정 규칙: "발이 도로"

`feet_on_road(mask, road_mask, band_ratio, expand_pixels)`:
1. 사람 마스크의 bounding box를 구한다.
2. bbox 하단 `band_ratio`(기본 0.2 = 20%) 높이의 띠(band) 영역에 한정한 사람 마스크를 만든다.
3. 도로 마스크를 `expand_pixels`(기존 `road_expand_pixels` 재사용)만큼 팽창한다.
4. (발 band ∩ 팽창 도로)의 픽셀 수 ≥ `min_foot_overlap_pixels`(기본 3) 이면 **True (도로 위 사람)**.

`persons_on_road(dets, road_mask, args)`: 각 사람 검출에 `feet_on_road`를 적용해 통과한 것만 반환. depth 미적용.

## 변경 파일

1. **`constants.py`**
   - `HAZARD_PROMPTS`에 `"road_person": ["person", "pedestrian", "people", "person walking"]` 추가.
   - `VEHICLE_CLASSES`에서 `"person"` 제거 (YOLO 차량 억제가 사람을 self-suppress 하지 않도록).
   - `DEFAULT_PERSON_FOOT_BAND_RATIO = 0.2`, `DEFAULT_PERSON_MIN_FOOT_OVERLAP_PIXELS = 3`.
2. **`person.py`** (신규) — `feet_on_road(...)`, `persons_on_road(...)`.
   - 작은 단일 책임 모듈로 분리(hazards.py 비대 방지).
3. **`processing.py`** — `process_frame`에 pop/merge 블록 추가 + person.py import.
4. **`visualization.py`** — `color_map["road_person"] = (255, 0, 255)` (마젠타, 기존 색과 구분).
5. **`test/test_person_on_road.py`** (신규) + 회귀.

## 엣지 케이스

- `road_mask` 없음 → 사람도 skip (기존 no-road 경로와 동일, road_person 빈 리스트).
- 여러 명 → 각자 검출/박스/track_id.
- 걷는 사람 → 1fps에서 마스크 IoU가 끊겨 track_id가 갈릴 수 있음. **v1 허용**(정적 위험물용 추적기 그대로 사용). 추후 필요 시 개선.
- 차량 위/멀리 있어 발이 도로 밖 → 제외.

## 테스트 (TDD)

| 테스트 | 검증 |
|---|---|
| `feet_on_road` 발 도로 | 하단 band가 도로와 겹치면 True |
| `feet_on_road` 공중/도로밖 | 몸통만 겹치거나 도로 밖이면 False |
| `persons_on_road` | 통과한 사람만 반환, depth 호출 없음 |
| `process_frame` pop/merge | road_person이 depth 필터를 거치지 않고 결과에 포함 (모킹) |
| `render_overlay` | road_person 박스가 마젠타로 그려짐 |
| `event_log` | `road_person` 줄 생성 |
| 회귀 | 기존 86개 테스트 무변경 통과 |

## YAGNI (이번 범위 제외)

- YOLO 사람 검출/보강
- 걷는 사람 re-identification
- 사람 카운트를 위험물 카운트와 분리
- 사람 전용 알림/임계값 튜닝 UI
