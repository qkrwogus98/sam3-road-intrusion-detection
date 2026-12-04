# Road ROI Tiling for Small Hazard Detection — Design

## 배경

`scripts/task2_road_hazard.py`는 도로 위 hazard(물, 낙석, 나무, 흙)를 SAM3 텍스트 프롬프트로 검출한다. 현재는 풀프레임 1패스 추론만 하는데, SAM3 processor가 입력 이미지를 **정사각형 1008×1008로 강제 리사이즈**한다 (`sam3/model/sam3_image_processor.py:24`). 1920×1080 입력은 가로 1.91배·세로 1.07배로 압축되고 종횡비도 깨져, 14×14 픽셀 규모의 작은 hazard는 7×13 정도로 줄어 사실상 사라진다.

해법 후보 중 (a) processor `resolution`을 키우는 방법은 ViT 백본이 `img_size=1008, pretrain_img_size=336`로 사전학습돼 있어 외삽 위험과 메모리·시간 3~5배 부담을 안고 효과가 불확실하다. (b) **도로 ROI를 잘라 1008로 늘려 한 번 더 추론**하는 타일 패스는 사전학습 분포 내에서 작은 객체의 픽셀 면적을 사실상 2배 이상 키워준다.

이 문서는 (b)의 구체 설계를 정의한다.

## 목표

- 1920×1080급 입력에서 14~28 픽셀 규모의 작은 hazard(작은 물웅덩이, 자갈, 잔가지, 흙더미)의 recall을 의미 있게 높인다.
- 기존 풀프레임 검출이 잘 잡는 큰 hazard의 recall을 떨어뜨리지 않는다.
- 기본 동작은 변경하지 않는다(off가 기본). 옵트인으로만 활성화.
- 기존 ROI 필터·dedupe·temporal confirmation 등 후처리 파이프라인을 재사용한다.

## 비목표

- SAM3 모델 가중치·구조 변경. 백본 해상도(`resolution`) 변경은 본 설계 범위 밖.
- 2×2 이상 그리드 타일링(추후 확장 여지로 남김. 본 설계는 단일 ROI crop만).
- 추가 학습된 보조 detector(예: 도로 특화 YOLO) 도입.
- 결과 JSON 스키마에 detection 출처(full/tile) 메타 추가.

## 아키텍처 개요

`process_frame` 내부 흐름:

```text
1. set_image(원본) → base_state_full                    (기존)
2. get_road_mask_for_frame → road_mask                   (기존)
3. detect_hazard_evidence(base_state_full) → full        (기존)
   ── 풀프레임 base_state 해제 (메모리 회수) ──
4. compute_tile_bbox(road_mask) → bbox 또는 None
5. crop_and_letterbox(image, bbox) → tile_image, transform
6. set_image(tile_image) → base_state_tile
7. detect_hazard_evidence(base_state_tile) → tile_local
8. remap_masks_to_full(tile_local, transform, H, W) → tile
   ── 타일 base_state 해제 ──
9. merged = per-category concat(full, tile) → dedupe     (기존 dedupe_detections 재사용)
10. filter_by_road_roi(merged, road_mask)                (기존)
11. limit_hazard_detections(merged)                       (기존)
```

타일 패스는 **새 마스크 후보를 추가하는 augmentation pass**일 뿐이며, ROI 필터·dedupe·limit·YOLO 후필터·temporal confirmation은 병합 결과에 기존 그대로 적용된다.

`--tile-mode off`(기본)일 때는 4~9 단계를 스킵하고 정확히 기존과 동일한 동작을 보인다.

## 컴포넌트

### 신규 모듈: `scripts/task2_road_hazard_lib/tiling.py`

세 함수와 한 dataclass를 노출한다.

```python
@dataclass
class TileTransform:
    bbox: Tuple[int, int, int, int]   # 원본 프레임 (x0, y0, x1, y1)
    scale: float                       # bbox → letterbox-resized 비율
    pad_left: int                      # letterbox 좌측 패딩 (target_resolution 좌표계)
    pad_top: int                       # letterbox 상단 패딩
    resized_w: int                     # letterbox 내 실제 컨텐츠 폭
    resized_h: int                     # letterbox 내 실제 컨텐츠 높이
    target_resolution: int             # = processor.resolution (1008)


def compute_tile_bbox(
    road_mask: np.ndarray,
    image_size: Tuple[int, int],       # (width, height)
    padding_ratio: float,
    min_bbox_pixels: int,
    max_coverage_ratio: float,
) -> Optional[Tuple[int, int, int, int]]:
    """road_mask True 픽셀의 외접 bbox에 padding_ratio만큼 확장, 프레임 클리핑.
    스킵 조건:
      - road_mask가 None이거나 True 픽셀 없음 → None
      - 클리핑된 bbox의 한 변이 min_bbox_pixels 미만 → None (과확대 위험)
      - bbox 면적 / 프레임 면적 ≥ max_coverage_ratio → None (이득 없음)
    """


def crop_and_letterbox(
    image: PIL.Image.Image,
    bbox: Tuple[int, int, int, int],
    target_resolution: int,
) -> Tuple[PIL.Image.Image, TileTransform]:
    """bbox로 crop → 종횡비 보존하며 long-side를 target_resolution에 맞춤 →
    중앙 정렬 후 (target_resolution, target_resolution) 캔버스에 회색(0.5) 패딩.
    transform에 좌표 매핑 정보 기록."""


def remap_mask_to_full(
    tile_mask: np.ndarray,              # SAM3가 반환한 마스크 (target_resolution, target_resolution)
    transform: TileTransform,
    full_shape: Tuple[int, int],        # (H, W)
) -> np.ndarray:
    """letterbox 패딩 영역 절단 → bbox 크기로 nearest-neighbor 또는 bilinear 리사이즈
    (마스크는 bool이므로 임계값 0.5로 재이진화) → 원본 프레임 H×W 빈 마스크에
    bbox 위치로 paste. 반환은 bool ndarray."""
```

**좌표 매핑의 정확성**: `sam3_image_processor.py:42-58`의 `set_image`는 입력 이미지의 `image.size`를 그대로 `original_height/width`로 저장하고, `_forward_grounding`(L211-216)에서 마스크를 그 크기로 `interpolate`한다. 즉 letterbox 적용된 1008×1008 PIL 이미지를 넣으면 반환 마스크도 1008×1008로 나온다. 이를 letterbox 패딩 스트라이프(`pad_left`/`pad_top` 만큼)를 잘라낸 뒤 bbox 크기로 리사이즈하면 원본 프레임 좌표계로 매핑된다.

### 수정 모듈: `processing.py`

`process_frame`에 타일 패스 분기를 추가한다. 핵심 변경점:

1. 풀프레임 `detect_hazard_evidence` 호출 직후, `base_state_full["backbone_out"]`을 `del`하고 `torch.cuda.empty_cache()` 호출(메모리 회수).
2. `args.tile_mode == "roi"`일 때 `tiling.compute_tile_bbox` → bbox가 None이 아니면 crop·set_image·detect·remap 실행.
3. 풀프레임/타일 결과를 카테고리별로 concat하고 `dedupe_detections` 한 번 더 호출(기존 함수 재사용, IoU=`args.dedupe_iou`).
4. 이후 `filter_by_road_roi` → `limit_hazard_detections`는 기존 순서대로.

`process_frame` 시그니처는 변경하지 않는다(args 통해 모든 옵션 전달).

### 수정 모듈: `cli.py`

argparse에 4개 인자 추가:

```text
--tile-mode {off,roi}             기본 "off"
--tile-padding-ratio FLOAT        기본 0.05
--tile-min-bbox-pixels INT        기본 256
--tile-max-coverage-ratio FLOAT   기본 0.65
```

`--tile-mode off`일 때 나머지 세 인자는 파싱은 되지만 `processing.py`에서 무시된다(argparse 레벨의 동적 비활성화는 하지 않음; 코드 복잡도 회피).

### 수정 모듈: `constants.py`

```python
DEFAULT_TILE_MODE = "off"
DEFAULT_TILE_PADDING_RATIO = 0.05
DEFAULT_TILE_MIN_BBOX_PIXELS = 256
DEFAULT_TILE_MAX_COVERAGE_RATIO = 0.65
```

### 수정 모듈: `hazards.py` (선택)

병합 로직이 단순(카테고리별 concat 후 dedupe)하면 `processing.py` 내부 인라인으로 충분하다. 별도 헬퍼 함수가 명료성에 도움되면 `merge_per_category(full, tile)`를 추가.

## 데이터 흐름과 좌표계 정합성

1. 원본 이미지: `H × W`(예: 1080×1920) 좌표계.
2. `road_mask`: `H × W` bool.
3. `bbox`: 원본 좌표계 `(x0, y0, x1, y1)`. `x1 - x0 = bbox_w`, `y1 - y0 = bbox_h`.
4. letterbox: long-side fit. `scale = target_resolution / max(bbox_w, bbox_h)`. `resized_w = round(bbox_w * scale)`, `resized_h = round(bbox_h * scale)`. `pad_left = (target_resolution - resized_w) // 2`, `pad_top = (target_resolution - resized_h) // 2`.
5. SAM3 입력: `target_resolution × target_resolution` PIL RGB 이미지. 패딩 영역은 uint8 128(SAM3 normalize의 mean=0.5, std=0.5 기준에서 정확히 0이 되는 중성값).
6. SAM3 반환 mask: `target_resolution × target_resolution` bool.
7. 역변환:
   - `mask_content = tile_mask[pad_top : pad_top + resized_h, pad_left : pad_left + resized_w]`
   - `mask_bbox = resize(mask_content, (bbox_h, bbox_w))` (bilinear → `> 0.5` 임계)
   - `full_mask = zeros((H, W), bool); full_mask[y0:y1, x0:x1] = mask_bbox`

bbox와 매핑된 마스크는 원본 좌표계이므로 이후 `filter_by_road_roi`(road_mask와 직접 logical_and), `dedupe_detections`(mask_iou)가 그대로 동작한다.

`box`(bbox로 함께 반환되는 xyxy 좌표)도 동일하게 역변환해야 한다. SAM3의 box는 `set_image`에 들어간 이미지 크기 기준이므로, target_resolution 좌표계에서 → letterbox 패딩 차감 → bbox 좌표계 → 원본 좌표계 평행이동을 적용한다. `remap` 함수가 (mask, box) 쌍을 함께 처리하도록 한다.

## 에러 처리

- `road_mask` 없음(검출 실패 + polygon fallback도 없음) → 타일 패스 스킵, 풀프레임 결과만 사용.
- `compute_tile_bbox` None 반환(작거나 큰 ROI) → 타일 패스 스킵.
- 타일 추론 자체에서 빈 결과 → 풀프레임 결과만 사용(정상 흐름).
- GPU OOM 등 예외 → 타일 패스만 try/except로 감싸 경고 출력 후 풀프레임 결과만 사용(파이프라인 중단 금지).

## 메모리 영향

- `set_image`는 `model.backbone.forward_image(image)`를 수행하므로 ViT forward 1회분 추가 메모리·시간을 쓴다.
- 풀프레임 `base_state["backbone_out"]`은 풀프레임 `detect_hazard_evidence` 종료 직후 해제 가능(이후 풀프레임 base_state 참조 없음). `del` + `torch.cuda.empty_cache()` 호출로 회수.
- 결과 mask들은 이미 `infer_prompt_from_state`(`runtime.py:103-126`)에서 CPU numpy로 옮긴 후이므로 GPU 텐서가 누적되지 않는다.
- 추론 시간은 약 2배(풀프레임 1회 + 타일 1회). 기존 `--process-every-seconds 1.0` 기본값을 유지하면 단일 RTSP 카메라에서 처리 가능 범위 내.

## 테스트 전략

1. **단위 테스트** (`tiling.py`):
   - `compute_tile_bbox` 스킵 조건(작은 bbox, 큰 coverage, None road_mask)
   - `crop_and_letterbox` ↔ `remap_mask_to_full` 라운드트립: 합성 마스크(예: bbox 내 단일 직사각형 True 영역)를 letterbox에 넣고 다시 매핑했을 때 IoU ≥ 0.95.
2. **통합 테스트** (이미지 한 장):
   - 작은 hazard가 포함된 샘플 이미지에서 `--tile-mode off`/`roi` 두 모드로 돌려 카테고리별 detection 수를 비교. `roi`에서 ≥ `off` 만족(non-regression).
3. **회귀 테스트**:
   - 기존 샘플 이미지 셋에서 `--tile-mode off`로 돌렸을 때 결과 JSON이 변경 전과 비트 동일(혹은 score 차이가 부동소수점 노이즈 이내).

## 검증 기준

- 작은 객체 포함 샘플에서 `roi` 모드가 작은 hazard recall을 측정 가능하게(>20% 상대 개선) 끌어올린다.
- 큰 hazard 포함 샘플에서 `off`와 `roi` 사이 recall 차이가 ±5% 이내.
- `off` 모드 출력이 기존 결과와 일치.
- 단일 1920×1080 프레임 처리 시간 증가가 약 2배 이내(±20%).

## 영향받는 파일 요약

| 파일 | 변경 |
| --- | --- |
| `scripts/task2_road_hazard_lib/tiling.py` | 신규: `TileTransform`, `compute_tile_bbox`, `crop_and_letterbox`, `remap_mask_to_full` |
| `scripts/task2_road_hazard_lib/processing.py` | `process_frame`에 타일 패스 분기와 병합 추가; 풀프레임 backbone_out 해제 |
| `scripts/task2_road_hazard_lib/cli.py` | `--tile-mode`, `--tile-padding-ratio`, `--tile-min-bbox-pixels`, `--tile-max-coverage-ratio` 추가 |
| `scripts/task2_road_hazard_lib/constants.py` | `DEFAULT_TILE_*` 네 상수 추가 |
| `scripts/task2_road_hazard_lib/hazards.py` | (선택) `merge_per_category` 헬퍼; processing 내부 인라인이면 변경 없음 |

## 향후 확장 여지 (이번 설계 범위 밖)

- 2×2 그리드 타일링(경계 overlap 처리 포함)
- 도로 ROI 종횡비에 따른 1×2 / 2×1 adaptive 분할
- letterbox를 풀프레임에도 적용(별도 검토. 이번엔 풀프레임 패스는 건드리지 않음)
