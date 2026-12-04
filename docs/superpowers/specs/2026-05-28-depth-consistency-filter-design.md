# Depth Consistency Filter for SAM3 Road Hazard Detection — Design

**Status:** Approved + D12 보강 완료 (재구현 완료, 단위 테스트 20/20 통과)
**Date:** 2026-05-28
**Author:** jaehyeon + Claude

---

## 1. 목적 (Why)

SAM3 + open-vocabulary 프롬프트 기반 위험물 감지는 **2D 마스크 겹침**만으로 도로 ROI 여부를 판단한다. 이로 인해 다음과 같은 false positive가 남는다:

- 공중에 떠있는 나뭇가지/덩굴이 2D상 도로와 겹쳐 보이는 경우
- 도로 뒤편 멀리 있는 차량/벽면 패턴이 도로 영역과 시각적으로 합쳐지는 경우
- 차량 보닛/표지판 등 도로처럼 보이는 평평한 표면

**Depth estimation을 도입해, 위험 후보 마스크의 접지선(perimeter ∩ 도로)이 인접 도로 픽셀과 비슷한 깊이에 있는지 검증한다.** 깊이가 크게 다르면 도로 위에 있는 객체가 아니라고 판단하고 기각.

---

## 2. 역할 정의

- **하는 일:** 2D 겹침을 통과한 위험 후보를 3D consistency로 한 번 더 거른다.
- **하지 않는 일:** 절대 거리 측정, 도로 평면 복원, 위험물 실제 크기 측정 (모두 향후 별도 작업으로 분리 가능).
- **모델 출력 활용:** Depth Anything V2의 *상대 깊이*만 사용 (이웃 픽셀 비교가 목적이므로 metric depth 불필요).

---

## 3. 파이프라인 배치

기존 흐름은 [`task2_road_hazard_lib/processing.py`](../../scripts/task2_road_hazard_lib/processing.py)의 `process_frame()` 안에서 진행된다.

```
SAM3 set_image_once
  └─► get_road_mask_for_frame    (캐시, 300초마다 갱신)
  └─► detect_hazard_evidence
  └─► (옵션) tile pass
  └─► filter_by_road_roi          ── 2D 겹침 필터
  └─► filter_by_depth_consistency ◄── NEW (이 spec의 대상)
  └─► limit_hazard_detections
  └─► (옵션) YOLO 차량 억제
  └─► temporal confirmation
```

**배치 근거:**

| 위치 | 이유 |
|------|------|
| `filter_by_road_roi` **뒤** | 2D 겹침 통과한 후보만 depth 검증 → 대다수 후보는 2D에서 이미 걸러져 depth 계산량 최소화 |
| `limit_hazard_detections` **앞** | quota 채우기 전에 잘못된 후보 제거 → 진짜 위험물이 상위 N개 안에 살아남을 확률↑ |
| YOLO **앞** | 차량 위에 잘못 잡힌 hazard도 depth로 잡힐 수 있음 (보너스) |

---

## 4. Depth 모델

### 선택: [`depth-anything/Depth-Anything-V2-Small-hf`](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)

| 항목 | 값 |
|------|---|
| 파라미터 | 25M |
| 라이선스 | Apache-2.0 (상용 OK) |
| FP16 VRAM | ~50–200MB 추가 |
| 추론 시간 (RTX급) | 30–50ms / frame @ 518px |
| 출력 | 상대 깊이맵 (큰 값 = 가까움) |

**대안 (필요 시 교체 가능):**

- `unidepth-v2-vits14`: metric depth 필요 시 (실제 cm/m 단위가 필요해질 때)
- `onnx-community/depth-anything-v2-small`: ONNX/TensorRT 배포 시
- `Video-Depth-Anything-Small`: 비디오 시간 일관성 필요 시

### Lazy 호출 (D5 강화)

- `filter_by_road_roi` 결과가 모든 카테고리에서 비어있으면 → depth 미호출.
- detection은 있지만 **검증 가능한 표본이 부족**하면 → depth 미호출. 구체적 조건: 모든 detection이 접지선 < min_samples 이고 off-road body < min_samples 일 때 (= 어떤 detection도 depth로 verdict 못 내림).
- 적어도 한 detection이 검증 가능하면 depth_map을 **프레임당 1회만** 계산하고 살아남은 모든 detection이 공유.
- 결과적으로 (a) 약한 SAM3 노이즈만 있는 프레임은 depth 안 돌고 (b) 의미 있는 후보가 있는 프레임만 검증.

### 로딩

`task2_road_hazard_lib/depth.py` 신설. SAM3와 같은 시점(`runtime.py` 부근)에서 1회 load.

```python
class DepthEstimator:
    def __init__(self, device, model_id="depth-anything/Depth-Anything-V2-Small-hf",
                 dtype=torch.float16):
        ...

    @torch.inference_mode()
    def infer(self, image: PIL.Image) -> np.ndarray:
        # H x W float32 relative depth map, larger = closer
        ...
```

추론 후 `torch.cuda.empty_cache()`로 메모리 회수 (기존 `_release_backbone` 패턴과 동일).

---

## 5. 3D Consistency 알고리즘

### 5.1 입력 / 출력

**입력**

- `image: PIL.Image` — 현재 프레임
- `road_mask: np.ndarray[bool]` (H×W) — SAM3로 얻은 도로 ROI
- `hazard_results` — `filter_by_road_roi` 통과한 카테고리별 후보들
- `depth_map: np.ndarray[float32]` (H×W) — DA V2 Small 출력 (큰 값 = 가까움)

**출력**: depth consistency를 통과한 후보들만 남긴 `hazard_results` (동일 구조, 각 detection에 `depth_check` 메타 추가)

### 5.2 의사코드 (detection 1개당)

```python
def check_detection_depth_consistency(det, road_mask, depth_map,
                                      R=DEPTH_NEIGHBOR_RADIUS,
                                      tau=DEPTH_CONSISTENCY_TOL,
                                      min_samples=DEPTH_MIN_SAMPLES):
    hazard_mask = det["mask"]                          # bool HxW

    # (a) 접지선 추출  ── boundary_pixels는 geometry.py에 신규 추가:
    #     mask & ~erode(mask, 1) (cv2.erode + uint8 변환, fallback은 PIL MinFilter)
    hazard_perimeter = boundary_pixels(hazard_mask)
    contact = hazard_perimeter & road_mask             # 도로와 닿은 둘레

    # (b) 이웃 도로 띠 ── 기존 geometry.dilate_mask 재사용
    neighbor_band = dilate_mask(contact, R) & road_mask & ~hazard_mask

    # (b-2) D12: 마스크 본체 중 도로 밖에 있는 부분 ─ phantom 검출용
    off_road_body = hazard_mask & ~road_mask

    # 이웃 도로 띠 자체가 표본 부족이면 비교 대상이 없음 → fallback ACCEPT
    if neighbor_band.sum() < min_samples:
        return ACCEPT

    d_neighbor = float(np.median(depth_map[neighbor_band]))

    # (c)+(d) 접지선 검사 (표본 충분할 때만)
    contact_ok = True
    if contact.sum() >= min_samples:
        d_contact = float(np.median(depth_map[contact]))
        rel_diff_contact = abs(d_contact - d_neighbor) / (abs(d_neighbor) + 1e-6)
        contact_ok = rel_diff_contact <= tau

    # (f) D12: off-road body 검사 (표본 충분할 때만)
    body_ok = True
    if off_road_body.sum() >= min_samples:
        d_off_body = float(np.median(depth_map[off_road_body]))
        rel_diff_body = abs(d_off_body - d_neighbor) / (abs(d_neighbor) + 1e-6)
        body_ok = rel_diff_body <= tau

    # (e) 둘 다 표본 부족이면 검증 불가 → fallback ACCEPT
    if contact.sum() < min_samples and off_road_body.sum() < min_samples:
        return ACCEPT

    # 둘 중 하나라도 실패하면 REJECT, 모두 통과하면 ACCEPT
    return ACCEPT if (contact_ok and body_ok) else REJECT
```

`boundary_pixels()`와 `dilate_mask()`는 모두 [`geometry.py`](../../scripts/task2_road_hazard_lib/geometry.py)에 둔다. `dilate_mask`는 이미 존재(cv2 + PIL fallback) — `boundary_pixels`만 신규 추가.

### 5.3 핵심 결정 사항 (쉬운 설명)

#### (a) 접지선 = "hazard 마스크의 1픽셀 둘레 ∩ 도로 마스크"

위험 마스크 자체가 아니라 **그 가장자리(둘레, perimeter)**만 뽑는다. 그 둘레 픽셀들 중 **도로 마스크와 겹친 픽셀들**만 "접지선"으로 간주.

```
위험 마스크 모양 → ⬤ (꽉 찬 도형)
1px 둘레         → ◯ (테두리만)
∩ road_mask      → 도로와 닿은 테두리 부분만 남음 (= 접지선)
```

**왜?** 위험물 가운데 픽셀은 도로가 아니라 위험물 자체의 깊이를 가진다. 우리가 알고 싶은 건 "이게 정말 도로 위에 *놓여있는가*"이므로, **도로와 직접 닿은 픽셀의 깊이가 도로의 깊이와 같은지** 보는 것이 의미론적으로 맞다.

#### (b) 이웃 도로 띠 R = 24px

접지선 픽셀을 **24픽셀만큼 부풀린(dilate) 영역 ∩ 도로 ∩ ¬hazard** 을 "비교용 이웃 도로"로 사용.

```
접지선 (얇은 노란 선)
  └─ 24px 부풀림 → 약간 두꺼운 띠
       └─ 도로 마스크와 교집합 → "이웃 도로 픽셀들"
       └─ hazard 자체는 제외 (자기 자신과 비교 금지)
```

**왜 24px?**
- 너무 작으면 (예: 4px) 표본 픽셀 수가 부족해서 통계가 안 나온다.
- 너무 크면 (예: 200px) 원근 효과로 깊이 변화가 커져서 "공정한 비교"가 안 된다.
- 1280×720 CCTV 기준 도로 폭의 5~10% 정도. 가까운 도로면 안에서만 비교하도록 의도.

#### (c) Median (중앙값) 사용, Mean (평균) 아님

접지선 픽셀 수십~수백 개의 깊이값을 하나의 숫자로 요약할 때 **중앙값**을 사용.

**왜?** Depth 모델은 그림자/경계 같은 어려운 픽셀에서 종종 이상값을 낸다. 평균은 이상값 몇 개에 휘둘리지만, **중앙값은 절반 이상이 깨져야 흔들린다.** 마스크 가장자리는 본질적으로 noisy하므로 중앙값이 robust.

#### (d) 임계값 τ = 0.15 (15% 상대 차이)

```
rel_diff = |depth(접지선) - depth(이웃 도로)| / depth(이웃 도로)
```
이 값이 **0.15 이하면 통과, 초과면 기각.**

**왜 절대값이 아니라 비율?** DA V2 출력은 미터(m) 같은 절대 단위가 아니라 임의 스케일(상대 깊이). "차이 5단위"는 의미가 없고, "약 15% 정도 다르냐" 형태로 봐야 한다.

**왜 15%?**
- 진짜 도로 위 객체끼리는 보통 5% 이내 차이
- 공중에 떠있는 가지/먼 배경물체는 보통 30~50% 이상 차이
- 15%는 중간 안전선. 데이터를 보면서 조정 가능.

#### (e) 표본 부족 시 ACCEPT (= 통과)

접지선과 마스크 본체(off-road) **둘 다** 20픽셀 미만이면 검증 자체가 불가능하므로 통과시킨다. 또는 이웃 도로 띠 자체가 20px 미만이면 비교 대상이 없어 통과.

**왜?** 저 멀리 작은 돌멩이는 접지선 5~10px, 본체도 거의 없으니 표본 자체가 부족하다. 통계가 못 미덥다고 기각하면 작은 위험물을 다 놓친다. 단, 둘 중 하나라도 충분한 표본이 있으면 그쪽 검사는 적용해 phantom mask는 잡는다.

#### (f) D12 — 마스크 본체(off-road body) 깊이 검사

`hazard_mask ∩ ¬road` (마스크 중 도로 밖에 있는 부분)의 median depth도 이웃 도로 깊이와 비교한다. 충분한 표본이 있을 때만 적용, τ 초과면 REJECT.

**왜?** 접지선 검사만으로는 "마스크 대부분이 도로 밖 배경에 있고, 도로에 닿은 부분은 작은데 그 부분 깊이는 도로와 같은" phantom 케이스를 못 잡는다. 실제 사례:

- **frame 48의 SAM3 phantom**: 마스크 150,578px 중 도로 ∩ 마스크 = 40px (0.03%). 접지선 17px은 실제 도로 위에 있어 도로 깊이와 일치. 그러나 *마스크의 나머지 150,538px* (나무·하늘·건물 영역)는 도로와 완전히 다른 깊이.
- 이 검사를 추가하면: off-road body의 median depth = 멀리 있는 산/하늘 깊이 → 도로 깊이와 큰 차이 → **REJECT** ✓

**진짜 도로 위 객체에는 영향 없음:**
- 완전히 도로 위에 있는 작은 돌: off_road = 0px → 검사 skip
- 평평한 물웅덩이: off_road ≈ 0~소량, 있어도 도로 옆 지면이라 깊이 비슷 → 통과
- 가로지른 쓰러진 나무: off_road는 도로 옆 인도/풀밭, 도로 깊이와 비슷 → 통과
- 도로 가장자리 돌: off_road는 도로 옆 지면, 깊이 비슷 → 통과

### 5.4 출력 메타데이터

**통과한 detection**에는 검사 흔적이 메타데이터로 남는다 (`results.py`의 직렬화 단계에서 JSONL 결과에 포함):

```python
det["depth_check"] = {
    "depth_contact_median": float(d_contact),
    "depth_neighbor_median": float(d_neighbor),
    "depth_rel_diff": float(rel_diff),
    "depth_contact_samples": int(contact.sum()),
    "depth_neighbor_samples": int(neighbor_band.sum()),
    "depth_accepted": True,
}
```

표본 부족으로 fallback ACCEPT된 경우에는 `depth_rel_diff: None`, `depth_accepted: True`로 기록하여 사후에 구별 가능.

기각된 detection은 최종 결과 리스트에서 빠진다 (디버그 로그는 향후 옵션, Section 9 참고).

---

## 6. CLI / 설정

Depth consistency 필터는 **기본 활성화**된 상태로 시작하며, 4개 파라미터를 CLI로 노출하여 튜닝 가능하게 둔다.

### 6.1 추가될 CLI 옵션

| 옵션 | 타입 | 기본값 | 설명 |
|------|------|--------|------|
| `--depth-model` | str | `depth-anything/Depth-Anything-V2-Small-hf` | HuggingFace 모델 ID |
| `--depth-consistency-tol` | float | `0.15` | τ — 상대 깊이 차이 임계 (15%) |
| `--depth-neighbor-radius` | int | `24` | R — 접지선에서 이웃 도로 픽셀까지 반경 (px) |
| `--depth-min-samples` | int | `20` | 접지선/이웃 띠 표본 부족 fallback 기준 |

토글 옵션(`--use-depth-filter`)은 두지 않는다. 필터는 항상 활성화. (테스트/디버그용 우회가 필요하면 `--depth-min-samples`를 매우 크게 설정해 모든 detection이 fallback ACCEPT 경로를 타게 만들면 됨)

### 6.2 코드 상수 (defaults)

`task2_road_hazard_lib/constants.py`에 다음을 추가하고 위 CLI 기본값으로 사용:

```python
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_CONSISTENCY_TOL = 0.15       # 15% relative depth diff
DEPTH_NEIGHBOR_RADIUS = 24         # pixels
DEPTH_MIN_SAMPLES = 20             # 표본 부족 fallback 기준
```

CLI에서 명시되지 않으면 위 상수가 그대로 쓰인다.

---

## 7. 결정 기록 (Decision Log)

| # | 결정 | 근거 |
|---|------|------|
| D1 | 목적은 **false positive 제거** (3D consistency 필터) | 사용자 요구 명확. metric 측정/3D 복원은 별도 작업 |
| D2 | 깊이 비교 대상은 **C안: 접지선 (perimeter ∩ road) ↔ 인접 road 픽셀** | 가장 의미론적으로 정확. 길쭉한 객체/평평한 객체 모두에 자연스러움 |
| D3 | 위치: `filter_by_road_roi` 뒤, `limit_hazard_detections` 앞 | 계산량 최소화 + quota 효과 + YOLO 보너스 |
| D4 | 모델은 **Depth Anything V2 Small** (상대 깊이, FP16) | Apache-2.0, 25M, real-time 가능, SAM3 ViT와 공존 가능 |
| D5 | **Lazy 호출 (강화)**: 2D 필터 통과 후보 중 *검증 가능한* 게 있을 때만 depth 추론 — 즉 적어도 한 detection의 접지선 또는 off-road body 픽셀 수 ≥ min_samples. 아니면 어차피 모두 fallback ACCEPT라 무의미 | 약한 후보(작은 마스크)만 있는 프레임에선 depth가 어차피 통계 검증 못 함 → 불필요한 GPU 추론 회피 |
| D6 | 접지선 = boundary(hazard) ∩ road (1px 둘레 × 도로 교집합) | 도로와 닿은 픽셀만 비교 → 의미론적으로 정확 |
| D7 | 이웃 도로 띠 반경 **R = 24px** | 표본 충분 + 원근 영향 미미한 절충값 (1280×720 기준) |
| D8 | 비교 통계는 **median** | 마스크 경계는 noisy → mean은 outlier에 취약 |
| D9 | 임계값 **τ = 0.15** (상대 차이) | DA V2는 임의 스케일 → 비율 기반 비교. 도로위 5% vs 공중 30%+의 중간 안전선 |
| D10 | 표본 < 20px이면 **ACCEPT** (fallback) | 작은 hazard 보호. 통계 부정확보다 false negative가 더 비용 큼 |
| D11 | 필터 **기본 ON**, 4개 파라미터만 CLI로 노출 | 새 모델 도입이지만 사용 가치 충분 → 디폴트 활성화로 검증 가속 |
| D12 | 접지선 검사 외에 **off-road body (`hazard ∩ ¬road`) 깊이 검사**도 병행. 둘 다 표본이 충분하면 둘 다 적용, 둘 중 하나라도 τ 초과면 REJECT | 접지선만으로는 "마스크 본체는 배경에 있고 도로에 살짝 닿은 phantom"을 못 잡음 (frame 48 사례). 진짜 도로 위 객체는 off-road body가 작거나 도로 옆 지면이라 영향 없음 |

---

## 8. Evidence & Diagrams

이미지 소스 스크립트: [`images/2026-05-28-depth-consistency/generate_diagrams.py`](images/2026-05-28-depth-consistency/generate_diagrams.py)
(재생성: `python docs/superpowers/specs/images/2026-05-28-depth-consistency/generate_diagrams.py`)

### Fig 1 — C-strategy geometry (supports D2)

![C-strategy geometry](images/2026-05-28-depth-consistency/fig1_c_strategy_geometry.png)

위험 후보 마스크 (빨강) 의 perimeter 중 도로 마스크 (회색) 와 겹치는 부분 = **접지선 (노랑)**.
접지선 픽셀의 깊이 vs 그 옆 반경 R 이내 **이웃 도로 픽셀 (파란 띠)** 깊이를 비교한다.
두 분포가 임계 τ 이내면 유지, 그렇지 않으면 false positive로 기각.

### Fig 2 — Pipeline placement & lazy invocation (supports D3, D5)

![Pipeline placement](images/2026-05-28-depth-consistency/fig2_pipeline_lazy_invocation.png)

새 단계 `filter_by_depth_consistency` (주황) 는 `filter_by_road_roi` 뒤, `limit_hazard_detections` 앞에 들어간다.
2D 필터에서 살아남은 detection이 한 건이라도 있을 때만 depth 모델을 호출하고, 결과 depth map은 그 프레임의 모든 후보가 공유한다.

### Fig 3 — Depth model trade-off (supports D4)

![Depth model trade-off](images/2026-05-28-depth-consistency/fig3_depth_model_tradeoff.png)

real-time budget (≤100ms/프레임) 안에 들어오는 모델 중, **Apache-2.0 + 실시간** 조건을 모두 만족하는 건 현재 **DA V2 Small** 뿐. 회색은 비상업 라이선스(CC-BY-NC), 빨강은 budget 초과. metric depth가 필요해지면 UniDepth V2-S로 교체 가능하지만 라이선스 검토 필요.
(latency 수치는 공개 벤치/공식 카드 기반의 근사치이며, 자체 환경에서 실측 후 갱신할 것.)

### Fig 4 — Algorithm steps (supports D6, D7, D8, D9, D10)

![Algorithm steps](images/2026-05-28-depth-consistency/fig4_algorithm_steps.png)

4단계 시각화:

1. **Step 0** — hazard 마스크가 도로 위에 있는 초기 상태
2. **Step (a-1)** — `boundary(hazard)` 1픽셀 둘레만 추출 (빨간 테두리)
3. **Step (a-2)** — 그 둘레 중 도로 마스크와 겹치는 부분 = **접지선 (노랑)**
4. **Step (b)** — 접지선을 R=24px dilate 후 도로와 교집합, hazard 자체는 제외 = **이웃 도로 띠 (파랑)**

이후 단계 (c), (d), (e)는 픽셀 단위 통계: 두 영역의 median depth를 비교, 상대 차이 τ=0.15 임계 적용, 표본 < 20px이면 fallback ACCEPT.

---

## 9. 향후 확장 (Out of Scope, 참고용)

- **기각된 detection 디버그 로깅** → `--depth-debug-keep` 같은 옵션으로 기각된 후보도 JSONL에 별도 필드로 기록 (튜닝/false-negative 분석용)
- 위험물 **실제 크기 추정** → metric depth 모델로 교체 + 카메라 내부 파라미터 필요
- 위험물 **거리/긴급도 순위** → metric depth + scene 좌표계
- **도로 평면 명시 복원** → 더 정교한 plane-fitting 필요
- **시간 일관성** → Video Depth Anything 또는 detection-level temporal smoothing
