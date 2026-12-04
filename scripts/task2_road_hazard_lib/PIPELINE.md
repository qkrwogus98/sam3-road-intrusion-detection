# Road Hazard Pipeline (task2_road_hazard_lib)

CCTV 도로 위험물(물·돌·토사·쓰러진 나무) 탐지 파이프라인. SAM3 grounding + Depth 일관성 필터 + per-object tracking을 짧은 clip 단위로 실시간 처리한다.

진입점: `cli.py::main` → 입력 종류에 따라 분기.

---

## 1. 입력 모드 (4종)

| 모드 | CLI | 처리 함수 | 설명 |
|------|-----|-----------|------|
| 단일 이미지 | `--image` | `process_image_paths` | 프레임 1장 |
| 이미지 디렉터리 | `--image-dir` | `process_image_paths` | 정렬된 프레임 묶음 |
| 비디오/스트림 | `--video` / `--stream` / `--ip` / `--ip-file` | `process_video_or_stream` | 파일 또는 RTSP. **Live record 모드**: RTSP → `tmp/`에 clip 녹화 후 같은 프로세스가 소비 |
| Consume-only | `--consume-clips` | `run_consume_pipeline` | 녹화 안 함. 외부 capturer(예: Jetson Thor)가 `tmp/`에 떨군 clip만 소비 |

핵심 운영 모드는 **clip 기반**(Live record / Consume). 둘 다 동일한 `process_clip` → `finalize_frame` 추론 코어를 쓴다. 차이는 clip을 누가 만드느냐뿐.

---

## 2. 디렉터리 레이아웃 (카메라별)

`clip_paths.py::camera_paths` 가 결정. `tmp/`는 **공유 입력**(capturer가 채움) → namespace 안 붙음. 나머지 5개 출력 폴더는 `--output-namespace`(Thor에서 `grounding_watch`) 하위로 격리되어 동거 앱과 충돌 방지.

```
<output>/<camera_id>/
├── tmp/                         # 입력 clip (YYYYMMDD_HHMMSS_mmm.mp4), rolling
└── <namespace>/
    ├── processed/               # <stem>.done 마커 + hazard 프레임 overlay JPEG (FLAT)
    ├── events/<event_ts>/       # 이벤트당: 탐지 still .jpg + ±window 원본 clip .mp4
    ├── depth/                   # <stem>_<frame>.png depth map + <stem>.done
    ├── road_masks/              # 카메라별 road ROI .npz 캐시
    └── log/                     # timing.csv, 이벤트 로그
```

`processed/<stem>.done` = "이 clip 추론 끝" 영속 마커. 재시작 시 `select_next_clip`이 이걸로 중복 추론을 건너뛴다. (참고: 현재 브랜치에서 `.done` 생성은 옵션으로 비활성화 가능 — tmp 보존정책이 실제 중복차단.)

---

## 3. 전체 흐름

```mermaid
flowchart TD
    A[RTSP / 외부 capturer] -->|clip_recorder.py<br/>ffmpeg 3s clip| B[(tmp/*.mp4)]
    B --> C[select_next_clip<br/>다음 미처리 clip 선택]
    C --> D[decode_frames_strided<br/>cross-clip frame stride 샘플링]
    D --> E{change gating?<br/>road ROI 변화 無}
    E -->|정적, skip| F[직전 grounded 결과 재사용]
    E -->|변화 有| G[GPU: SAM3 encode + road/hazard grounding]
    G --> H[finalize_frame: CPU 필터 체인]
    F --> H
    H --> I[hazard 프레임만 render → overlay JPEG]
    I --> J[EventRecorder: still + ±window 원본 clip]
    H --> K[event_log / timing.csv]
```

### 단계별

1. **녹화** (`clip_recorder.py`, Live 모드만): RTSP → ffmpeg로 `--clip-seconds`(기본 3s) clip을 `tmp/`에 떨굼. `--clip-retention`(기본 500) 초과 시 가장 오래된 clip prune. 외부 capturer를 쓰면 이 단계 생략.

2. **clip 선택** (`select_next_clip`): `tmp/`에서 `.done` 없는 가장 오래된 clip 선택. 처리 전에 `rt.processed`에 claim → 동시 worker가 같은 clip 안 집게.

3. **디코드 + 샘플링** (`clip_extract.py::decode_frames_strided`): clip을 `--clip-fps`(기본 0.2~1.0)로 frame-stride 추출. **phase carry**: clip 경계를 넘어 stride가 균등하게 이어져 0.2fps 같은 저속에서도 프레임을 빠뜨리지 않음. consume 모드는 `--decode-prefetch`로 다음 clip을 백그라운드에서 미리 디코드(GPU 작업 중 디코드 stall 제거).

4. **(옵션) Change gating** (`change_gate.py`): `--change-gating` on이면 road ROI 영역이 직전 grounded 프레임과 같으면 SAM3+depth(GPU 병목 ~70-76%)를 **건너뛰고** 직전 필터 결과 재사용. 변화 테스트는 모든 샘플 프레임에서 돌아 mid-clip 출현은 절대 놓치지 않음. heartbeat(`--change-gate-max-skip-sec`)로 완전 정적이어도 주기적 강제 re-ground. 정적 CCTV 실시간 처리 핵심 레버.

5. **GPU grounding** (`processing.py::process_clip_frames` → `hazards.py::detect_hazard_evidence`): clip의 모든 프레임을 batch로 SAM3 encode + road/hazard prompt decode. `--clip-batch-size`(기본 1)로 batch 조절(OOM 시 per-frame fallback). road ROI는 `road.py`가 캐시/폴리곤/주기적 refresh로 관리.

6. **CPU 필터 체인** (`finalize_frame`, 아래 §4) — GPU 없음. clip이 GPU forward를 한 번에 묶고 이 단계는 프레임별로 capture 순서대로 돌아 tracker/temporal state 일관성 유지.

7. **렌더 + 이벤트**: hazard 있는 프레임만 overlay(road seg + hazard mask/box + track id) JPEG로 staging → 전부 성공해야 `processed/`로 atomic move + `.done` 기록(부분 실패 시 마커 안 남겨 재시도). `EventRecorder`가 이벤트별 still + ±window 원본 clip 생성.

---

## 4. 프레임별 필터 체인 (`finalize_frame`)

raw 탐지 → 확정까지 순차 필터. **순서가 곧 우선순위**.

```
raw hazard 탐지 (per category)
  │
  ├─ filter_by_road_roi        road ROI와 겹치는 mask만 통과 (overlap ratio / 절대 px / coverage guard)
  ├─ depth consistency filter  contact line vs 인접 road의 상대 depth차 > τ(0.15)면 reject (lazy: 표본 충분할 때만)
  │                            └ off-road body reject (phantom mask 가드, phantom_only 모드)
  ├─ limit_hazard_detections   카테고리당 최대 N개 (--max-detections-per-category)
  ├─ (옵션) YOLO 차량 억제      --use-yolo: 차량 box 안에 든 hazard mask 제거
  ├─ TemporalConfirmation      window 내 min-hits 충족 카테고리만 confirmed
  └─ HazardTracker.update      mask IoU + centroid로 per-object track 연결, dwell-time 누적
  → serialize_results (JSONL 레코드)
```

핵심 포인트:
- **depth 필터가 on-road 판정의 본체.** 살아남은 hazard = depth로 "도로 평면에 접한" 게 확인된 것. depth 실패(OOM 등)는 abort 안 하고 해당 프레임 depth만 skip(graceful degrade).
- **tracking은 초 단위 수명** (`--track-max-age-sec` 기본 12h, unconfirmed는 300s로 빨리 retire → 메모리 bound). 야간 SAM3 flicker(40~150s 끊김)를 bridge해서 한 물리적 hazard가 id 재발급/over-count 안 되게 함.
- `change-gating` 재사용 프레임은 road/depth/YOLO 블록 건너뛰되 temporal/tracker는 계속 advance → 정적 hazard도 dwell-time 누적, drop 안 됨.

---

## 5. 동시성 모델

| 설정 | 동작 |
|------|------|
| `--camera-workers 1` (기본) | serial round-robin: 카메라들을 한 스레드가 차례로 drain |
| `--camera-workers N>1` | 카메라당 worker 스레드 1개 동시 drain |

`N>1`이면 중앙 **`GpuBatcher`**(`gpu_batcher.py`)가 여러 카메라의 same-prompt 프레임을 한 GPU forward로 coalesce. `--gpu-batch-size`(VRAM bound, 기본 4), `--gpu-batch-wait-ms`(지연 vs batch 채움 trade-off, 기본 30ms). depth는 `_GpuLockedDepth`로 GPU lock 직렬화. `--stats-interval-sec`로 live [STATS] heartbeat(평균 batch size, forward/queue latency).

> 벤치 결과: 병목은 worker 수가 아니라 **GPU forward + CPU tail**. Thor 12-cam에서 W4→W12는 GPU duty 56%→74%, throughput +14%(0.64→0.73 clips/s)로 worker가 ceiling 아님을 확인. 실 throughput 레버 = grounding 비용(prompt 수 / clip_fps), image batching 아님.

---

## 6. 이벤트 클립 (`event_clip.py::EventRecorder`)

hazard 프레임이 들어오면 이벤트 1개 open. 각 이벤트 → `events/<event_ts>/`:
- **탐지 still** `<event_ts>.jpg` — 즉시 기록 (kill-safe).
- **±window 원본 clip** `<event_ts>.mp4` — `--event-window-sec`(기본 10 → 총 20s) 만큼 `tmp/` **원본** 프레임을 `--event-clip-fps`(기본 1, 추론 fps와 독립)로 gather. post-side footage가 `tmp/`에 도착해야 finalize → `flush_ready()`가 disk 최신 clip 기준으로 완성된 이벤트만 마감.

state machine: `pending`(이벤트 시각 리스트) + `_window_end`(연장) + `flushed`. **주의 버그 수정됨**: flush/close 시 `pending`이 비면 `_window_end`를 reset해야 지속/재발 hazard가 무음 손실 안 됨(commit `77202ff`).

---

## 7. 주요 튜너블 (CLI 발췌)

| 플래그 | 기본 | 역할 |
|--------|------|------|
| `--clip-seconds` | 3.0 | tmp/ clip 길이 |
| `--clip-fps` | 1.0 | clip 내 추출+추론 rate (Thor 0.2) |
| `--clip-batch-size` | 1 | clip GPU forward batch (OOM 시 4) |
| `--change-gating` | off | 정적 ROI grounding skip (실시간 레버) |
| `--camera-workers` | 1 | 카메라 동시 worker |
| `--gpu-batch-size` | 4 | 중앙 batcher max images/forward |
| `--event-window-sec` | 10 | 이벤트 전/후 원본 보존 초 |
| `--event-clip-fps` | 1 | 이벤트 clip fps (추론과 독립) |
| `--confidence` | 0.3 | SAM3 confidence |
| `--overlap` | 0.01 | hazard-road overlap ratio |
| `--depth-consistency-tol` | 0.15 | depth τ (contact line) |
| `--depth-backend` | hf | `hf`(Depth-Anything-V2) / `da3`(Thor 배포 metric repo) |
| `--offload-text-encoder` | off | 고정 prompt 임베딩 후 text encoder offload (−1.4GB, 무손실) |
| `--sam3-weights` | None | 로컬 sam3.pt 오프라인 로드 (HF hub 우회) |
| `--output-namespace` | "" | 출력 폴더 격리 (Thor: `grounding_watch`) |

---

## 8. 모듈 맵

| 모듈 | 책임 |
|------|------|
| `cli.py` | 인자 파싱, 진입점, 모델 로드 |
| `clip_recorder.py` | RTSP → tmp/ ffmpeg 녹화 (Live) |
| `clip_extract.py` | clip 디코드 + frame-stride 샘플링 (phase carry) |
| `clip_consumer.py` | clip 선택/drain, CameraRuntime, prefetch, consume/live 루프 |
| `processing.py` | `process_clip_frames`, `process_frame`, `finalize_frame` (필터 체인) |
| `road.py` | road ROI 탐지/캐시/주기 refresh/temporal-fill (`RoadMaskState`) |
| `hazards.py` | SAM3 hazard grounding, road-ROI 필터, dedupe, YOLO, temporal |
| `depth.py` | depth 추론(hf/DA3) + depth 일관성 필터 |
| `tracking.py` | `HazardTracker` per-object MOT (IoU+centroid, dwell) |
| `change_gate.py` | 정적 ROI 변화 게이팅 |
| `event_clip.py` | `EventRecorder` 이벤트 still + ±window 원본 clip |
| `gpu_batcher.py` | 카메라 횡단 same-prompt GPU forward coalescing |
| `video.py` | 비디오/RTSP 캡처, LatestFrameStream, multi-stream |
| `retention.py` | tmp/·processed/ rolling prune |
| `clip_paths.py` | 카메라별 폴더 레이아웃 |
