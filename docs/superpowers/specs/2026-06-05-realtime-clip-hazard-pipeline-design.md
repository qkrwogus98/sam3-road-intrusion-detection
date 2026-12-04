# 실시간 클립 기반 카메라별 위험물 파이프라인 — 설계

> 작성일 2026-06-05 · 브랜치 `fix/road-mask-union-bloat`
> 목적: 현재 "라이브 단일 프레임 샘플링" 방식의 SAM3 도로 위험물 파이프라인을,
> **카메라별 폴더 + 10초 클립 녹화 → 클립에서 프레임 추출 → SAM3+Depth 추론 →
> 위험 감지 클립의 결과 영상 생성** 흐름으로 **대체(replace)** 한다.
> 참조 레이아웃: `<output_root>/<camera_id>/{tmp,detected,depth,road_masks,...}`

---

## 0. 구현 현황 (2026-06-09 갱신)

> 본 문서 §1~§8은 2026-06-05 **초기 설계**다. 구현하면서 저장 레이아웃이 아래처럼 바뀌었으니,
> 코드의 **현재 동작은 이 절을 따른다**(§1~§8의 `frames/`·`detected/`·`videos/` 기술은 초기 설계 기준).
>
> - **`frames/` 폐지** — 클립을 메모리에서 디코딩(디스크 왕복 제거, 커밋 `a8f4a64`).
> - **`detected/` 폐지** — 프레임별 PNG 캡처 제거(커밋 `d68a7bb`).
> - **`videos/` 폐지** — 결과 오버레이 mp4를 **재인코딩하지 않는다**. 원본 클립 `tmp/<clip>.mp4`가
>   그대로 영상 아카이브(ffmpeg 스트림 카피, 재인코딩 0).
> - **`processed/<clip>/`** — 위험 감지 클립의 프레임별 오버레이(road seg + hazard mask + `track_id`)를
>   **JPEG**로 저장(`processed/<clip>/frame_NN.jpg`, quality 90). depth는 거리비교 필터에서만 쓰고
>   프레임엔 그리지 않으며 `depth/<clip>/`에 별도 PNG로 둔다.
> - **`processed/<clip>/` = "이미 추론함" 마커** — 위험 없는 클립은 빈 폴더만 남긴다. 이 폴더 존재가
>   재시작 후 재처리를 막는 durable 신호(`select_next_clip`). 프레임은 임시 `.staging_<clip>/`에 다 쓴 뒤
>   `os.replace`로 원자적 commit → 중간 실패 시 마커가 안 남아 재시도된다.
> - 결과 프레임은 hazard 클립에 한해 저장, `processed/`는 `--frames-retention`개로 롤링.

---

## 1. 배경 / 동기

현재 [cli.py](../../../scripts/task2_road_hazard_lib/cli.py) `main()` 흐름은 RTSP 스트림에서
`--process-every-seconds` 간격으로 **단일 프레임 1장**을 샘플링해 추론하고, 평면 출력
(`<id>_sam3_road_hazard_frames/`)에 오버레이 PNG를 남긴다. 원본 영상 클립은 저장하지 않는다.

요구사항은 현장 IP 카메라 연결 시:

1. **tmp/** — 실시간으로 10초 클립을 연속 생성, 오래된 클립은 삭제(디스크 무한 증가 방지).
2. **frames/** — 각 클립을 1fps로 디코딩한 **원본 캡처 프레임** 저장(depth/추론 입력용).
3. **detected/** — 위험이 감지된 샘플 프레임의 **SAM3 오버레이(road seg + bbox)** 저장. depth 오버레이는 하지 않음.
4. **depth/** — 위험 객체 ROI ∩ 도로(road)가 겹치는 프레임에 대해서만 전체 프레임 depth 추론 → depth 일관성 필터로 가짜 위험 제거 → depth 시각화 저장.
5. **road_masks/** — 현재 동작 **그대로 유지**.
6. **videos/** — 위험이 감지된 클립의 **결과 영상**(샘플 프레임에 road seg + bbox 오버레이).
7. **log/** — 이벤트 로그 파일. **언제**(캡처 시각) · **무엇**(위험 카테고리/score) · **object→id 부여**(track_id·상태) 기록.

핵심 설계 원칙: **녹화(record)와 추론(process)을 분리**한다. 녹화는 RTSP를 디스크로 복사만 하므로
실시간 보장이 쉽고, 느린 SAM3 추론(GPU)은 별도 소비자가 best-effort로 따라간다.

---

## 2. 설계 결정 (decisions)

| 결정 | 선택 | 근거 |
|---|---|---|
| 기존 모드와의 관계 | **기존 라이브 단일프레임 동작을 대체** | 사용자 확정. 단일 코드 경로 → 단순. 평면 `*_frames/` 출력 방식 제거 |
| 녹화/추론 분리 | **카메라별 녹화 스레드 + 단일 공유 SAM3 소비자(round-robin)** | 녹화 실시간 보장, GPU 1개 깔끔히 공유. 현재 단일 프로세서 구조 재사용 |
| 클립 길이 | **10초** | 사용자 확정 |
| 클립 파일명 | **캡처시각** (`YYYYMMDD_HHMMSS_mmm.mp4`) | 사용자 확정("캡처시각으로"). 사람이 읽기 쉽고 정렬 가능 |
| `tmp/` 보관 | **최근 1000개 클립 롤링** | 사용자 확정. 초과 시 가장 오래된 클립 삭제 |
| `frames/` 보관 | **최근 1000개 클립 서브폴더 롤링** (tmp와 동일) | 사용자 확정("frames도 tmp와 마찬가지로 1000개") |
| 프레임 추출/추론 빈도 | **1fps** (10초 → 10장), 설정값으로 1~2fps 조정 가능 | 사용자 확정("초당 1~2프레임", "1초에 1프레임별로 저장") |
| backlog 정책 | **카메라별 최신 미처리 클립 우선, 오래된 미처리 클립은 건너뜀** | 실시간성 우선. tmp에 1000개 남아 필요시 일괄 재처리 가능 |
| `detected/` 구조 | **클립 파일명 서브폴더** `detected/<clip>/<frame>.png` | 사용자 확정. 위험 감지된 프레임만 |
| `detected/` 오버레이 | **road seg + bbox만**, depth 오버레이 없음 | 사용자 확정 |
| `depth/` 실행 조건 | **hazard ROI ∩ road 겹치는 프레임만** depth estimation 실행 | 사용자 확정. depth는 "도로 위 객체인지" 판별 + 가짜 위험 필터 용도 |
| `depth/` 산출물 | **depth 시각화 PNG** (`depth/<clip>/<frame>.png`). `excluded_overlay.jpg` 생성 안 함 | 사용자 확정("excluded_overlay는 원래 없는 거니까 만들지 않는다") |
| `videos/` 결과 영상 | **샘플(추론) 프레임만** 모아 저fps mp4, road seg + bbox | 사용자 확정 |
| 제외 폴더 | `vehicles/`, `road_mask_history/` **만들지 않음** | 사용자 확정 |
| 카메라 폴더명 | **지금은 RTSP URL 정제명**, 추후 CSV(RTSP→카메라ID) 매핑 추가 | 사용자 확정. CSV 매핑은 후속 단계 |
| 스트림 격리 | **카메라별 `HazardTracker`·`RoadMaskState` 1개씩** | 기존 `MultiStreamContext` 패턴 미러 → 카메라 간 ID/마스크 혼선 방지 |
| 로그 | **카메라별 `log/` 폴더 + append 로그** (capped X, 영속) | 감사/추적 기록. 위험 감지·track_id 부여 시점마다 기록 |
| 로그 형식 | `log/events.log`(사람용 1줄/이벤트) + `log/detections.jsonl`(기계용, 기존 results 작성기 재사용) | "언제·무엇·object→id" 가독성 + 다운스트림 파싱 둘 다 충족 |

---

## 3. 카메라별 폴더 구조

```
<output_root>/<camera_id>/          # camera_id: RTSP URL 정제명 (추후 CSV 매핑)
├── tmp/                            # 10초 클립, 최근 1000개 롤링
│   └── 20260531_140621_967.mp4
├── frames/                         # 원본 캡처 프레임(1fps), 최근 1000 클립 롤링
│   └── 20260531_140621_967/
│       ├── frame_00.jpg
│       └── … frame_09.jpg
├── detected/                       # 위험 감지 프레임의 SAM3 오버레이(road+bbox, depth X)
│   └── 20260531_140621_967/
│       └── frame_03.png
├── depth/                          # hazard ROI ∩ road 겹치는 프레임만 depth 시각화
│   └── 20260531_140621_967/
│       └── frame_03.png
├── road_masks/                     # (그대로 유지) road mask .npz 캐시
│   └── <camera_id>.npz
├── videos/                         # 위험 감지 클립의 결과 영상(샘플 프레임, road+bbox)
│   └── 20260531_140621_967.mp4
└── log/                            # 이벤트 로그(append, 영속)
    ├── events.log                  # 사람용: 1줄/이벤트 (언제·무엇·track_id·상태)
    └── detections.jsonl            # 기계용: 기존 results 작성기 재사용(프레임별 검출/track_id/dwell)
```

보관 정책: `tmp/`·`frames/`만 1000개 캡(롤링). `detected/`·`depth/`·`videos/`는
위험이 감지될 때만 생성되므로(산악 CCTV에서 희소) 캡 없이 보존 — 분석 가치가 큰 산출물.
`road_masks/`는 카메라당 단일 `.npz`. `log/`는 append-only로 영속(캡 없음).

> ⚠️ **현재 구현은 §0 참고**: `frames/`·`detected/`·`videos/`는 폐지됐다. 위험 감지 프레임 오버레이는
> `processed/<clip>/frame_NN.jpg`로, 원본 영상은 `tmp/<clip>.mp4`로 보관한다.

**`log/events.log` 한 줄 형식**(예):

```text
2026-05-31 14:06:21.967 | clip=20260531_140621_967 frame=03 | road_rock score=0.82 bbox=[812,440,905,521] | track_id=5 NEW dwell=0.0s
```

- **언제**: 줄 맨 앞 캡처 시각(프레임 타임스탬프) + 클립/프레임 식별자
- **무엇**: 위험 카테고리 + score + bbox
- **object→id**: `track_id` + 상태(`NEW`=신규 확정 / `SEEN`=기존 ID 재관측) + `dwell`(체류시간)

---

## 4. 데이터 흐름

### 4.1 녹화 스레드 (카메라마다 1개)
- RTSP를 열고 10초 단위로 `tmp/<캡처시각>.mp4` 클립을 **연속** 기록.
- 클립 1개 완성될 때마다 `tmp/`가 1000개를 넘으면 가장 오래된 클립 삭제.
- 추론과 독립 → 추론이 밀려도 녹화는 안 끊김.

### 4.2 소비자 (단일 SAM3, 카메라 round-robin)
카메라별로 "가장 최신의 미처리 클립"을 골라 처리(오래된 미처리 건은 건너뜀):

1. **프레임 추출**: 클립을 1fps로 디코딩 → `frames/<clip>/frame_NN.jpg` (10초 → 10장). `frames/`도 1000 클립 캡.
2. **road mask**: 카메라별 캐시/주기적 갱신([road.py](../../../scripts/task2_road_hazard_lib/road.py), `road_masks/` 유지).
3. **hazard 검출**: 각 프레임에 SAM3 hazard 프롬프트 → road ROI 필터([processing.py](../../../scripts/task2_road_hazard_lib/processing.py) `filter_by_road_roi`).
4. **depth 게이트**: hazard ROI ∩ road가 겹치는 프레임에 한해 전체 프레임 depth 추론 → depth 일관성 필터로 가짜 위험 제거 → `depth/<clip>/frame_NN.png`에 depth 시각화 저장.
5. **detected 저장**: 진짜 위험이 남은 프레임 → SAM3 오버레이(road seg + bbox, depth 미표시)를 `detected/<clip>/frame_NN.png`에 저장.
6. **추적**: 카메라별 `HazardTracker.update()` ([tracking.py](../../../scripts/task2_road_hazard_lib/tracking.py))로 track_id/dwell 부여.
7. **결과 영상**: 클립에서 위험 감지 프레임이 1장 이상이면, 샘플 오버레이 프레임들을 모아 `videos/<clip>.mp4` 생성(저fps).

### 4.3 다중 카메라
`ip` 파일의 각 URL → 카메라 1대. 카메라마다 녹화 스레드 + 출력 폴더. SAM3 소비자는 단일 GPU를
카메라끼리 round-robin으로 공유(현재 `MultiStreamContext` 폴링 구조 확장).

---

## 5. 코드 변경 범위(개략)

| 영역 | 변경 |
|---|---|
| 녹화 | (신규) 카메라별 10초 클립 recorder. RTSP→mp4, 1000개 롤링 삭제 |
| 소비자 루프 | [video.py](../../../scripts/task2_road_hazard_lib/video.py)의 멀티스트림 폴링을 "최신 미처리 클립 처리"로 전환 |
| 프레임 추출 | (신규) 클립 디코딩 → `frames/<clip>/` 1fps 저장 |
| 출력 경로 | (신규) 카메라별 `tmp/frames/detected/depth/road_masks/videos` 경로 헬퍼 |
| depth 게이트 | [processing.py](../../../scripts/task2_road_hazard_lib/processing.py)/[depth.py](../../../scripts/task2_road_hazard_lib/depth.py): "hazard ROI ∩ road" 프레임에서만 depth 실행, `depth/<clip>/` 저장. `excluded_overlay` 미생성 |
| detected 저장 | 위험 프레임 오버레이를 `detected/<clip>/`로 저장(평면 `*_frames/` 제거) |
| 결과 영상 | 클립별 샘플 프레임 → `videos/<clip>.mp4` (멀티스트림에서 비디오 출력 막던 제약 제거) |
| CLI | 평면 출력/단일프레임 관련 인자 정리, 클립 길이·fps·보관개수 인자 추가 |
| road_masks | 변경 없음(유지) |

> CSV 카메라명 매핑은 **후속 단계**(인터페이스만 열어둠: `camera_id` 결정 지점 1곳).

---

## 6. 비기능 / 주의

- **디스크**: 10초 클립 ≈ 16MB × 1000 ≈ 카메라당 ~16GB, 6대면 ~96GB(대부분 `tmp/`). 보관개수로 조절.
- **실시간성**: 소비자가 모든 클립을 따라가지 못할 수 있음 → backlog는 최신 우선·건너뜀. tmp 보존분으로 사후 재처리 가능.
- **GPU**: SAM3 단일 프로세서 공유. 카메라/ fps 증가 시 처리 지연 → 건너뜀 비율 증가(품질 저하 아님).

## 7. 비목표 (out of scope)

- CSV(RTSP→카메라ID) 이름 매핑 구현(후속).
- `vehicles/`, `road_mask_history/` 산출물.
- 모든 프레임(네이티브 fps) 추론 및 원본 fps 결과 영상.
- 누락 클립 자동 일괄 재처리 스케줄러.

## 8. 성공 기준

> 아래는 초기 설계 기준. 현재 구현 기준은 §0 참고(`frames/`·`detected/`·`videos/` 폐지, 결과는 `processed/<clip>/`).

- `ip` 파일로 N대 카메라 연결 시, 카메라별 폴더에 `tmp/`(10초 클립, ≤1000)·`frames/`(1fps, ≤1000)가 실시간 생성·롤링된다.
- 위험이 감지된 클립에서 `detected/<clip>/`에 road+bbox 오버레이(깊이 미표시), `depth/<clip>/`에 (hazard∩road 프레임의) depth 시각화, `videos/<clip>.mp4` 결과 영상이 생성된다.
- 위험이 없는 클립은 `detected/depth/videos`를 만들지 않는다.
- `road_masks/` 동작은 현재와 동일.
