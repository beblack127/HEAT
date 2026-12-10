# 동 화면용 JSON 형식 (초안 0.1, 2026-11-29)

최종 HTML에서 동을 클릭했을 때 보여 줄 값을 담는 파일이다. **예측 시점과 모델은 팀이 정해야 한다.** 지금 파일은 다음 조건으로 만든 초안이다.
- 예측 시점: 2025-08-25 주 (깨끗한 자료의 마지막 주)
- 모델: 기준선 baseline_v2 (동별 w + 설·추석 맞춤)
- 예측 기간: 2025-09-01 ~ 2025-11-24 주

만드는 법:

```
python src/site_prep/make_dong_json.py <codex_root> data/processed/site
```

## 파일

| 파일 | 내용 | 크기 |
|---|---|---|
| `index.json` | 지도용. 동마다 한 줄 (예측 평균, 떠오름 정도, 경고) | 약 74KB |
| `dongs.json` | 동마다 전체 기록 (이력, 예측, 범위, 설명 조각, 일정) | 약 1.3MB |
| `sample_<code>.json` | 성수2가3동, 서교동, 여의동 예시. 이력은 마지막 4주만 넣음 | - |

## 공통 `meta`

| 필드 | 뜻 |
|---|---|
| `schema_version` | 형식 버전 |
| `origin_week`, `data_end` | 예측 시점의 주(월요일)와 자료 마지막 날 |
| `forecast_weeks` | 예측하는 13개 주 (월요일 날짜) |
| `unit` | 숫자의 뜻. 20~39세, 목적 4+5+7, 하루 평균 도착. 동 전체 인구가 아님 |
| `model`, `range` | 예측식과 범위를 만든 법 |
| `emerging_probability_by_rank_13w` | 순위 구간별 떠오를 확률 (`reports/site_prep`) |
| `reliability_cut_points_wape` | 신뢰도 표시의 경계 |
| `notes` | 아직 정해지지 않았거나 빠진 것 |

## `dongs.json` → `dongs[code]`

| 필드 | 뜻 | 화면 예시 |
|---|---|---|
| `code`, `name`, `size_2023` | 동 코드(8자리), 구와 동 이름, 2023 하루 평균 | 제목 |
| `history.y` | 주별 원자료. 축은 `history_axis.weeks`, 이상 구간 주는 `history_axis.anomaly_week` | 과거 선 그래프 |
| `history.y_corrected` | S4 보정값 (이상 구간 주만 다름) | 점선 |
| `forecast.y_hat`, `lo80`, `hi80` | 13주 예측과 80% 범위 | 예측 선과 띠 |
| `forecast.parts` | 최근 13주 평균, 작년 같은 주(13개), 작년 값을 믿는 비중 `w_last_year` | "어떻게 예측했나" |
| `emerging` | 13주 떠오름. score, rank / of, rank_group, probability, band(high / middle / low), parts(최근 4주 변화, 기저 효과). 규모 하한 밖의 동은 `null` | "떠오를 확률: 높음" |
| `reliability` | 과거 수준 WAPE, label(small / middle / large), warn | "⚠ 과거 오차 큼" |
| `data_issue` | 가까운 동과 집계가 옮겨진 기록(`data/processed/transfers/transfers.csv`). 주, 상대 동, 방향(in/out), 이번 떠오름 판정 제외 여부. 없으면 `null` | "자료 집계 변경" 경고 |
| `context.holiday_weeks` | 예측 기간 안의 명절 주 | "추석 주" 표시 |
| `context.last_year_peaks` | 작년 같은 시기의 하루 피크 (날짜, 평소 대비 배수, 평소보다 많았던 도착 건수 `extra_people`). `event`: 그날 그 동의 축제·대형 공연 후보(서울시 문화행사, KOPIS; `candidate=true`) 또는 공휴일(`source=달력`), 없으면 `null` | "작년 10/5 평소의 2.4배" |

## `index.json` → `dongs[]`

code, name, y_hat_mean(13주 평균 예측), change_vs_recent(최근 13주 대비 변화율), emerging_band, emerging_probability, reliability_warn

## 다른 모델 넣는 법 (제안)

`forecast`와 같은 모양으로 `models.<이름>`을 추가한다.

```
"models": {"junhyeok_ml": {"y_hat": [...], "lo80": [...], "hi80": [...], "parts": {...}}}
```

`parts`에는 그 모델이 설명할 수 있는 값을 넣는다. 예: 피처 기여도 상위 3개. 화면은 기본으로 팀이 정한 대표 모델 하나를 보여 준다.

## 아직 남은 것

1. **팀 결정:** 예측 시점(2025-08 자료인지 2025-12 자료인지), 대표 모델, 2026 표시 여부
2. ~~명절 맞춤이 기준선에 아직 없다~~ → baseline_v2에서 넣었다(`reports/holiday/REPORT_baseline_aligned_2026-11-29.md`). 80% 범위는 v2 오차로 다시 만들었지만, 포함률은 v1(t-52)으로만 확인했다.
3. **작년 하루 피크가 작년 같은 주 값에 섞여 그대로 예측에 들어간다.** 예: 여의동은 2024-10-05 불꽃축제 주의 값이 큰데, 그 값이 올해 같은 주 예측에 들어간다. 일회성 행사를 빼고 예측할지 정해야 한다.
4. `event` 이름은 사람이 확인해서 채워야 한다. 미래 공연·행사 일정(KOPIS, 서울시 문화행사)은 아직 연결하지 않았다.
5. 신뢰도 경고는 3등분이라 늘 동의 3분의 1(142개)이 경고를 받는다. 경고 동이 너무 많으면 기준을 "과거 WAPE 상위 15%"처럼 바꿀 수 있다.
6. 동 경계 지도(GeoJSON)는 기존 `maps/HEAT_system.html`에 있는 것을 쓰는 것으로 가정했다. 아직 확인하지 않았다.

## 2026-12-03 additions (two page origins)

- Main origin is 2025-05-26 (`data/processed/site/`); the latest-tab origin 2025-08-25 is in `origin_2025-08-25/`.
  Build: `python src/site_prep/make_dong_json.py <codex_root> <out_dir> <origin>`.
- `meta.forecast_scored`: per forecast week, false when the week a year earlier is in an anomaly window (left out of the
  emerging score). `meta.has_actual`: the 13 target weeks are inside the data.
- `meta.emerging_representative`: `junhyeok_ridge` when `models/junhyeok_ridge_<origin>.json` exists (copied from
  branch junhyeok-common); `meta.models.junhyeok_ridge` is that file's meta. Per dong: `models.junhyeok_ridge.emerging`.
- `actual.y`: weekly actual values for the 13 target weeks (main origin only). `emerging.actual`: share change, rank and
  whether the dong was in the true top 10% (masked weeks, as reports/masked).
- `emerging.correction`: blend rank under the four input corrections: `robust_top` (top 10% under all four),
  `some_top`, `not_top`.
- `data_issue.level_steps`: non-seasonal level steps (data/processed/steps/steps.csv) in the weeks the emerging score
  reads; `data_issue.flag`: step or count transfer; the page keeps the rank but leaves flagged dongs out of the top-10 list.
- Fitted parts (w, range errors, reliability, rank-group rates) use only origins whose 13 target weeks ended by the origin.
