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

### `models.junhyeok_ridge` (준혁 ML, 2026-11-30 추가)

선택 규칙(`config/selection_rule.yaml`)상 **떠오름만** ridge가 blend를 대체한다(`reports/ml_common/REPORT_2026-11-30.md`). 수준 예측과 80% 범위는 baseline_v2 그대로라서 `emerging`만 넣었다. 팀 확정 전이라 기본 `emerging`은 바꾸지 않았다.

만드는 법 (`--origin`은 화면 시점 주의 월요일):

```
python -m heat_ml.common.site_ridge --origin 2025-05-26
python -m heat_ml.common.site_ridge --origin 2025-08-25
```

- 항상 `models/junhyeok_ridge_<시점>.json`(`meta` + `dongs[code]`)을 만든다.
- `dongs.json`의 `meta.origin_week`가 같은 시점이면 `dongs.json`, `index.json`, `sample_*.json`에도 덧붙인다. 재민 스크립트로 화면 파일을 다시 만든 뒤 다시 돌리면 된다.
- 지금 화면 파일은 2025-08-25 시점이다. 2025-05-26 화면 파일이 만들어지면 같은 명령으로 덧붙는다. 그전에는 `models/junhyeok_ridge_2025-05-26.json`을 쓴다.
- 백테스트 시점(예: 2025-05-26)은 채점에 쓰는 주(1년 전 주가 이상 구간이 아닌 주)로만 점수를 낸다. 그래서 `meta.scored_weeks`가 13주보다 짧다. 2025-05-26은 2025-06-02 ~ 07-21의 8주다.
- 백테스트 시점에는 `actual`(실제 비중 변화, 실제 순위, 실제 상위 10% 여부)과 `meta.actual_at_this_origin`(이 시점의 P@10·Spearman, ridge와 blend)이 들어간다. 화면의 "예측 vs 실제"에 쓴다.
- 떠오를 확률은 그 시점 전에 13주가 끝난 마스킹 시점만으로 센다(2025-05-26은 23개 시점).

| 위치 | 필드 | 뜻 |
|---|---|---|
| `meta.models.junhyeok_ridge` | `emerging_probability_by_rank_13w` | ridge 순위 구간별 떠오를 확률. 화면 시점 전에 13주가 끝난 마스킹 시점에서 셈(집계 이동 동 제외) |
| | `model`, `selection_check`, `status` | 모델식, 규칙 확인 결과, 확정 여부 |
| `dongs[code].models.junhyeok_ridge.emerging` | `score`, `rank`, `of`, `rank_group`, `probability`, `band` | 기본 `emerging`과 같은 뜻. 순위를 매기는 동도 같다 |
| | `rank_change_vs_blend` | blend 순위 − ridge 순위. 양수면 ridge에서 더 높음 |
| | `parts.ridge_half`, `parts.last_year_aligned_half` | 점수를 ridge 몫과 "명절·수준 맞춘 작년 같은 주" 몫으로 나눈 값(v2_final은 둘의 평균) |
| `index.json` `dongs[].models.junhyeok_ridge` | `emerging_band`, `emerging_probability`, `emerging_rank` | 지도용 |

- 점수 = 예측 13주의 서울 비중(log) − 1년 전 같은 주의 비중(log, S4 보정값).
- 용신동(11230536)은 재민 424개 동 집합(백테스트 기준)에 없어 ridge 순위에서 빠졌다(`null`).

## 아직 남은 것

1. **팀 결정:** 예측 시점(2025-08 자료인지 2025-12 자료인지), 대표 모델, 2026 표시 여부
2. ~~명절 맞춤이 기준선에 아직 없다~~ → baseline_v2에서 넣었다(`reports/holiday/REPORT_baseline_aligned_2026-11-29.md`). 80% 범위는 v2 오차로 다시 만들었지만, 포함률은 v1(t-52)으로만 확인했다.
3. **작년 하루 피크가 작년 같은 주 값에 섞여 그대로 예측에 들어간다.** 예: 여의동은 2024-10-05 불꽃축제 주의 값이 큰데, 그 값이 올해 같은 주 예측에 들어간다. 일회성 행사를 빼고 예측할지 정해야 한다.
4. `event` 이름은 사람이 확인해서 채워야 한다. 미래 공연·행사 일정(KOPIS, 서울시 문화행사)은 아직 연결하지 않았다.
5. 신뢰도 경고는 3등분이라 늘 동의 3분의 1(142개)이 경고를 받는다. 경고 동이 너무 많으면 기준을 "과거 WAPE 상위 15%"처럼 바꿀 수 있다.
6. 동 경계 지도(GeoJSON)는 기존 `maps/HEAT_system.html`에 있는 것을 쓰는 것으로 가정했다. 아직 확인하지 않았다.
