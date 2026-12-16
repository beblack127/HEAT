# HEAT 최종 모델

2026년 최종 선정 모델인 `ridge v2_final`(떠오름)과 `v2_ly+gate`(방문 수준)를 실행하는 로컬 패키지입니다. 기준 소스는 `HEAT_common` 커밋 `92dea5f66876cfc8fe95874c45a9c3c38266776f`입니다.

| 위치 | 내용 |
|---|---|
| `heat_pipeline/preprocess.py` | 기존 주간 CSV 검증 또는 월별 생활이동 ZIP을 주간 자료로 집계 |
| `heat_pipeline/train.py` | Ridge 학습과 방문 수준 보정. 예측 시점별 모델 파일 저장 |
| `heat_pipeline/predict.py` | 모델 파일을 읽어 각 모델의 13주 예측과 실행 기록 저장 |
| `heat_pipeline/models/` | Ridge와 방문 수준 모델 로직 |
| `heat_pipeline/_engine/` | 원래 주간 패널, 특성 생성, 공휴일 정렬, 공개 시차 구현에서 가져온 Python 코드 |
| `config/` | 2026 시험과 최신 13주 예측 설정 |
| `inputs/` | 2026 시험과 최신 예측에 사용하는 주간 입력표와 보조자료 |
| `experiments/` | 개발 실험 요약, 2026년 평가표, 동별 오류 사례 |
| `maps/` | 다음 13주 예측을 보여 주는 지도 화면 |

모델을 선정한 과정과 평가 근거는 [실험 및 최종 평가](experiments/README.md)에 정리했습니다.

## 입력 준비

기본 입력은 이 패키지의 `inputs/`에 포함됩니다. `submit` 브랜치에서 `HEAT_final/` 폴더 전체를 받으면 아래 명령으로 실행할 수 있습니다. 입력을 교체할 때는 `--input`을 사용하세요. 저장소의 보조자료와 별도 주간 입력표를 다시 모으려면 `prepare-inputs.ps1 -MobilityDirectory <주간 입력표 폴더>`를 사용할 수 있습니다.

## 실행

PowerShell에서 이 폴더를 열고 Python 3.12 환경을 준비합니다.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
```

### 최신 13주 예측

기준일은 2026-11-29, 대상 주차는 2026-12-06~2027-02-28입니다.

```powershell
& $python -m heat_pipeline.preprocess --config config/next13.yaml
& $python -m heat_pipeline.train --config config/next13.yaml --output outputs/live/models
& $python -m heat_pipeline.predict --models outputs/live/models --output outputs/live/forecasts
```

### 2026 시험 예측

시험 설정은 자료 공개 시차를 적용합니다. 아래 명령은 2026-07-26 한 시점의 예측을 생성합니다. 전체 30개 시점을 실행하려면 `--origin` 옵션을 생략합니다.

```powershell
& $python -m heat_pipeline.preprocess --config config/test_2026.yaml
& $python -m heat_pipeline.train --config config/test_2026.yaml --origin 2026-07-26 --output outputs/test/models
& $python -m heat_pipeline.predict --models outputs/test/models --output outputs/test/forecasts
```

학습 단계는 기본적으로 Ridge의 alpha를 검증 구간에서 다시 고릅니다. 기존 선정값으로 재실행하려면 `--alpha 1000`(최신 예측) 또는 `--alpha 100`(2026-07-26 시험 시점)을 지정합니다. 모델 파일은 이 패키지에서 직접 생성한 `.joblib` 파일을 사용합니다.

### 월별 원본으로 주간 입력 재생성

```powershell
& $python -m heat_pipeline.preprocess --config config/test_2026.yaml --zips C:/path/to/mobility-zips --output outputs/target_2023_2026_s4.csv
```

2026 시험은 `inputs/reference/target_2023_2025_s4.csv` 뒤에 2026년 관측치를 붙입니다. 최신 예측은 시험용 주간 표를 바탕으로 2026년 11월까지 붙입니다. 새 표를 학습에 사용하려면 `train`에 `--input <CSV 경로>`를 지정합니다. 월별 원본 ZIP은 별도 입력입니다.

## 예측 지도

`maps/HEAT_hotplace.html`을 웹 브라우저로 엽니다. 2026-11-30~2027-02-28의 동별 방문 예측과 떠오를 동을 지도, 순위 목록, 그래프로 볼 수 있습니다. 같은 화면을 <https://beblack127.github.io/HEAT/>에서도 볼 수 있습니다. 이 파일은 완성된 화면이며, 위 예측 명령을 실행해도 자동으로 갱신되지 않습니다.

## 보조자료

프로필의 `reference_dir` 기본값은 `inputs/reference/`입니다. 공개 시차 달력, 주간 지하철 자료, 집계 이동 목록, 공통 평가 동 표, 원천 변경 진단, 동 유형 표, 원본 집계용 행정동 코드와 S4 시작표를 이곳에 보관했습니다. 상대 경로는 이 패키지 루트를 기준으로 해석합니다.

동 유형 표와 `config/type_routing_assignment.yaml`은 기존 도전자 비교 규칙을 확인할 때 참고할 수 있습니다. 이 패키지의 실행 대상은 최종 선정된 두 모델입니다.

## 자료 출처

- 생활이동: [서울시 수도권 생활이동, OA-22298](https://data.seoul.go.kr/dataList/OA-22298/F/1/datasetView.do)
- 지하철: [서울시 지하철호선별 역별 승하차 인원 정보, OA-12914](https://data.seoul.go.kr/dataList/OA-12914/S/1/datasetView.do)
- 음식점(지도): 서울 열린데이터광장 일반음식점(OA-23056), 휴게음식점(OA-16095) 인허가
- 공연 정보(지도): KOPIS 공연예술통합전산망(www.kopis.or.kr)
- 검색 관심도(지도): 네이버 데이터랩
- 지도 경계: 행정동 경계 vuski/admdongkor, 한강 © OpenStreetMap

## 확인한 결과

- 2026년 11월 주간 표를 월별 원본 ZIP에서 다시 집계해 보관된 표 86,904행과 대조했습니다.
- 2026-11-29 최신 예측에서 Ridge의 alpha를 다시 선택한 결과는 1000이었습니다. 2026-07-26 시험 시점은 기존 선정값 100으로 실행했습니다.
- 두 시점의 방문 수준 예측은 기존 저장본과 일치했습니다. Ridge 예측도 같은 환경에서 실행한 기준 커밋 코드와 일치했습니다. 기존 Ridge CSV와 비교한 최대 상대 차이는 시험 시점 약 0.063%, 최신 예측 약 0.014%였습니다.
- 2026-07-26 시험 시점의 P@10은 75.0%, 방문 수준 13주 오차 중앙값은 4.62%로 기존 점수와 일치했습니다. Spearman은 약 0.70530으로 기존 0.70544와 소폭 차이가 있었습니다. 30개 시험 시점 전체는 이번 확인 범위에 포함되지 않았습니다.
