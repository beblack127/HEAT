# heat_dl — 생활이동 13주 예측 DL 실험

준혁의 `heat_ml`(HEAT `junhyeok` 브랜치) 위에서 돌아가는 DL 백테스트예요. 데이터, 보정, 예측 시점, 정답, WAPE 계산은 `heat_ml`을 그대로 써요. 그래서 준혁의 ML 결과와 같은 행에서 바로 비교돼요.

결과 정리: `reports/dl/REPORT_2026-11-28.md`

## 실행 (HEAT 저장소 루트에서)

`heat_ml`의 daily 보정은 `<루트>/HEAT/data/processed/nametags/01_행정동_목록.csv`를 읽어요. 그래서 처음 한 번만 `ln -s . HEAT`를 해 두면 돼요(Windows는 `mklink /D HEAT .`).

```bash
pip install torch pandas numpy scikit-learn
python -m heat_dl.run --correction daily_jan_did --out heat_dl/runs/daily_jan_did
python -m heat_dl.run --correction legacy --mask-train --out heat_dl/runs/legacy_masktrain
# 기본값: --models linear mlp gru lstm --seeds 3 --seed 42 --history 26 --max-epochs 100
```

## 실험 설정 (중간발표 세팅 고정)

- **타깃**: 20~39세, 목적 4+5+7, 도착 행정동, 주(월~일) 일평균. 426개 동, 2023-01-08 ~ 2025-12-28
- **예측**: 13주 앞. 예측 시점 4개(2024-10-27, 2025-01-26, 2025-04-27, 2025-07-27)
- **평가 정답**: 보정 전 원래 값. 지표 4개는 heat_ml v2와 같아요.
  - `mean4`: 4개 시점 평균
  - `mean2`: 2025-01-26, 2025-04-27 두 시점 평균
  - `_clean`: 2024-08~10과 2025-03~04가 섞인 주를 뺀 값
- **보정**(`--correction`)
  - `legacy`: 중간발표 방식(÷1.52)
  - `daily_jan_did`: 준혁의 동별·일별 보정. 준혁 최고 ML과 같은 보정이에요.
  - `none`: 보정 없음
  - S4는 재민 파일이 공유되면 추가할 예정이에요.
- **미래 정보 차단**: 시점 c에서는 `panel.corrected(c)`만 써요. 학습 라벨도 c 이전에 끝나는 13주만 써요.

## 모델

출력은 13주 각각의 log(y / 그 동의 최근 13주 평균)이에요. 기본값에 잔차를 더하는 구조예요.

- **기본값**: 0.5 × log(작년 같은 주 / 최근 13주 평균). "작년 같은 주"와 "최근 13주 평균"을 1:1로 섞은 값(기하평균)이에요. 출력층을 0으로 초기화해서, 학습 전에는 이 기본값과 같아요.
- **입력**
  - 최근 26주 log 비율
  - 주별 공휴일·설·추석·이상 구간 표시
  - 목표 주의 달력: 공휴일, 개학, 푸리에 6개
  - 작년 같은 주 값, 있는지 여부, 그 주의 공휴일
  - log 규모
  - 동 임베딩(8차원)
- **모델 4개**
  - `linear`: 전체 입력에 선형 head 하나
  - `mlp`: 256 × 2층, dropout 0.2
  - `gru`: GRU(64)로 과거 26주를 인코딩하고, MLP로 13주를 디코딩
  - `lstm`: GRU와 같고 인코더만 LSTM(64)
- **손실**: 원래 단위의 WAPE를 그대로 최소화해요.
- **학습**: 하이퍼파라미터는 고정했어요.
  - 조기 종료: 시점 c−26주와 c−13주의 13주 블록에서 이상 구간이 아닌 주의 WAPE를 봐요. 이 단계의 학습은 c−39주까지 원점만 써요.
  - 그 에폭 수로 전체 학습 원점에서 다시 학습해요.
  - seed 42·43·44를 평균해요.
- `--mask-train`: 이상 구간 주를 학습 손실에서도 빼요.

## 출력

- 기준선: 지난주 그대로(`naive`), 작년 같은 주(`seasonal`), 준혁의 대표 모델·최고 ML(`ref|...`)을 같은 행에 붙여요.
- `mean_wape.csv`, `outer_wape.csv`(시점·horizon별), `segment_wape.csv`(동 유형·주 유형별)
- `emerging_mean.csv`, `emerging_by_origin.csv`
  - 떠오름 상위 10% 적중(P@10)과 순위 상관을 봐요.
  - 대상은 2023년 하위 25%를 뺀 동이에요.
  - 정답 g는 다음 13주 서울 대비 비중의 log에서 1년 전 같은 13주 비중의 log를 뺀 값이에요.
- `standard_predictions.csv`: 팀 표준 형식
  - 열: `dong_code8, origin_week, target_week, model, y_hat, share_hat, is_hot, is_emerging`
  - 주 키는 일요일(`week_end`)이에요.
- `predictions_wide.csv`: 같은 행에 준혁 예측(대표 모델, 최고 ML)을 붙인 비교용 표

## 팀 공통 설정 (2026-11-30, `reports/dl/REPORT_2026-11-30.md`)

- `heat_dl/s4.py`: 재민 S4 표를 읽는 `S4Panel`(입력 = S4 `y`, 정답 = `y_raw`, 2025-08-31까지)과 재민 마스킹 채점(`Masked.truth`, 시점, blend 등 기준선)
- `--correction none --target data/processed/mobility/target_2023_2025_s4.csv`로 돌려요. S4 표에 다른 보정을 주면 오류가 나요.
- 입력 변형: (a) 원래, (b) + 기저 단계, (c) + 기저 단계 − log 규모 (`Windows(base_step=, log_scale=)`)
- `python -m heat_dl.run_common ...` → `python -m heat_dl.score_common --runs ...` → `python -m heat_dl.summarize_common --runs ...`
- 준혁 ridge 비교: `python -m heat_dl.ml_reference --out heat_dl/runs/s4_masked/ml_ref`
