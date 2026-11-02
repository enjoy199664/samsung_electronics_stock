# Samsung Stock Volatility Prediction

전날 대비 오늘 종가의 순수 변동량(로그 수익률 제곱)은 변동 군집성이 존재한다고 가정했을 때 다음 날의 변동량 예측이 가능하다. API로 가져온 삼성전자 주식 데이터로 주가 변동성 예측 ML 모델을 구현한다.

(+ **웹크롤링한 뉴스 기사를 언어모델로 학습시켜 추출한 감성 점수는 로그 수익률 제곱에 영향을 주는가?**)
(+ **GARCH 변동성 예측 모델의 예측값을 ML모델 변수로 사용하면 성능 향상에 기여하는가?**)

> 세부 EDA 과정, 이상치 탐지 결과, 파생변수 비교 실험, 도커 API 구조 상세 내용은 [docs/DETAILED_ANALYSIS.md](docs/DETAILED_ANALYSIS.md) 참고

---
## FastAPI 체험 가능 (무료 서버라 첫 접속 시 1분 정도 걸릴 수 있음)
- 링크: [API 직접 테스트 해보기](https://samsung-electronics-stock.onrender.com/docs) 
- 입력변수는 브라우저 창 맨 아래에 'Input'을 참고 바랍니다. 
- 데이터 변수 뜻은  docs의 input 부분과 README에 '주요변수' 섹션에 적혀 있습니다. 

- **구조적 한계**: 
FastAPI `/predict` 엔드포인트에서 MLflow로 관리한 Random Forest 모델을 로드해 예측합니다. 사용자가 하루치 원본 데이터를 입력하면 누적 데이터(`df.csv`)와 이어붙여 이동평균·누적합 등 파생변수를 재계산합니다. 현재 예측 구조가 자동화 파이프라인을 통해 데이터가 특정 공간에 누적되고 그걸 모델이 예측하는 형태가 아니고, 도커 폴더에 담긴 df.csv (횡단면) 데이터로부터 파생변수를 계산하는 나머지, 필연적으로 발생하는 문제가 몇가지 있습니다. 

1. **배치 예측 불가** — 파생변수가 과거 10일치 누적 데이터가 필요한 시계열 구조라 한 번에 하루치만 예측 가능. 
2. **도커 폴더에 저장된 `df.csv`가 정기 갱신되어야 다음날 예측 가능** — 이 API는 항상 "`df.csv`의 마지막 날짜 + 1영업일"만 예측하며, 최신 상태 유지는 API 책임 범위 밖
3. **(제일 큰 문제점) 변수 입력 날짜 기준 제약** — 입력하는 기준일(`bas_dd`)은 `df.csv`의 마지막 날짜와 일치해야 함. 즉 **예측 변수들은 무조건 2026-08-26을 기준으로 집어넣어야지 제대로된 예측이 가능하며, 26일 이후 예측은 데이터가 도커가 참고하는 데이터가 횡단면인 관계로 불가능**

## 핵심 결과

| 모델 | RMSE |
|---|---|
| XGBoost | 0.0015310 |
| SVR | 0.0031247 |
| Ridge | 0.0015437 |
| **Random Forest (채택)** | **0.0014869** |
| LSTM (Chronos) | 평균 0.0046 |

- **타깃을 제외한 대부분의 변수값은 당일 날짜의 값에 해당 되나, 타깃은 다음날 값을 사용** 따라서 한 행의 형태가 독립변수 (당일값) / 타깃변수 (다음 날 값)인 형태가 됨. 오늘날 변수로 다음날의 변동률을 예측하는 형태로 모델이 학습 됨.
- **뉴스 감성점수는 로그수익률(제곱)에 유의미한 영향을 주지 못함** — 상관관계 매우 낮음(-0.07~0.02), 그레인저 인과성 검정도 5일 시차까지 전부 비유의(p-value 0.33~0.70)
- **GARCH 예측 변동성을 변수로 추가해도 충분한 성능 향상 없음** — test 구간이 train 구간과 다른 변동성 국면이었고, 롤링 방식 GARCH 학습 과정에서 일부(약 6%) 발산성 극단치가 원인으로 추정됨. GARCH 모델 예측값은 ARIMA 모델처럼 단기적인 예측력을 가지는 경향이 있으므로, 예측값을 모델 변수로 넣는 것 자체가 어울리지 않을 수 있음. 
- **변수를 많이 넣는 것 자체가 성능 향상으로 이어지지 않음** — 다중공선성이 낮은 변수 위주로 선별하고 일부 파생변수만 추가하는 편이 비슷하거나 더 나은 성능
- **ML 모델과 딥러닝 LSTM(Chronos)은 RMSE가 큰 차이 없이 비슷했음** (ML이 미세하게 우위)
- 최종 채택 Random Forest도 **naive baseline 대비 개선 폭은 약 0.0001 수준**에 그침 — 유동성이 높은 대형주일수록 일별 변동성 예측이 어렵다는 점과 맥락이 닿음

## 데이터 출처

- [KRX 정보데이터시스템](https://data-dbg.krx.co.kr/) — 종가 등 타깃 계산 변수, 순매수 거래량 관련 변수 (기간: 2020-01 ~ 2026-08)
- [토요경제](https://www.sateconomy.co.kr/news/view/) — 삼성 관련 뉴스 기사 (웹크롤링, 감성분석용)

### 주요 변수 (파생변수 제외)

| 변수명 | 설명 |
|---|---|
| TDD_OPNPRC/HGPRC/LWPRC/CLSPRC | 시가/고가/저가/종가 |
| ACC_TRDVAL | 그날 거래된 거래금 총합 |
| MKTCAP | 시가총액 |
| LIST_SHRS | 유통 총 주식 수 |
| 개인/기관/기타법인/외국인 순매수 거래량 | 모델링 시 각각 ys_indv, ys_insti, ys_ocorp, ys_forig로 명명 |

CMPPREVDD_PRC(절대 변화량), FLUC_RT(산술수익률)는 로그 수익률로 대체.

## 비교 모델

- **GARCH**: 로그수익률의 변동성 클러스터링 가정 기반 변동성 예측 모델
- **LSTM 계열**: Amazon Chronos (타깃의 과거 패턴으로 미래 패턴 예측)
- **머신러닝**: Ridge, SVR, XGBoost, Random Forest
- **감성분석 전용**: BERT `snunlp/KR-FinBert-SC` (한국어 특화, Hugging Face)

## 핵심 개념

- **그레인저 인과성 검정**: 한 시계열의 과거 값이 다른 시계열의 미래 값 예측에 통계적으로 도움이 되는지 확인하는 검정 (정상성 가정 필요). 인과검정이라고 해서 실제 인과검정이 아닌, 단지 변수의 예측력 향상 기여에 유효한지만 봄. 
- **로그 수익률 / 제곱**: 전날 대비 오늘 종가의 로그 변화율 / 그 제곱(순수 변동량)

## 이상치 탐지 방식

Isolation Forest, DBSCAN, Autoencoder를 각각 적용해 이상치 판단 결과를 1로 라벨링하고 합산(outlier_score). 점수가 2 이상인 데이터만 분류 및 AI 분석 해석 요청.

## 분석 흐름

1. **데이터 수집**: KRX API로 종가 등 타깃 계산에 필요한 데이터를, CSV로 순매수 거래량 관련 변수를, 웹크롤링으로 토요경제 삼성 관련 뉴스 기사를 각각 수집
2. **감성점수-변동성 관계 분석**: 뉴스 기사에 BERT 감성분석 모델을 적용해 감성점수를 산출하고, 로그수익률(제곱)과의 상관관계 및 그레인저 인과성 검증 → 유의미한 관계 없음을 확인
3. **EDA**: 정상성, 자기상관, 선형관계, 다중공선성을 확인하고, 이상치 탐지(Isolation Forest, DBSCAN, AutoEncoder)로 데이터 특이 구간을 식별
4. **파생변수 생성 및 효과 검증**: GARCH 예측 변동성, 이동평균, 이격도, 누적 순매수 거래량 등 파생변수를 만들고, 변수 조합별 성능을 비교해 최종 투입 변수 선별
5. **모델 튜닝 및 비교**: SVR, Ridge, XGBoost, Random Forest를 Optuna로 튜닝하고 RMSE로 비교, GARCH 단독 모델 및 LSTM 계열(Chronos)과도 성능 비교
6. **최종 모델 선정 및 API 배포**: 가장 성능이 좋았던 Random Forest 모델을 MLflow로 관리하고, FastAPI + Docker로 예측 API 구축

## 최종 모델 투입 변수

`ys_acc_trdval`, `ys_tdd_clsprc`, `outlier_score`, `ys_ocorp`, `ys_forig`, `ys_insti`, `ocorp_cum5`, `forig_cum5`, `insti_cum5`, `ma10`, `turnover_ratio`, `disparity_10`, `realized_vol_10`

(TimeSeriesSplit(n_splits=5)으로 학습, 트리 모델에는 early_stopping 적용)


## 결론

이번 프로젝트의 피처(거래대금·순매수 거래량·GARCH 예측값·뉴스 감성점수 등)만으로는 test 데이터 기간의 삼성전자 일별 변동성을 강하게 설명하기 어려웠습니다. 최종 채택한 Random Forest도 naive baseline 대비 개선 폭이 약 0.0001 수준에 그쳤으며, 이는 유동성이 높은 대형주일수록 일별 변동성 예측이 근본적으로 어렵다는 점과 맥락이 닿아 있습니다. 다만 이 과정에서 (1) 뉴스 감성점수가 실제로는 유의미한 신호가 아니라는 것, (2) GARCH 예측값 추가가 항상 도움이 되는 건 아니라는 것, (3) 변수를 무작정 늘리는 것보다 다중공선성을 통제한 선별이 더 효율적이라는 것을 실증적으로 확인한 점이 이 프로젝트의 실질적 성과입니다.

## Docker로 실행하기

```bash
cd Docker
docker build -t samsung-volatility .
docker run -p 8000:8000 samsung-volatility
```

## 프로젝트 구조

```
samsung-stock-volatility/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   └── DETAILED_ANALYSIS.md      # 상세 EDA, 이상치 분석, 파생변수 실험, API 구조
├── notebooks/
└── Docker/
    ├── app.py
    ├── Dockerfile
    ├── feature_engineering.py
    ├── df.csv                     # FeatureStore용 누적 원본 데이터
    └── (MLflow 모델 아티팩트)
```
