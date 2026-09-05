from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from datetime import date as date_type
import pandas as pd
import mlflow
from feature_engineering import create_date_features

model = mlflow.pyfunc.load_model("rf_model/model")
app = FastAPI(
    title="samsung_log_return_square_prediction_model",
    description="2026-08-26의 변동성(log_return_square)을 예측."
                "입력값은 반드시 2026-08-25(직전 영업일) 기준 원본 시장 데이터여야 함."
                "이 모델은 배치 예측을 지원하지 않으며, 한 번에 하루치 입력만 처리"
                "왜 그런 구조인지에 대해 자세한 사항은 README를 참고바람.")


class Input(BaseModel):
    bas_dd: date_type = Field(..., description='입력 기준일 (익영업일의 변동성을 예측)')
    log_return: float = Field(..., description='당일 로그수익률 (파생변수 계산용, 모델 입력 피처에는 미포함)')
    ys_acc_trdval: float = Field(..., description='당일 거래대금')
    ys_mktcap: float = Field(..., description='당일 시가총액')
    ys_tdd_clsprc: float = Field(..., description='당일 종가')
    ys_ocorp: float = Field(..., description='당일 기타법인 순매수량')
    ys_forig: float = Field(..., description='당일 외국인 순매수량')
    ys_insti: float = Field(..., description='당일 기관 순매수량')


features = ['ys_acc_trdval', 'ys_tdd_clsprc',
            'ys_ocorp', 'ys_forig', 'ys_insti',
            'ocorp_cum5', 'forig_cum5', 'insti_cum5',
            'ma10', 'turnover_ratio', 'realized_vol_10', 'disparity_10']


@app.get("/")
def root():
    return {"message": "log_return_square_prediction_API_is_running"}


def preprocess_input(value: Input) -> pd.DataFrame:
    df = pd.DataFrame([value.model_dump()])
    df = create_date_features(df)
    return df[features]


@app.post("/predict")
def predict(input: Input):
    try:
        df = preprocess_input(input)
        predicted_log_return_square = model.predict(df)

        return {
            "input_date": str(input.bas_dd),
            "predicted_log_return_square": float(predicted_log_return_square[0])
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"예측 중 오류 발생: {str(e)}")