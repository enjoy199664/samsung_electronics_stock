import pandas as pd

df_refer = pd.read_csv('df.csv')

def create_date_features(df: pd.DataFrame) -> pd.DataFrame:

    # df: 오늘(입력일) 원본값 1행짜리 데이터프레임
    # df_refer: 과거 누적 데이터 (df.csv)
    # df와 df_refer, 둘을 이어붙여 rolling 파생변수를 계산하고, 마지막 1행(오늘)만 반환
   
    combined = pd.concat([df_refer, df], ignore_index=True)

    combined['ma10'] = combined['ys_tdd_clsprc'].rolling(10).mean() # 전날 종가의 과거 10일 전까지의 이동 평균
    combined['disparity_10'] = combined['ys_tdd_clsprc'] / combined['ma10'] - 1 # 전날 기준 10일 이동 평균 대비 종가가 어느 정도인가?

    combined['realized_vol_10'] = combined['log_return'].rolling(10).std().shift(1)  # 전날 로그수익률을 포함한 10일간의 표준편차 (전날 기준 최근 10일간 수익률의 산포도)


    combined['turnover_ratio'] = combined['ys_acc_trdval'] / combined['ys_mktcap'] # 전날에 전날 시가총액 대비 얼마나 활발히 거래는가?

    combined['forig_cum5'] = combined['ys_forig'].rolling(10).sum() # 전날 순매수 개인 거래량 + 10일 전 까지의 거래량
    combined['insti_cum5'] = combined['ys_insti'].rolling(10).sum()
    combined['ocorp_cum5'] = combined['ys_ocorp'].rolling(10).sum()

    return combined.tail(1)


