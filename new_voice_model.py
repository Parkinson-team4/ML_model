import pandas as pd
import joblib
from top_30_feature import extract_selected_features

# 오디오 파일 경로
file_path = "normal35.wav"

# 사용할 피처 목록
selected_features = [
    "mfcc_sma_de[4]_stddev", "mfcc_sma_de[4]_linregerrA", "mfcc_sma_de[4]_linregerrQ",
    "lspFreq_sma_de[3]_maxPos", "mfcc_sma[1]_linregerrA", "mfcc_sma_de[4]_quartile1",
    "mfcc_sma_de[4]_iqr1-2", "mfcc_sma_de[4]_iqr1-3", "pcm_loudness_sma_quartile1",
    "mfcc_sma[1]_stddev", "lspFreq_sma_de[1]_maxPos", "mfcc_sma[1]_iqr1-3",
    "mfcc_sma_de[3]_minPos", "pcm_loudness_sma_de_iqr1-3", "pcm_loudness_sma_de_minPos",
    "mfcc_sma_de[3]_maxPos", "voiceProb_sma_de_kurtosis", "mfcc_sma_de[4]_range",
    "mfcc_sma[1]_linregerrQ", "mfcc_sma[1]_range", "lspFreq_sma_de[5]_maxPos",
    "lspFreq_sma[3]_maxPos", "mfcc_sma_de[4]_iqr2-3", "mfcc_sma[3]_minPos",
    "mfcc_sma_de[4]_quartile3", "pcm_loudness_sma_de_linregerrA", "lspFreq_sma_de[7]_maxPos",
    "mfcc_sma_de[4]_min", "mfcc_sma[6]_min", "mfcc_sma[4]_minPos"
]

# 1. 피처 추출
features = extract_selected_features(file_path, selected_features)

# 2. 예측
if features:
    df = pd.DataFrame([features])
    df.fillna(0, inplace=True)

    model = joblib.load("MFCC_Custom_Model.pkl")
    prediction = model.predict(df)[0]

    label = "healthy" if prediction == 0 else "Parkinson"
    print(f"result: {label}")

    # 확률까지 출력 (선택)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(df)[0]
        print(f"  healthy % : {prob[0]:.2f}, parkinson%: {prob[1]:.2f}")
else:
    print("[ERROR] failed to extract features from the audio file.")
