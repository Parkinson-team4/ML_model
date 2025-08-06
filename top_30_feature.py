import opensmile
import pandas as pd

# 1개만 처리할 WAV 파일 경로
file_path = "14.wav"  # ← 여기에 사용할 오디오 파일 경로를 지정하세요

# 필요한 피처 목록
selected_features = [
    "mfcc_sma_de[4]_stddev",
    "mfcc_sma_de[4]_linregerrA", 
    "mfcc_sma_de[4]_linregerrQ",
    "lspFreq_sma_de[3]_maxPos",
    "mfcc_sma[1]_linregerrA",
    "mfcc_sma_de[4]_quartile1",
    "mfcc_sma_de[4]_iqr1-2",
    "mfcc_sma_de[4]_iqr1-3",
    "pcm_loudness_sma_quartile1",
    "mfcc_sma[1]_stddev",
    "lspFreq_sma_de[1]_maxPos",
    "mfcc_sma[1]_iqr1-3",
    "mfcc_sma_de[3]_minPos",
    "pcm_loudness_sma_de_iqr1-3",
    "pcm_loudness_sma_de_minPos",
    "mfcc_sma_de[3]_maxPos",
    "voiceProb_sma_de_kurtosis",
    "mfcc_sma_de[4]_range",
    "mfcc_sma[1]_linregerrQ",
    "mfcc_sma[1]_range",
    "lspFreq_sma_de[5]_maxPos",
    "lspFreq_sma[3]_maxPos",
    "mfcc_sma_de[4]_iqr2-3",
    "mfcc_sma[3]_minPos",
    "mfcc_sma_de[4]_quartile3",
    "pcm_loudness_sma_de_linregerrA",
    "lspFreq_sma_de[7]_maxPos",
    "mfcc_sma_de[4]_min",
    "mfcc_sma[6]_min",
    "mfcc_sma[4]_minPos"
]

def extract_selected_features(file_path, selected_features):
    """
    Extract only selected features from the audio file using openSMILE.
    """
    try:
        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.emobase,  # ComParE_2016도 가능
            feature_level=opensmile.FeatureLevel.Functionals
        )
        features_df = smile.process_file(file_path)
        all_features = features_df.iloc[0].to_dict()

        # 필요한 피처만 추출
        filtered_features = {}
        for feat in selected_features:
            filtered_features[feat] = all_features.get(feat, None)  # 없으면 None
        
        print(f"[INFO] Extracted {len(filtered_features)} selected features from {file_path}")
        return filtered_features
    except Exception as e:
        print(f"[ERROR] Failed to extract features from {file_path}: {e}")
        return {}

# 추출 실행
features = extract_selected_features(file_path, selected_features)
