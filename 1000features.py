import opensmile
import pandas as pd
import glob

def extract_extended_features(file_path):
    """
    Extract a wide range of audio features using openSMILE.
    Uses the emobase (988 features) configuration.
    """
    try:
        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.emobase,
            feature_level=opensmile.FeatureLevel.Functionals
        )
        features_df = smile.process_file(file_path)
        features = features_df.iloc[0].to_dict()
        print(f"[INFO] Extracted {len(features)} features from {file_path}")
        return features
    except Exception as e:
        print(f"[ERROR] Failed to extract features from {file_path}: {e}")
        return {}

# WAV 파일 경로 수정 필요
file_list = glob.glob("tr7/*.wav")  # 실제 경로로 바꿔줘!

all_data = []
labels = []

for file in file_list:
    features = extract_extended_features(file)
    if features:
        all_data.append(features)
        labels.append(1 if "parkinson" in file.lower() else 0)  # 대소문자 구분 없이 체크

df = pd.DataFrame(all_data)
df["status"] = labels

# CSV 파일로 저장
output_csv_path = "opensmile_extracted_features_normal.csv"
df.to_csv(output_csv_path, index=False)
print(f"[INFO] Features saved to {output_csv_path}")
