import os
import glob
import math
import parselmouth
import pandas as pd
import numpy as np

def extract_nhr_only(file_path):
    try:
        snd = parselmouth.Sound(file_path)
        harmonicity = snd.to_harmonicity_cc()
        hnr = parselmouth.praat.call(harmonicity, "Get mean", 0, 0)
        if not math.isnan(hnr) and hnr > -50:
            nhr = 10 ** (-hnr / 10)
        else:
            nhr = np.nan
        return {"NHR": nhr}
    except Exception as e:
        print(f"[ERROR] Failed to extract NHR from {file_path}: {e}")
        return None

def main(wav_folder, output_csv):
    files = glob.glob(os.path.join(wav_folder, "*.wav"))
    all_features = []

    for file in files:
        print(f"[INFO] Processing {file}")
        
        nhr_feature = extract_nhr_only(file)

        if nhr_feature is not None:
            combined = nhr_feature
            combined["file_name"] = os.path.basename(file)
            all_features.append(combined)
        else:
            print(f"[WARN] Failed to extract NHR for {file}")

    if all_features:
        df = pd.DataFrame(all_features)
        df.to_csv(output_csv, index=False)
        print(f"[INFO] NHR features saved to {output_csv}")
    else:
        print("[FAILURE] No NHR features extracted.")

if __name__ == "__main__":
    folder_path = r"C:\Users\User\Desktop\Fantastic 4\tr7"
  # wav 파일 있는 경로
    output_csv = "nhr_features_normal.csv"
    main(folder_path, output_csv)
