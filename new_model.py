import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score, roc_curve
from sklearn.preprocessing import StandardScaler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# 1. Load dataset
print("Loading dataset...")
df = pd.read_csv('processed_data.CSV')
print(f"Dataset shape: {df.shape}")
print(f"Missing values: {df.isnull().sum().sum()}")

# 2. 데이터 탐색
print("\n=== 데이터 분석 ===")
print("Class distribution:")
print(df['status'].value_counts())
print("Class proportion:")
print(df['status'].value_counts(normalize=True))

# 3. 새로운 Feature selection - 제공된 MFCC 및 음성 특징들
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

print(f"\n=== 선택된 MFCC & 음성 Features ({len(selected_features)}개) ===")
for i, feature in enumerate(selected_features, 1):
    print(f"{i:2d}. {feature}")

# 피처 존재 여부 확인
missing_features = [f for f in selected_features if f not in df.columns]
if missing_features:
    print(f"\n  다음 피처들이 데이터에 없습니다: {missing_features}")
    selected_features = [f for f in selected_features if f in df.columns]
    print(f"실제 사용 가능한 피처 수: {len(selected_features)}개")

# 선택된 features만 사용
X = df[selected_features]
y = df['status']

# 결측치 처리
print(f"\n=== 피처별 결측치 확인 ===")
missing_info = X.isnull().sum()
features_with_missing = missing_info[missing_info > 0]
if len(features_with_missing) > 0:
    print("결측치가 있는 피처들:")
    for feat, count in features_with_missing.items():
        print(f"  {feat}: {count}개 ({count/len(X)*100:.2f}%)")
    
    # 결측치를 중앙값으로 대체
    X = X.fillna(X.median())
    print("결측치를 중앙값으로 대체했습니다.")
else:
    print("모든 피처에 결측치가 없습니다.")

# 4. 데이터 분할 (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)
print(f"\nTrain set: {X_train.shape}, Test set: {X_test.shape}")
print(f"Train class distribution: {y_train.value_counts().tolist()}")
print(f"Test class distribution: {y_test.value_counts().tolist()}")

# 5. 선택된 features의 클래스별 통계 확인 (상위 10개만 표시)
print("\n=== Feature Statistics by Class (Top 10) ===")
for i, feature in enumerate(selected_features[:10]):
    try:
        mean_0 = df[df['status']==0][feature].mean()
        mean_1 = df[df['status']==1][feature].mean()
        ratio = mean_1/mean_0 if mean_0 != 0 else float('inf')
        print(f"{feature[:35]:35s}: Healthy={mean_0:.4f}, Disease={mean_1:.4f}, Ratio={ratio:.2f}")
    except:
        print(f"{feature}: 계산 오류")

# 6. 파이프라인 정의
def create_pipeline(classifier, use_smote=True):
    steps = [('scaler', StandardScaler())]
    
    # SMOTE 설정 - 더 보수적으로
    if use_smote:
        steps.append(('smote', SMOTE(random_state=42, k_neighbors=3)))
    
    steps.append(('clf', classifier))
    return ImbPipeline(steps)

# 7. 모델 정의 - 클래스 불균형 처리
rf = RandomForestClassifier(
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

xgb = XGBClassifier(
    eval_metric='logloss',
    random_state=42,
    scale_pos_weight=len(y_train[y_train==0])/len(y_train[y_train==1]),
    n_jobs=-1
)

# 8. 하이퍼파라미터 튜닝 - MFCC 특징에 맞게 조정
rf_params = {
    'clf__n_estimators': [100, 200, 300],
    'clf__max_depth': [5, 7, 10, None],
    'clf__min_samples_split': [2, 5, 10],
    'clf__min_samples_leaf': [1, 2, 4],
    'clf__max_features': ['sqrt', 'log2', None]
}

xgb_params = {
    'clf__n_estimators': [100, 200, 300],
    'clf__learning_rate': [0.05, 0.1, 0.15],
    'clf__max_depth': [4, 6, 8],
    'clf__min_child_weight': [1, 3, 5],
    'clf__subsample': [0.8, 0.9, 1.0],
    'clf__colsample_bytree': [0.8, 0.9, 1.0]
}

# 9. 교차 검증
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n=== 모델 학습 및 튜닝 ===")

# RF 튜닝
print("Random Forest 튜닝 중...")
rf_pipe = create_pipeline(rf, use_smote=True)
rf_grid = GridSearchCV(
    rf_pipe, rf_params, 
    cv=cv, 
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)
rf_grid.fit(X_train, y_train)
print(f"Best RF score: {rf_grid.best_score_:.4f}")
print(f"Best RF params: {rf_grid.best_params_}")

# XGB 튜닝
print("\nXGBoost 튜닝 중...")
xgb_pipe = create_pipeline(xgb, use_smote=True)
xgb_grid = GridSearchCV(
    xgb_pipe, xgb_params, 
    cv=cv, 
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)
xgb_grid.fit(X_train, y_train)
print(f"Best XGB score: {xgb_grid.best_score_:.4f}")
print(f"Best XGB params: {xgb_grid.best_params_}")

# 10. 개별 모델 성능 확인
print("\n=== 개별 모델 성능 ===")
rf_pred = rf_grid.predict(X_test)
rf_proba = rf_grid.predict_proba(X_test)[:, 1]
xgb_pred = xgb_grid.predict(X_test)
xgb_proba = xgb_grid.predict_proba(X_test)[:, 1]

print("Random Forest:")
print(f"Accuracy: {accuracy_score(y_test, rf_pred):.4f}")
print(f"AUC: {roc_auc_score(y_test, rf_proba):.4f}")

print("\nXGBoost:")
print(f"Accuracy: {accuracy_score(y_test, xgb_pred):.4f}")
print(f"AUC: {roc_auc_score(y_test, xgb_proba):.4f}")

# 11. 앙상블 모델
print("\n=== 앙상블 모델 ===")
best_rf_clf = rf_grid.best_estimator_.named_steps['clf']
best_xgb_clf = xgb_grid.best_estimator_.named_steps['clf']

ensemble_pipeline = create_pipeline(
    VotingClassifier(
        estimators=[('rf', best_rf_clf), ('xgb', best_xgb_clf)],
        voting='soft'
    ),
    use_smote=True
)

ensemble_pipeline.fit(X_train, y_train)

# 12. 최종 예측 및 평가
y_pred_ensemble = ensemble_pipeline.predict(X_test)
y_pred_proba = ensemble_pipeline.predict_proba(X_test)[:, 1]

print("\n=== 최종 성능 평가 ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred_ensemble):.4f}")
print(f"AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_ensemble))
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred_ensemble)
print(cm)

# 13. 예측 확률 분포 확인
print("\n=== 예측 확률 분포 분석 ===")
proba_0 = y_pred_proba[y_test == 0]  # 실제 건강한 사람들
proba_1 = y_pred_proba[y_test == 1]  # 실제 질병 환자들

print(f"건강한 사람들의 예측 확률 평균: {proba_0.mean():.4f} ± {proba_0.std():.4f}")
print(f"질병 환자들의 예측 확률 평균: {proba_1.mean():.4f} ± {proba_1.std():.4f}")
print(f"전체 예측 확률 범위: {y_pred_proba.min():.4f} ~ {y_pred_proba.max():.4f}")
print(f"예측 확률 표준편차: {y_pred_proba.std():.4f}")

# 14. Feature importance 분석
print("\n=== MFCC Feature Importance 분석 ===")
rf_importance = best_rf_clf.feature_importances_
importance_df = pd.DataFrame({
    'feature': selected_features,
    'importance': rf_importance
}).sort_values('importance', ascending=False)

print("MFCC Feature Importance 순위 (Top 15):")
for i, (_, row) in enumerate(importance_df.head(15).iterrows(), 1):
    print(f"{i:2d}. {row['feature'][:40]:40s}: {row['importance']:.4f}")

# 15. 상세한 시각화
plt.figure(figsize=(20, 15))

# 1. 예측 확률 분포
plt.subplot(3, 3, 1)
plt.hist(proba_0, alpha=0.7, label='Healthy (actual)', bins=15, color='lightblue')
plt.hist(proba_1, alpha=0.7, label='Disease (actual)', bins=15, color='orange')
plt.xlabel('Predicted Probability of Disease')
plt.ylabel('Count')
plt.title('Distribution of Predicted Probabilities')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Feature importance (Top 12)
plt.subplot(3, 3, 2)
top_features = importance_df.head(12)
bars = plt.barh(range(len(top_features)), top_features['importance'])
feature_names = [f[:25] + '...' if len(f) > 25 else f for f in top_features['feature']]
plt.yticks(range(len(top_features)), feature_names)
plt.xlabel('Importance')
plt.title('Top 12 MFCC Feature Importances')
plt.gca().invert_yaxis()
for i, bar in enumerate(bars):
    width = bar.get_width()
    plt.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
             f'{width:.3f}', ha='left', va='center', fontsize=8)

# 3. 혼동 행렬 시각화
plt.subplot(3, 3, 3)
im = plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar(im)
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
# 숫자 표시
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i, j]), ha='center', va='center', 
                color='white' if cm[i, j] > cm.max()/2 else 'black', fontsize=14)

# 4. ROC 곡선
plt.subplot(3, 3, 4)
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
auc_score = roc_auc_score(y_test, y_pred_proba)
plt.plot(fpr, tpr, linewidth=2, label=f'AUC = {auc_score:.3f}')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.7, linewidth=1)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid(True, alpha=0.3)

# 5. 클래스별 feature 분포 (상위 6개 features)
plt.subplot(3, 3, 5)
top_6_features = importance_df.head(6)['feature'].tolist()
x_pos = np.arange(len(top_6_features))
means_0 = [df[df['status']==0][f].mean() for f in top_6_features]
means_1 = [df[df['status']==1][f].mean() for f in top_6_features]
stds_0 = [df[df['status']==0][f].std() for f in top_6_features]
stds_1 = [df[df['status']==1][f].std() for f in top_6_features]

width = 0.35
plt.bar(x_pos - width/2, means_0, width, yerr=stds_0, label='Healthy', alpha=0.8)
plt.bar(x_pos + width/2, means_1, width, yerr=stds_1, label='Disease', alpha=0.8)
plt.xlabel('Features')
plt.ylabel('Feature Value')
plt.title('Top 6 Features: Mean ± Std by Class')
feature_labels = [f[:15] + '...' if len(f) > 15 else f for f in top_6_features]
plt.xticks(x_pos, feature_labels, rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)

# 6. 예측 확률 vs 실제 라벨 scatter plot
plt.subplot(3, 3, 6)
healthy_idx = y_test == 0
disease_idx = y_test == 1
plt.scatter(range(sum(healthy_idx)), y_pred_proba[healthy_idx], 
           alpha=0.7, c='lightblue', label='Healthy (actual)', s=30)
plt.scatter(range(sum(disease_idx)), y_pred_proba[disease_idx], 
           alpha=0.7, c='orange', label='Disease (actual)', s=30)
plt.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Decision Threshold')
plt.xlabel('Sample Index')
plt.ylabel('Predicted Probability')
plt.title('Predicted Probabilities by Actual Class')
plt.legend()
plt.grid(True, alpha=0.3)

# 7. MFCC 피처 타입별 중요도 분석
plt.subplot(3, 3, 7)
mfcc_types = {}
for feature, importance in zip(selected_features, rf_importance):
    if 'mfcc_sma_de' in feature:
        feature_type = 'MFCC_Delta'
    elif 'mfcc_sma[' in feature:
        feature_type = 'MFCC_Static'
    elif 'lspFreq' in feature:
        feature_type = 'LSP_Freq'
    elif 'pcm_loudness' in feature:
        feature_type = 'Loudness'
    elif 'voiceProb' in feature:
        feature_type = 'Voice_Prob'
    else:
        feature_type = 'Other'
    
    if feature_type not in mfcc_types:
        mfcc_types[feature_type] = []
    mfcc_types[feature_type].append(importance)

# 피처 타입별 평균 중요도 계산
type_importance = {k: np.mean(v) for k, v in mfcc_types.items()}
types = list(type_importance.keys())
importances = list(type_importance.values())

plt.bar(types, importances, color=['skyblue', 'lightcoral', 'lightgreen', 'gold', 'plum', 'orange'])
plt.xlabel('Feature Type')
plt.ylabel('Average Importance')
plt.title('Average Importance by Feature Type')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# 8. 모델 성능 비교
plt.subplot(3, 3, 8)
models = ['Random Forest', 'XGBoost', 'Ensemble']
accuracies = [accuracy_score(y_test, rf_pred), accuracy_score(y_test, xgb_pred), accuracy_score(y_test, y_pred_ensemble)]
aucs = [roc_auc_score(y_test, rf_proba), roc_auc_score(y_test, xgb_proba), roc_auc_score(y_test, y_pred_proba)]

x = np.arange(len(models))
width = 0.35
plt.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8)
plt.bar(x + width/2, aucs, width, label='AUC', alpha=0.8)
plt.xlabel('Models')
plt.ylabel('Score')
plt.title('Model Performance Comparison')
plt.xticks(x, models)
plt.legend()
plt.grid(True, alpha=0.3)

# 9. 특징 상관관계 히트맵 (상위 10개 피처)
plt.subplot(3, 3, 9)
top_10_features = importance_df.head(10)['feature'].tolist()
corr_matrix = X[top_10_features].corr()
im = plt.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
plt.colorbar(im)
short_names = [f[:10] + '...' if len(f) > 10 else f for f in top_10_features]
plt.xticks(range(len(top_10_features)), short_names, rotation=45)
plt.yticks(range(len(top_10_features)), short_names)
plt.title('Feature Correlation Matrix (Top 10)')

plt.tight_layout()
plt.show()

# 16. 모델 저장
print("\n=== 모델 저장 ===")
joblib.dump(ensemble_pipeline, 'MFCC_Custom_Model.pkl')
print("모델이 'MFCC_Custom_Model.pkl'로 저장되었습니다.")

# 17. Feature별 중요도와 통계 요약
print("\n=== MFCC Feature 분석 요약 ===")
summary_df = pd.DataFrame({
    'Feature': selected_features,
    'Importance': rf_importance,
    'Healthy_Mean': [df[df['status']==0][f].mean() for f in selected_features],
    'Disease_Mean': [df[df['status']==1][f].mean() for f in selected_features],
}).sort_values('Importance', ascending=False)

summary_df['Ratio'] = summary_df['Disease_Mean'] / summary_df['Healthy_Mean']
print("Top 15 중요 피처:")
print(summary_df.head(15).round(4))

# 18. 최종 모델 검증
print("\n=== 모델 다양성 검증 ===")
unique_predictions = len(np.unique(y_pred_proba))
print(f"Unique probability predictions: {unique_predictions}")
print(f"Prediction variance: {np.var(y_pred_proba):.6f}")

if unique_predictions > len(X_test) * 0.5 and np.var(y_pred_proba) > 0.01:
    print(" Normal prediction diversity.")
else:
    print("  Low prediction diversity - model might be overfitting.")

print(f"\n 최종 모델 성능 요약:")
print(f"- Accuracy: {accuracy_score(y_test, y_pred_ensemble):.1%}")
print(f"- AUC Score: {roc_auc_score(y_test, y_pred_proba):.3f}")
print(f"- Most Important Feature: {importance_df.iloc[0]['feature']}")
print(f"- Total MFCC Features Used: {len(selected_features)}")

# 19. 피처 타입별 통계
print(f"\n 피처 타입별 개수:")
for feature_type, features in mfcc_types.items():
    print(f"- {feature_type}: {len(features)}개 (평균 중요도: {np.mean(features):.4f})")