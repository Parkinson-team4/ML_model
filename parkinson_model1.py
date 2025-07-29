import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, classification_report
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from imblearn.over_sampling import SMOTE

# 1. 데이터 불러오기 (헤더가 첫 줄에 있다고 가정)
df = pd.read_csv('parkinsons.data', header=0)

# 2. name 컬럼 제거 (학습에 불필요)
df = df.drop(columns=['name'])

# 3. 클래스별 샘플 수 확인 및 너무 적은 클래스 제거 (여기서는 2 미만인 클래스 삭제)
counts = df['status'].value_counts()
valid_classes = counts[counts >= 2].index
df = df[df['status'].isin(valid_classes)]

# 4. X, y 분리
X = df.drop(columns=['status'])
y = df['status']

# 5. quasi-constant feature 제거
selector = VarianceThreshold(threshold=0.0001)
X_selected = selector.fit_transform(X)
selected_features = X.columns[selector.get_support()]
X = pd.DataFrame(X_selected, columns=selected_features)

# 6. 데이터 분할 (stratify 적용)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 7. 스케일링
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 8. 기본 모델 정의 및 학습/평가
models = {
    'RandomForest': RandomForestClassifier(random_state=42),
    'DecisionTree': DecisionTreeClassifier(criterion='entropy', random_state=42),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    'SVM': SVC(probability=True, random_state=42),
    'GaussianNB': GaussianNB()
}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    print(f'{name} - Accuracy: {acc:.4f}, Precision: {prec:.4f}')

# 9. Voting 앙상블 (soft voting)
voting_clf = VotingClassifier(estimators=[
    ('rf', RandomForestClassifier(random_state=42)),
    ('dt', DecisionTreeClassifier(criterion='entropy', random_state=42)),
    ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42))
], voting='soft')

voting_clf.fit(X_train, y_train)
voting_preds = voting_clf.predict(X_test)

print('Voting Ensemble Accuracy:', accuracy_score(y_test, voting_preds))
print('Voting Ensemble Precision:', precision_score(y_test, voting_preds))
print(classification_report(y_test, voting_preds))

# 10. Sequential Feature Selector (SFS) - 전진 선택법
rf = RandomForestClassifier(random_state=42)
sfs = SFS(rf,
          k_features=10,
          forward=True,
          floating=False,
          scoring='accuracy',
          cv=5,
          n_jobs=-1)
sfs = sfs.fit(X_train, y_train)
print('선택된 특징들:', sfs.k_feature_names_)

X_train_sfs = sfs.transform(X_train)
X_test_sfs = sfs.transform(X_test)

rf.fit(X_train_sfs, y_train)
preds_sfs = rf.predict(X_test_sfs)

print('SFS 선택 후 RF Accuracy:', accuracy_score(y_test, preds_sfs))
print('SFS 선택 후 RF Precision:', precision_score(y_test, preds_sfs))

# 11. SMOTE 리샘플링 후 학습
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print('리샘플링 전 클래스 분포:', np.bincount(y_train))
print('리샘플링 후 클래스 분포:', np.bincount(y_train_res))

rf.fit(X_train_res, y_train_res)
preds_res = rf.predict(X_test)

print('SMOTE 후 RF Accuracy:', accuracy_score(y_test, preds_res))
print('SMOTE 후 RF Precision:', precision_score(y_test, preds_res))
