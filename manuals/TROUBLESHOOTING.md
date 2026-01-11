# K-IFRS 1019 앙상블 검증 시스템 - 문제 해결 가이드

**버전:** 1.0.0
**최종 업데이트:** 2026-01-11

---

## 목차

1. [설치 및 환경 문제](#1-설치-및-환경-문제)
2. [데이터 관련 문제](#2-데이터-관련-문제)
3. [모델 학습 문제](#3-모델-학습-문제)
4. [예측 및 검증 문제](#4-예측-및-검증-문제)
5. [성능 및 리소스 문제](#5-성능-및-리소스-문제)
6. [대시보드 및 UI 문제](#6-대시보드-및-ui-문제)
7. [일반적인 에러 메시지](#7-일반적인-에러-메시지)

---

## 1. 설치 및 환경 문제

### 문제 1.1: Python 버전 호환성

**증상:**
```
ERROR: Package requires Python 3.8 or higher
```

**원인:**
- Python 버전이 3.8 미만

**해결:**
```bash
# Python 버전 확인
python --version

# Python 3.8+ 설치 후 가상환경 생성
python3.9 -m venv venv
venv\Scripts\activate
```

---

### 문제 1.2: 패키지 설치 실패

**증상:**
```
ERROR: Could not install packages due to an EnvironmentError
```

**원인:**
- 네트워크 문제
- 관리자 권한 부족
- pip 버전 구버전

**해결:**

```bash
# pip 업그레이드
python -m pip install --upgrade pip

# 관리자 권한으로 실행 (Windows)
# 우클릭 > 관리자 권한으로 실행

# 특정 패키지만 재설치
pip install --force-reinstall pandas numpy

# 캐시 무시하고 설치
pip install --no-cache-dir scikit-learn

# 타임아웃 증가
pip install --timeout=300 xgboost
```

---

### 문제 1.3: ImportError - 모듈을 찾을 수 없음

**증상:**
```python
ImportError: No module named 'ai_models'
```

**원인:**
- 잘못된 디렉토리에서 실행
- PYTHONPATH 설정 문제

**해결:**

```bash
# 프로젝트 루트 디렉토리로 이동
cd D:\dev\kihoon_\claude_260110

# 현재 디렉토리를 PYTHONPATH에 추가
# Windows
set PYTHONPATH=%PYTHONPATH%;%CD%

# Linux/Mac
export PYTHONPATH=$PYTHONPATH:$(pwd)

# 또는 Python 코드에서
import sys
sys.path.append('D:\\dev\\kihoon_\\claude_260110')
```

---

### 문제 1.4: xlrd 엑셀 파일 읽기 오류

**증상:**
```python
XLRDError: Excel xlsx file; not supported
```

**원인:**
- xlrd가 .xlsx 파일을 지원하지 않음 (2.0 이상)

**해결:**

```bash
# openpyxl 설치
pip install openpyxl

# pandas에서 엔진 지정
import pandas as pd
df = pd.read_excel('file.xlsx', engine='openpyxl')
```

---

## 2. 데이터 관련 문제

### 문제 2.1: 결측치 (NaN) 오류

**증상:**
```python
ValueError: Input contains NaN, infinity or a value too large
```

**원인:**
- 데이터에 결측치 포함

**해결:**

```python
import pandas as pd
import numpy as np

# 결측치 확인
print(df.isnull().sum())

# 방법 1: 결측치 행 제거
df_clean = df.dropna()

# 방법 2: 결측치 채우기 (평균)
df['기준급여'].fillna(df['기준급여'].mean(), inplace=True)

# 방법 3: 결측치 채우기 (중앙값)
df['나이'].fillna(df['나이'].median(), inplace=True)

# 방법 4: 결측치 채우기 (전방/후방)
df['근속년수'].fillna(method='ffill', inplace=True)

# 방법 5: 전처리 파이프라인 사용
from ai_models.data_pipeline import DataPipeline
pipeline = DataPipeline()
df_clean = pipeline.preprocess(df)  # 자동 처리
```

---

### 문제 2.2: 데이터 타입 불일치

**증상:**
```python
TypeError: Cannot convert string to float
```

**원인:**
- 숫자 컬럼에 문자열 포함

**해결:**

```python
# 문자열 제거 후 숫자 변환
df['기준급여'] = df['기준급여'].replace(',', '', regex=True)  # 콤마 제거
df['기준급여'] = pd.to_numeric(df['기준급여'], errors='coerce')  # 변환 불가시 NaN

# 날짜 변환
df['입사일'] = pd.to_datetime(df['입사일'], errors='coerce')

# 데이터 타입 확인
print(df.dtypes)

# 일괄 변환
df = df.convert_dtypes()
```

---

### 문제 2.3: 컬럼 이름 문제

**증상:**
```python
KeyError: '기준급여'
```

**원인:**
- 컬럼 이름이 다르거나 공백 포함

**해결:**

```python
# 컬럼 이름 확인
print(df.columns.tolist())

# 공백 제거
df.columns = df.columns.str.strip()

# 컬럼 이름 변경
df.rename(columns={'급여': '기준급여', '나이 ': '나이'}, inplace=True)

# 컬럼 존재 여부 확인
if '기준급여' not in df.columns:
    print("'기준급여' 컬럼이 없습니다.")
    print(f"사용 가능한 컬럼: {df.columns.tolist()}")
```

---

### 문제 2.4: 이상값 (Outlier)

**증상:**
- 비정상적으로 높거나 낮은 값으로 인한 모델 성능 저하

**해결:**

```python
import numpy as np

# IQR 방법으로 이상값 제거
Q1 = df['기준급여'].quantile(0.25)
Q3 = df['기준급여'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df_filtered = df[
    (df['기준급여'] >= lower_bound) &
    (df['기준급여'] <= upper_bound)
]

# Z-score 방법
from scipy import stats
z_scores = np.abs(stats.zscore(df['기준급여']))
df_filtered = df[z_scores < 3]  # Z-score < 3

# 백분위수 방법
lower = df['기준급여'].quantile(0.01)
upper = df['기준급여'].quantile(0.99)
df_filtered = df[(df['기준급여'] >= lower) & (df['기준급여'] <= upper)]
```

---

### 문제 2.5: 엑셀 파일 크기가 너무 큼

**증상:**
- 메모리 부족 오류
- 로딩 시간 과다

**해결:**

```python
# 청크 단위로 읽기
chunk_size = 10000
chunks = []

for chunk in pd.read_excel('large_file.xlsx', chunksize=chunk_size):
    # 필요한 컬럼만 선택
    chunk = chunk[['사원번호', '기준급여', '나이']]
    chunks.append(chunk)

df = pd.concat(chunks, ignore_index=True)

# 또는 필요한 컬럼만 지정
df = pd.read_excel('file.xlsx', usecols=['사원번호', '기준급여', '나이'])

# CSV로 변환 후 사용 (더 빠름)
df.to_csv('converted.csv', index=False)
df = pd.read_csv('converted.csv')
```

---

## 3. 모델 학습 문제

### 문제 3.1: 모델 학습 시간이 너무 오래 걸림

**증상:**
- 학습이 몇 시간씩 소요

**해결:**

```python
# 1. 데이터 샘플링
from sklearn.model_selection import train_test_split
X_sample, _, y_sample, _ = train_test_split(
    X, y, train_size=0.3, random_state=42
)

# 2. n_jobs 설정 (병렬 처리)
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, n_jobs=-1)  # 모든 코어 사용

# 3. 파라미터 조정
model = RandomForestClassifier(
    n_estimators=50,  # 100 -> 50
    max_depth=10,  # 제한
    min_samples_split=10  # 증가
)

# 4. 더 빠른 모델 사용
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()  # RF보다 빠름
```

---

### 문제 3.2: 정확도가 낮음 (< 80%)

**증상:**
- 모델 성능이 목표에 미달

**해결:**

```python
# 1. 더 많은 데이터 수집
# 2. 특성 엔지니어링

# 파생 변수 생성
df['급여_나이_비율'] = df['기준급여'] / (df['나이'] + 1)
df['근속년수당_급여'] = df['기준급여'] / (df['근속년수'] + 1)

# 로그 변환
df['기준급여_log'] = np.log1p(df['기준급여'])

# 3. 하이퍼파라미터 튜닝
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30],
    'min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(
    RandomForestClassifier(),
    param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

# 4. 앙상블 사용
from ai_models.hybrid_validator import HybridValidator
validator = HybridValidator()
validator.add_model('rf', rf_model)
validator.add_model('xgb', xgb_model)
validator.add_model('lgbm', lgbm_model)
validator.optimize_weights(X_val, y_val)

# 5. 전문가 피드백 반영
from ai_models.expert_feedback_learner import ExpertFeedbackLearner
feedback_learner = ExpertFeedbackLearner(base_model=current_model)
feedback_learner.train_from_feedback(feedback_df)
```

---

### 문제 3.3: 과적합 (Overfitting)

**증상:**
- 학습 데이터: 정확도 99%
- 테스트 데이터: 정확도 70%

**해결:**

```python
# 1. 정규화 (Regularization)
model = RandomForestClassifier(
    max_depth=10,  # 깊이 제한
    min_samples_split=20,  # 분할 최소 샘플
    min_samples_leaf=10  # 리프 노드 최소 샘플
)

# 2. 교차 검증
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X, y, cv=5)
print(f"CV 점수: {scores.mean():.3f} (+/- {scores.std():.3f})")

# 3. 조기 종료 (XGBoost)
import xgboost as xgb
model = xgb.XGBClassifier(
    early_stopping_rounds=10,
    eval_metric='logloss'
)
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

# 4. 드롭아웃 (신경망)
# 5. 더 많은 데이터 수집
```

---

### 문제 3.4: 불균형 데이터 (Imbalanced Data)

**증상:**
- 정상: 95%, 이상: 5%
- 모델이 대부분 정상으로만 예측

**해결:**

```python
# 1. 클래스 가중치 조정
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(class_weight='balanced')

# 2. SMOTE (오버샘플링)
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

# 3. 언더샘플링
from imblearn.under_sampling import RandomUnderSampler
rus = RandomUnderSampler(random_state=42)
X_resampled, y_resampled = rus.fit_resample(X_train, y_train)

# 4. 평가 지표 변경
from sklearn.metrics import f1_score, recall_score
# Accuracy 대신 F1 Score나 Recall 사용

# 5. 임계값 조정
probabilities = model.predict_proba(X_test)
threshold = 0.3  # 기본 0.5에서 낮춤
predictions = (probabilities[:, 1] > threshold).astype(int)
```

---

## 4. 예측 및 검증 문제

### 문제 4.1: 모델 로드 실패

**증상:**
```python
FileNotFoundError: models/model.pkl not found
```

**해결:**

```python
import os

# 경로 확인
model_path = 'models/model.pkl'
if not os.path.exists(model_path):
    print(f"파일이 없습니다: {model_path}")

    # 디렉토리 생성
    os.makedirs('models', exist_ok=True)

    # 모델 재학습 필요
    print("모델을 먼저 학습하고 저장하세요.")

# 절대 경로 사용
import pathlib
project_root = pathlib.Path(__file__).parent.resolve()
model_path = project_root / 'models' / 'model.pkl'
```

---

### 문제 4.2: 예측 속도가 느림

**증상:**
- 1000건 예측에 10분 소요

**해결:**

```python
# 1. 배치 예측
batch_size = 100
predictions = []

for i in range(0, len(X_test), batch_size):
    batch = X_test[i:i+batch_size]
    pred = model.predict(batch)
    predictions.extend(pred)

# 2. 병렬 처리
from joblib import Parallel, delayed

def predict_chunk(chunk):
    return model.predict(chunk)

chunks = np.array_split(X_test, 10)
predictions = Parallel(n_jobs=-1)(
    delayed(predict_chunk)(chunk) for chunk in chunks
)
predictions = np.concatenate(predictions)

# 3. 모델 최적화
# - 트리 개수 감소
# - 깊이 제한
# - predict() 대신 predict_proba() 사용 시 확률만 필요한 경우 최적화

# 4. GPU 사용 (XGBoost)
import xgboost as xgb
model = xgb.XGBClassifier(tree_method='gpu_hist')
```

---

### 문제 4.3: 오탐률이 높음 (False Positive)

**증상:**
- 정상을 이상으로 잘못 판단

**해결:**

```python
# 1. 임계값 상향 조정
probabilities = model.predict_proba(X_test)
threshold = 0.7  # 0.5 -> 0.7
predictions = (probabilities[:, 1] > threshold).astype(int)

# 2. FalsePositiveReducer 사용
from ai_models.false_positive_reducer import FalsePositiveReducer

reducer = FalsePositiveReducer(base_model=model)
adjusted_predictions = reducer.reduce_false_positives(
    X_test,
    predictions,
    threshold=0.75
)

# 3. 앙상블 신뢰도 활용
from ai_models.hybrid_validator import HybridValidator

validator = HybridValidator()
results = validator.predict_with_confidence(X_test)

# 신뢰도가 높은 경우만 이상으로 판단
confident_anomalies = [
    r for r in results
    if r['prediction'] == 1 and r['confidence'] > 0.8
]

# 4. 전문가 피드백 학습
# 오탐 케이스를 피드백으로 제공하여 모델 개선
```

---

### 문제 4.4: 미탐률이 높음 (False Negative)

**증상:**
- 이상을 정상으로 잘못 판단

**해결:**

```python
# 1. 임계값 하향 조정
threshold = 0.3  # 0.5 -> 0.3
predictions = (probabilities[:, 1] > threshold).astype(int)

# 2. Recall 중심 모델 학습
from sklearn.metrics import make_scorer, recall_score
scorer = make_scorer(recall_score)

grid_search = GridSearchCV(
    model,
    param_grid,
    scoring=scorer  # Recall 최대화
)

# 3. 능동 학습으로 어려운 케이스 추가 학습
from ai_models.active_learner import ActiveLearner

active_learner = ActiveLearner(model)
uncertain_samples = active_learner.select_samples(
    X_unlabeled,
    n_samples=100,
    strategy='margin'  # 결정 경계 근처 샘플
)

# 4. 앙상블에서 하나라도 이상으로 판단하면 이상 처리
# (더 보수적인 접근)
```

---

## 5. 성능 및 리소스 문제

### 문제 5.1: 메모리 부족 (MemoryError)

**증상:**
```python
MemoryError: Unable to allocate array
```

**해결:**

```python
# 1. 배치 처리
batch_size = 1000
for i in range(0, len(df), batch_size):
    batch = df[i:i+batch_size]
    result = process(batch)
    # 결과 저장 후 메모리 해제
    del batch

# 2. 데이터 타입 최적화
df['나이'] = df['나이'].astype('int8')  # int64 -> int8
df['기준급여'] = df['기준급여'].astype('float32')  # float64 -> float32

# 3. 불필요한 컬럼 제거
df = df[['사원번호', '기준급여', '나이']]  # 필요한 컬럼만

# 4. 가비지 컬렉션
import gc
gc.collect()

# 5. 제너레이터 사용
def data_generator(df, batch_size):
    for i in range(0, len(df), batch_size):
        yield df[i:i+batch_size]

for batch in data_generator(df, 1000):
    process(batch)
```

---

### 문제 5.2: CPU 사용률 100%

**증상:**
- 시스템이 느려짐
- 다른 작업 불가

**해결:**

```python
# 1. n_jobs 조정
model = RandomForestClassifier(n_jobs=4)  # -1 -> 4 (코어 수 제한)

# 2. 우선순위 낮춤
import os
os.nice(10)  # Linux/Mac

# Windows는 작업 관리자에서 우선순위 조정

# 3. 스케줄러 사용하여 야간 실행
import schedule
import time

def train_model():
    # 모델 학습
    pass

# 새벽 2시에 실행
schedule.every().day.at("02:00").do(train_model)

while True:
    schedule.run_pending()
    time.sleep(60)
```

---

### 문제 5.3: 디스크 공간 부족

**증상:**
- 모델 저장 실패
- 로그 파일 과다

**해결:**

```bash
# 1. 불필요한 모델 삭제
rm models/old_model_*.pkl

# 2. 로그 파일 압축/삭제
tar -czf logs_archive.tar.gz logs/
rm logs/*.log

# 3. 데이터 파일 정리
find data/ -type f -mtime +30 -delete  # 30일 이전 파일 삭제

# 4. 모델 압축 저장
import joblib
import gzip

with gzip.open('model.pkl.gz', 'wb') as f:
    joblib.dump(model, f)

# 로드
with gzip.open('model.pkl.gz', 'rb') as f:
    model = joblib.load(f)
```

---

## 6. 대시보드 및 UI 문제

### 문제 6.1: Streamlit 포트 충돌

**증상:**
```
Address already in use: 8501
```

**해결:**

```bash
# 다른 포트 사용
streamlit run app.py --server.port 8502

# 또는 기존 프로세스 종료
# Windows
netstat -ano | findstr :8501
taskkill /PID <PID> /F

# Linux/Mac
lsof -i :8501
kill -9 <PID>
```

---

### 문제 6.2: 대시보드 느림

**증상:**
- 대시보드 로딩이 오래 걸림
- 차트 렌더링 느림

**해결:**

```python
# 1. 캐싱 사용
import streamlit as st

@st.cache_data
def load_data():
    return pd.read_csv('data.csv')

@st.cache_resource
def load_model():
    return joblib.load('model.pkl')

# 2. 데이터 샘플링
df_sample = df.sample(frac=0.1)  # 10%만 표시

# 3. 업데이트 빈도 조정
if st.button('새로고침'):
    # 수동 새로고침만

# 4. Plotly 대신 간단한 차트
import matplotlib.pyplot as plt
# Plotly보다 빠름
```

---

### 문제 6.3: 대시보드 접속 불가

**증상:**
- 브라우저에서 연결 거부

**해결:**

```bash
# 1. 방화벽 확인
# Windows 방화벽에서 포트 8501 허용

# 2. 외부 접속 허용
streamlit run app.py --server.address 0.0.0.0

# 3. 로그 확인
streamlit run app.py --logger.level debug
```

---

## 7. 일반적인 에러 메시지

### 에러 7.1: ValueError: Invalid parameter

**원인:**
- 잘못된 파라미터 값

**해결:**

```python
# 파라미터 범위 확인
# contamination: 0 < x < 0.5
detector = IsolationForestDetector(contamination=0.1)  # OK
detector = IsolationForestDetector(contamination=0.6)  # Error

# 파라미터 기본값 사용
detector = IsolationForestDetector()  # 기본값으로 생성
```

---

### 에러 7.2: AttributeError: 'NoneType' object has no attribute

**원인:**
- 변수가 None

**해결:**

```python
# None 체크
if model is not None:
    predictions = model.predict(X)
else:
    print("모델이 로드되지 않았습니다.")

# 또는 try-except
try:
    predictions = model.predict(X)
except AttributeError:
    print("모델이 None입니다.")
```

---

### 에러 7.3: KeyError: Column not found

**원인:**
- 데이터프레임에 컬럼이 없음

**해결:**

```python
# 컬럼 존재 확인
required_columns = ['기준급여', '나이', '근속년수']
missing = [col for col in required_columns if col not in df.columns]

if missing:
    print(f"누락된 컬럼: {missing}")
    print(f"사용 가능한 컬럼: {df.columns.tolist()}")
else:
    # 처리
    pass
```

---

### 에러 7.4: ConvergenceWarning

**원인:**
- 모델이 수렴하지 못함

**해결:**

```python
# 1. max_iter 증가
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)  # 기본 100

# 2. 데이터 스케일링
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. 다른 solver 사용
model = LogisticRegression(solver='liblinear')

# 4. 경고 무시 (임시)
import warnings
warnings.filterwarnings('ignore')
```

---

## 디버깅 팁

### 팁 1: 로깅 활성화

```python
import logging

logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('debug.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)
logger.debug("디버그 메시지")
logger.info("정보 메시지")
logger.warning("경고 메시지")
logger.error("에러 메시지")
```

---

### 팁 2: 중간 결과 저장

```python
# 학습 중 체크포인트 저장
for epoch in range(100):
    model.partial_fit(X_batch, y_batch)

    if epoch % 10 == 0:
        # 중간 저장
        joblib.dump(model, f'models/checkpoint_epoch_{epoch}.pkl')
        print(f"Epoch {epoch} 체크포인트 저장")
```

---

### 팁 3: 프로파일링

```python
import cProfile
import pstats

# 프로파일링
profiler = cProfile.Profile()
profiler.enable()

# 코드 실행
model.fit(X_train, y_train)

profiler.disable()

# 결과 출력
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(20)  # 상위 20개
```

---

### 팁 4: 메모리 프로파일링

```python
from memory_profiler import profile

@profile
def train_model():
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    return model

# 실행 시 메모리 사용량 출력
```

---

## 자주 묻는 질문 (FAQ)

### Q1: 모델을 다시 학습해야 하나요?

**A:** 다음 경우에 재학습 권장:
- 새로운 데이터가 1000건 이상 누적
- 정확도가 목표치 이하로 떨어짐
- 데이터 분포가 크게 변경됨 (예: 조직 개편)

---

### Q2: 어떤 모델이 가장 좋나요?

**A:** 상황에 따라 다름:
- **빠른 학습**: Logistic Regression, Decision Tree
- **높은 정확도**: XGBoost, LightGBM, 앙상블
- **설명 가능성**: Decision Tree, Random Forest
- **이상 탐지**: Isolation Forest, LOF

---

### Q3: GPU를 사용할 수 있나요?

**A:** 예, XGBoost와 LightGBM이 GPU 지원:

```python
# XGBoost GPU
import xgboost as xgb
model = xgb.XGBClassifier(tree_method='gpu_hist')

# LightGBM GPU
import lightgbm as lgb
model = lgb.LGBMClassifier(device='gpu')
```

---

### Q4: 실시간 예측이 가능한가요?

**A:** 예, API 서버 구축:

```python
from fastapi import FastAPI

app = FastAPI()
model = joblib.load('model.pkl')

@app.post("/predict")
def predict(data: dict):
    X = preprocess(data)
    prediction = model.predict(X)
    return {"prediction": int(prediction[0])}

# 실행: uvicorn api:app --reload
```

---

## 추가 리소스

- **공식 문서**: `USER_MANUAL.md`
- **API 레퍼런스**: `API_REFERENCE.md`
- **빠른 시작**: `QUICK_START.md`

---

## 지원

문제가 해결되지 않으면:

1. **로그 파일 확인**: `logs/` 폴더
2. **GitHub Issues**: 버그 리포트
3. **이메일**: support@example.com

---

**문서 버전:** 1.0.0
**최종 업데이트:** 2026-01-11

문제 해결에 도움이 되었기를 바랍니다! 🛠️
