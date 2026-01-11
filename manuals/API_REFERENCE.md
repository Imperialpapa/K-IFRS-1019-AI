# K-IFRS 1019 앙상블 검증 시스템 - API Reference

**버전:** 0.1.0
**최종 업데이트:** 2026-01-11

---

## 목차

1. [Phase 1: 기반 인프라](#phase-1-기반-인프라)
2. [Phase 2: 이상 탐지 모델](#phase-2-이상-탐지-모델)
3. [Phase 3: 예측 모델](#phase-3-예측-모델)
4. [Phase 4: 패턴 학습](#phase-4-패턴-학습)
5. [Phase 5: 앙상블 통합](#phase-5-앙상블-통합)
6. [Phase 6: 학습 시스템](#phase-6-학습-시스템)
7. [Phase 7: 운영 모니터링](#phase-7-운영-모니터링)

---

## Phase 1: 기반 인프라

### DataPipeline

데이터 전처리 및 특성 추출 파이프라인

**위치:** `ai_models/data_pipeline.py`

#### 클래스: `DataPipeline`

```python
class DataPipeline:
    def __init__(self)
```

**메서드:**

##### `load_excel(file_path: str) -> pd.DataFrame`

엑셀 파일 로드

**Parameters:**
- `file_path` (str): 엑셀 파일 경로

**Returns:**
- `pd.DataFrame`: 로드된 데이터프레임

**Example:**
```python
pipeline = DataPipeline()
df = pipeline.load_excel('data/급여대장.xlsx')
```

##### `preprocess(df: pd.DataFrame) -> pd.DataFrame`

데이터 전처리 (결측치 처리, 이상값 제거)

**Parameters:**
- `df` (pd.DataFrame): 원본 데이터프레임

**Returns:**
- `pd.DataFrame`: 전처리된 데이터프레임

**Example:**
```python
df_clean = pipeline.preprocess(df)
```

##### `extract_features(df: pd.DataFrame) -> pd.DataFrame`

검증에 필요한 특성 추출

**Parameters:**
- `df` (pd.DataFrame): 데이터프레임

**Returns:**
- `pd.DataFrame`: 추출된 특성 데이터프레임

**Example:**
```python
features = pipeline.extract_features(df_clean)
```

##### `validate_schema(df: pd.DataFrame) -> Dict`

데이터 스키마 검증

**Parameters:**
- `df` (pd.DataFrame): 검증할 데이터프레임

**Returns:**
- `Dict`: 검증 결과 {'valid': bool, 'errors': list}

---

### FeedbackCollector

전문가 피드백 수집 UI

**위치:** `ai_models/feedback_ui.py`

#### 클래스: `FeedbackCollector`

```python
class FeedbackCollector:
    def __init__(self, db_path: str = "ai_models/feedback.db")
```

**메서드:**

##### `run()`

Streamlit UI 실행

**Example:**
```python
collector = FeedbackCollector()
collector.run()
```

##### `save_feedback(record_id: str, feedback: Dict)`

피드백 저장

**Parameters:**
- `record_id` (str): 레코드 ID
- `feedback` (Dict): 피드백 정보

---

## Phase 2: 이상 탐지 모델

### IsolationForestDetector

Isolation Forest 기반 이상 탐지

**위치:** `ai_models/anomaly_isolation_forest.py`

#### 클래스: `IsolationForestDetector`

```python
class IsolationForestDetector:
    def __init__(
        self,
        contamination: float = 0.1,
        random_state: int = 42
    )
```

**Parameters:**
- `contamination` (float): 예상 이상치 비율 (기본값: 0.1 = 10%)
- `random_state` (int): 랜덤 시드 (기본값: 42)

**메서드:**

##### `fit(X: pd.DataFrame, feature_names: List[str] = None) -> Self`

모델 학습

**Parameters:**
- `X` (pd.DataFrame): 학습 데이터
- `feature_names` (List[str], optional): 특성 이름 리스트

**Returns:**
- `Self`: 학습된 모델 인스턴스

**Example:**
```python
detector = IsolationForestDetector(contamination=0.1)
detector.fit(X_train, feature_names=['급여', '나이', '근속년수'])
```

##### `predict(X: pd.DataFrame) -> np.ndarray`

이상치 예측

**Parameters:**
- `X` (pd.DataFrame): 예측 데이터

**Returns:**
- `np.ndarray`: 예측 결과 (1: 정상, -1: 이상)

**Example:**
```python
predictions = detector.predict(X_test)
```

##### `predict_scores(X: pd.DataFrame) -> np.ndarray`

이상 점수 계산

**Parameters:**
- `X` (pd.DataFrame): 데이터

**Returns:**
- `np.ndarray`: 이상 점수 (낮을수록 이상)

**Example:**
```python
scores = detector.predict_scores(X_test)
```

##### `detect_anomalies(X: pd.DataFrame, return_scores: bool = False) -> Dict`

이상치 탐지 및 상세 정보 반환

**Parameters:**
- `X` (pd.DataFrame): 데이터
- `return_scores` (bool): 점수 반환 여부 (기본값: False)

**Returns:**
- `Dict`: 탐지 결과
  ```python
  {
      'is_anomaly': np.ndarray,  # 이상 여부 배열
      'anomaly_indices': List[int],  # 이상치 인덱스
      'n_anomalies': int,  # 이상치 개수
      'anomaly_rate': float,  # 이상치 비율
      'anomaly_scores': np.ndarray (optional)  # 이상 점수
  }
  ```

**Example:**
```python
result = detector.detect_anomalies(X_test, return_scores=True)
print(f"이상치: {result['n_anomalies']}건")
```

##### `get_anomaly_details(X: pd.DataFrame, df_original: pd.DataFrame = None, top_n: int = 10) -> pd.DataFrame`

이상치 상세 정보 (점수 순 정렬)

**Parameters:**
- `X` (pd.DataFrame): 특성 데이터
- `df_original` (pd.DataFrame, optional): 원본 데이터
- `top_n` (int): 상위 N개 (기본값: 10)

**Returns:**
- `pd.DataFrame`: 이상치 상세 정보

**Example:**
```python
anomalies = detector.get_anomaly_details(X_test, df_test, top_n=20)
```

##### `save(path: str)`

모델 저장

**Parameters:**
- `path` (str): 저장 경로

**Example:**
```python
detector.save('models/isolation_forest.pkl')
```

##### `load(path: str)`

모델 로드

**Parameters:**
- `path` (str): 로드 경로

**Example:**
```python
detector = IsolationForestDetector()
detector.load('models/isolation_forest.pkl')
```

---

### LOFDetector

Local Outlier Factor 기반 이상 탐지

**위치:** `ai_models/anomaly_lof.py`

#### 클래스: `LOFDetector`

```python
class LOFDetector:
    def __init__(
        self,
        n_neighbors: int = 20,
        contamination: float = 0.1,
        novelty: bool = False
    )
```

**Parameters:**
- `n_neighbors` (int): 이웃 개수 (기본값: 20)
- `contamination` (float): 예상 이상치 비율 (기본값: 0.1)
- `novelty` (bool): 새 데이터 예측 가능 여부 (기본값: False)

**메서드:**

메서드는 `IsolationForestDetector`와 동일합니다.

---

### SalaryAnomalyDetector

급여 이상치 탐지 전용 (앙상블)

**위치:** `ai_models/salary_anomaly_detector.py`

#### 클래스: `SalaryAnomalyDetector`

```python
class SalaryAnomalyDetector:
    def __init__(
        self,
        contamination: float = 0.05,
        ensemble_method: str = 'voting'
    )
```

**Parameters:**
- `contamination` (float): 예상 이상치 비율 (기본값: 0.05 = 5%)
- `ensemble_method` (str): 앙상블 방법 ('voting' 또는 'average')

**메서드:**

##### `fit(df: pd.DataFrame) -> Self`

학습 (급여 관련 특성 자동 추출)

**Parameters:**
- `df` (pd.DataFrame): 급여 데이터 (필수 컬럼: 기준급여, 나이, 근속년수)

**Returns:**
- `Self`: 학습된 모델

**Example:**
```python
detector = SalaryAnomalyDetector(contamination=0.05)
detector.fit(df)
```

##### `detect(df: pd.DataFrame) -> pd.DataFrame`

급여 이상치 탐지

**Parameters:**
- `df` (pd.DataFrame): 급여 데이터

**Returns:**
- `pd.DataFrame`: 탐지 결과 (is_anomaly, anomaly_score 컬럼 추가)

**Example:**
```python
result = detector.detect(df)
anomalies = result[result['is_anomaly']]
```

---

### BenefitAnomalyDetector

추계액 이상치 탐지 전용

**위치:** `ai_models/benefit_anomaly_detector.py`

#### 클래스: `BenefitAnomalyDetector`

```python
class BenefitAnomalyDetector:
    def __init__(self, contamination: float = 0.05)
```

**Parameters:**
- `contamination` (float): 예상 이상치 비율 (기본값: 0.05)

**메서드:**

##### `fit(df: pd.DataFrame) -> Self`

학습 (추계액 관련 특성 자동 추출)

**Parameters:**
- `df` (pd.DataFrame): 추계액 데이터

**Example:**
```python
detector = BenefitAnomalyDetector()
detector.fit(df)
```

##### `detect(df: pd.DataFrame) -> pd.DataFrame`

추계액 이상치 탐지

---

### AnomalyModelEvaluator

이상 탐지 모델 평가

**위치:** `ai_models/anomaly_evaluation.py`

#### 클래스: `AnomalyModelEvaluator`

```python
class AnomalyModelEvaluator:
    def __init__(self)
```

**메서드:**

##### `evaluate(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Unknown") -> Dict`

모델 성능 평가

**Parameters:**
- `y_true` (np.ndarray): 실제 레이블 (1: 이상, 0: 정상)
- `y_pred` (np.ndarray): 예측 레이블
- `model_name` (str): 모델 이름

**Returns:**
- `Dict`: 평가 지표
  ```python
  {
      'accuracy': float,
      'precision': float,
      'recall': float,
      'f1_score': float,
      'true_positives': int,
      'true_negatives': int,
      'false_positives': int,
      'false_negatives': int,
      'false_positive_rate': float,
      'false_negative_rate': float
  }
  ```

**Example:**
```python
evaluator = AnomalyModelEvaluator()
metrics = evaluator.evaluate(y_true, y_pred, "Isolation Forest")
print(f"정확도: {metrics['accuracy']:.2%}")
```

---

## Phase 3: 예측 모델

### RandomForestPredictor

Random Forest 예측 모델

**위치:** `ai_models/predictor_rf.py`

#### 클래스: `RandomForestPredictor`

```python
class RandomForestPredictor:
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = None,
        random_state: int = 42
    )
```

**Parameters:**
- `n_estimators` (int): 트리 개수 (기본값: 100)
- `max_depth` (int, optional): 최대 깊이
- `random_state` (int): 랜덤 시드 (기본값: 42)

**메서드:**

##### `fit(X: np.ndarray, y: np.ndarray) -> Self`

모델 학습

**Parameters:**
- `X` (np.ndarray): 특성 데이터
- `y` (np.ndarray): 레이블 (0: 정상, 1: 이상)

**Returns:**
- `Self`: 학습된 모델

**Example:**
```python
predictor = RandomForestPredictor(n_estimators=100)
predictor.fit(X_train, y_train)
```

##### `predict(X: np.ndarray) -> np.ndarray`

예측

**Parameters:**
- `X` (np.ndarray): 특성 데이터

**Returns:**
- `np.ndarray`: 예측 레이블 (0 또는 1)

**Example:**
```python
predictions = predictor.predict(X_test)
```

##### `predict_proba(X: np.ndarray) -> np.ndarray`

확률 예측

**Parameters:**
- `X` (np.ndarray): 특성 데이터

**Returns:**
- `np.ndarray`: 클래스별 확률 (shape: [n_samples, 2])

**Example:**
```python
probabilities = predictor.predict_proba(X_test)
# probabilities[:, 1] = 이상일 확률
```

##### `evaluate(X: np.ndarray, y: np.ndarray) -> Dict`

모델 평가

**Parameters:**
- `X` (np.ndarray): 테스트 데이터
- `y` (np.ndarray): 실제 레이블

**Returns:**
- `Dict`: 평가 메트릭

**Example:**
```python
metrics = predictor.evaluate(X_test, y_test)
print(f"F1 Score: {metrics['f1_score']:.3f}")
```

##### `get_feature_importance() -> Dict[str, float]`

특성 중요도

**Returns:**
- `Dict[str, float]`: {특성명: 중요도}

**Example:**
```python
importance = predictor.get_feature_importance()
for feature, score in sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f"{feature}: {score:.3f}")
```

##### `save(path: str)`

모델 저장

##### `load(path: str) -> Self`

모델 로드 (클래스 메서드)

**Example:**
```python
predictor = RandomForestPredictor.load('models/rf_predictor.pkl')
```

---

### XGBoostPredictor

XGBoost 예측 모델

**위치:** `ai_models/predictor_xgb.py`

메서드는 `RandomForestPredictor`와 동일합니다.

---

### LightGBMPredictor

LightGBM 예측 모델

**위치:** `ai_models/predictor_lgbm.py`

메서드는 `RandomForestPredictor`와 동일합니다.

---

### BenefitPredictor

추계액 예측 전용 모델

**위치:** `ai_models/benefit_predictor.py`

#### 클래스: `BenefitPredictor`

```python
class BenefitPredictor:
    def __init__(self, model_type: str = 'xgboost')
```

**Parameters:**
- `model_type` (str): 사용할 모델 ('xgboost', 'lightgbm', 'rf')

**메서드:**

##### `fit(df: pd.DataFrame) -> Self`

학습 (추계액 관련 특성 자동 추출)

**Parameters:**
- `df` (pd.DataFrame): 학습 데이터 (당년도추계액, 차년도추계액 포함)

**Example:**
```python
predictor = BenefitPredictor(model_type='xgboost')
predictor.fit(df_train)
```

##### `predict(df: pd.DataFrame) -> np.ndarray`

차년도 추계액 예측

**Parameters:**
- `df` (pd.DataFrame): 예측 데이터

**Returns:**
- `np.ndarray`: 예측된 차년도 추계액

**Example:**
```python
predicted_benefits = predictor.predict(df_test)
df_test['predicted_benefit'] = predicted_benefits
```

---

## Phase 4: 패턴 학습

### ErrorClassifier

오류 타입 분류기

**위치:** `ai_models/error_classifier.py`

#### 클래스: `ErrorClassifier`

```python
class ErrorClassifier:
    def __init__(self, model_type: str = 'random_forest')
```

**Parameters:**
- `model_type` (str): 사용할 모델 ('random_forest', 'xgboost')

**메서드:**

##### `fit(X: np.ndarray, error_types: np.ndarray) -> Self`

학습

**Parameters:**
- `X` (np.ndarray): 특성 데이터
- `error_types` (np.ndarray): 오류 타입 레이블

**Error Types:**
- `salary_anomaly`: 급여 이상
- `benefit_calculation`: 추계액 계산 오류
- `data_entry`: 데이터 입력 오류
- `formula_error`: 공식 오류
- `rounding_error`: 반올림 오류

**Example:**
```python
classifier = ErrorClassifier()
classifier.fit(X_train, error_types_train)
```

##### `predict(X: np.ndarray) -> np.ndarray`

오류 타입 예측

**Returns:**
- `np.ndarray`: 예측된 오류 타입

---

### SeverityPredictor

심각도 예측기

**위치:** `ai_models/severity_predictor.py`

#### 클래스: `SeverityPredictor`

```python
class SeverityPredictor:
    def __init__(self)
```

**메서드:**

##### `fit(X: np.ndarray, severities: np.ndarray) -> Self`

학습

**Parameters:**
- `X` (np.ndarray): 특성 데이터
- `severities` (np.ndarray): 심각도 레이블 (1~4)

**Severity Levels:**
- `1`: 낮음 (Low)
- `2`: 중간 (Medium)
- `3`: 높음 (High)
- `4`: 심각 (Critical)

**Example:**
```python
severity_pred = SeverityPredictor()
severity_pred.fit(X_train, severities_train)
```

##### `predict(X: np.ndarray) -> np.ndarray`

심각도 예측

**Returns:**
- `np.ndarray`: 예측된 심각도 (1~4)

**Example:**
```python
severities = severity_pred.predict(X_test)
critical_errors = X_test[severities >= 3]
```

---

### ExpertFeedbackLearner

전문가 피드백 학습

**위치:** `ai_models/expert_feedback_learner.py`

#### 클래스: `ExpertFeedbackLearner`

```python
class ExpertFeedbackLearner:
    def __init__(self, base_model=None)
```

**Parameters:**
- `base_model` (optional): 기본 모델

**메서드:**

##### `train_from_feedback(feedback_df: pd.DataFrame) -> Self`

피드백 데이터로 학습

**Parameters:**
- `feedback_df` (pd.DataFrame): 피드백 데이터프레임
  - 필수 컬럼: record_id, is_correct, error_type, severity

**Example:**
```python
learner = ExpertFeedbackLearner(base_model=current_model)
learner.train_from_feedback(feedback_df)
```

##### `get_updated_model()`

업데이트된 모델 반환

**Returns:**
- 개선된 모델

---

### FalsePositiveReducer

오탐/미탐 감소기

**위치:** `ai_models/false_positive_reducer.py`

#### 클래스: `FalsePositiveReducer`

```python
class FalsePositiveReducer:
    def __init__(self, base_model)
```

**Parameters:**
- `base_model`: 기본 모델

**메서드:**

##### `reduce_false_positives(X: np.ndarray, y_pred: np.ndarray, threshold: float = 0.7) -> np.ndarray`

오탐 감소

**Parameters:**
- `X` (np.ndarray): 특성 데이터
- `y_pred` (np.ndarray): 기본 예측
- `threshold` (float): 신뢰도 임계값 (기본값: 0.7)

**Returns:**
- `np.ndarray`: 조정된 예측

**Example:**
```python
reducer = FalsePositiveReducer(model)
adjusted_predictions = reducer.reduce_false_positives(X_test, predictions, threshold=0.75)
```

---

## Phase 5: 앙상블 통합

### HybridValidator

하이브리드 검증기 (앙상블)

**위치:** `ai_models/hybrid_validator.py`

#### 클래스: `HybridValidator`

```python
class HybridValidator:
    def __init__(self)
```

**메서드:**

##### `add_model(name: str, model, weight: float = 1.0)`

모델 추가

**Parameters:**
- `name` (str): 모델 이름
- `model`: 모델 인스턴스
- `weight` (float): 가중치 (기본값: 1.0)

**Example:**
```python
validator = HybridValidator()
validator.add_model('isolation_forest', if_model, weight=0.3)
validator.add_model('random_forest', rf_model, weight=0.5)
validator.add_model('xgboost', xgb_model, weight=0.2)
```

##### `optimize_weights(X_val: np.ndarray, y_val: np.ndarray)`

가중치 최적화

**Parameters:**
- `X_val` (np.ndarray): 검증 데이터
- `y_val` (np.ndarray): 검증 레이블

**Example:**
```python
validator.optimize_weights(X_val, y_val)
```

##### `predict(X: np.ndarray) -> np.ndarray`

앙상블 예측

**Parameters:**
- `X` (np.ndarray): 예측 데이터

**Returns:**
- `np.ndarray`: 예측 결과

**Example:**
```python
predictions = validator.predict(X_test)
```

##### `predict_with_confidence(X: np.ndarray) -> List[Dict]`

신뢰도와 함께 예측

**Parameters:**
- `X` (np.ndarray): 예측 데이터

**Returns:**
- `List[Dict]`: 예측 결과 리스트
  ```python
  [
      {
          'prediction': int,
          'confidence': float,
          'model_votes': Dict[str, int]
      },
      ...
  ]
  ```

**Example:**
```python
results = validator.predict_with_confidence(X_test)
for i, result in enumerate(results):
    print(f"레코드 {i}: {result['prediction']} (신뢰도: {result['confidence']:.2%})")
```

##### `save(path: str)`

앙상블 모델 저장

##### `load(path: str) -> Self`

앙상블 모델 로드 (클래스 메서드)

---

### VotingMechanism

투표 메커니즘

**위치:** `ai_models/voting_mechanism.py`

#### 클래스: `VotingMechanism`

```python
class VotingMechanism:
    def __init__(self, method: str = 'soft')
```

**Parameters:**
- `method` (str): 투표 방법 ('hard' 또는 'soft')

**메서드:**

##### `register_model(name: str, model, weight: float = 1.0)`

모델 등록

##### `vote(X: np.ndarray) -> np.ndarray`

투표 실행

**Returns:**
- `np.ndarray`: 최종 예측

---

### ConfidenceCalculator

신뢰도 계산기

**위치:** `ai_models/confidence_calculator.py`

#### 클래스: `ConfidenceCalculator`

```python
class ConfidenceCalculator:
    def __init__(self)
```

**메서드:**

##### `calculate_confidence(model, X: np.ndarray, predictions: np.ndarray) -> np.ndarray`

예측 신뢰도 계산

**Parameters:**
- `model`: 모델
- `X` (np.ndarray): 데이터
- `predictions` (np.ndarray): 예측 결과

**Returns:**
- `np.ndarray`: 신뢰도 (0~1)

**Example:**
```python
calc = ConfidenceCalculator()
confidences = calc.calculate_confidence(model, X_test, predictions)

low_confidence = confidences < 0.7
print(f"낮은 신뢰도 케이스: {low_confidence.sum()}건")
```

---

## Phase 6: 학습 시스템

### IncrementalLearner

점진적 학습기

**위치:** `ai_models/incremental_learner.py`

#### 클래스: `IncrementalLearner`

```python
class IncrementalLearner:
    def __init__(self, base_model)
```

**Parameters:**
- `base_model`: 기본 모델

**메서드:**

##### `partial_fit(X: np.ndarray, y: np.ndarray)`

부분 학습 (배치 단위)

**Parameters:**
- `X` (np.ndarray): 새 학습 데이터
- `y` (np.ndarray): 새 레이블

**Example:**
```python
learner = IncrementalLearner(base_model=current_model)

for batch in new_data_batches:
    X_batch, y_batch = batch
    learner.partial_fit(X_batch, y_batch)
```

##### `get_model()`

업데이트된 모델 반환

---

### ActiveLearner

능동 학습기

**위치:** `ai_models/active_learner.py`

#### 클래스: `ActiveLearner`

```python
class ActiveLearner:
    def __init__(self, model)
```

**Parameters:**
- `model`: 기본 모델

**메서드:**

##### `select_samples(unlabeled_data: np.ndarray, n_samples: int, strategy: str = 'uncertainty') -> np.ndarray`

라벨링할 샘플 선택

**Parameters:**
- `unlabeled_data` (np.ndarray): 라벨 없는 데이터
- `n_samples` (int): 선택할 샘플 수
- `strategy` (str): 선택 전략 ('uncertainty', 'margin', 'entropy')

**Returns:**
- `np.ndarray`: 선택된 샘플

**Example:**
```python
active_learner = ActiveLearner(model)
samples_to_label = active_learner.select_samples(
    unlabeled_data,
    n_samples=100,
    strategy='uncertainty'
)
```

##### `update_model(labeled_samples: np.ndarray, labels: np.ndarray)`

라벨링된 샘플로 모델 업데이트

---

### RetrainingScheduler

재학습 스케줄러

**위치:** `ai_models/retraining_scheduler.py`

#### 클래스: `RetrainingScheduler`

```python
class RetrainingScheduler:
    def __init__(self)
```

**메서드:**

##### `set_conditions(min_new_samples: int, accuracy_threshold: float, time_interval_days: int)`

재학습 조건 설정

**Parameters:**
- `min_new_samples` (int): 최소 새 샘플 수
- `accuracy_threshold` (float): 정확도 임계값
- `time_interval_days` (int): 최대 재학습 간격 (일)

**Example:**
```python
scheduler = RetrainingScheduler()
scheduler.set_conditions(
    min_new_samples=1000,
    accuracy_threshold=0.95,
    time_interval_days=30
)
```

##### `should_retrain(current_accuracy: float, new_samples_count: int, days_since_last_training: int) -> bool`

재학습 필요 여부 확인

**Returns:**
- `bool`: True if retraining needed

---

## Phase 7: 운영 모니터링

### PerformanceMonitor

성능 모니터

**위치:** `ai_models/monitoring_dashboard.py`

#### 클래스: `PerformanceMonitor`

```python
class PerformanceMonitor:
    def __init__(self, db_path: str = "ai_models/monitoring.db")
```

**메서드:**

##### `log_performance(model_name: str, metrics: Dict, processing_time: float, records_processed: int)`

성능 메트릭 로깅

**Parameters:**
- `model_name` (str): 모델 이름
- `metrics` (Dict): 성능 지표
- `processing_time` (float): 처리 시간 (초)
- `records_processed` (int): 처리된 레코드 수

**Example:**
```python
monitor = PerformanceMonitor()
monitor.log_performance(
    model_name='ensemble_v2.0',
    metrics={
        'accuracy': 0.97,
        'precision': 0.96,
        'recall': 0.95,
        'f1_score': 0.955,
        'false_positive_rate': 0.04,
        'false_negative_rate': 0.02
    },
    processing_time=2.5,
    records_processed=1000
)
```

##### `log_resource_usage()`

리소스 사용량 로깅

##### `get_recent_metrics(hours: int = 24, model_name: str = None) -> pd.DataFrame`

최근 메트릭 조회

---

### ABTestManager

A/B 테스트 관리자

**위치:** `ai_models/ab_testing.py`

#### 클래스: `ABTestManager`

```python
class ABTestManager:
    def __init__(self, db_path: str = "ai_models/ab_testing.db")
```

**메서드:**

##### `create_test(name: str, variants: List[Dict], description: str = "", min_samples: int = 100) -> str`

A/B 테스트 생성

**Parameters:**
- `name` (str): 테스트 이름
- `variants` (List[Dict]): 변형 리스트
- `description` (str): 설명
- `min_samples` (int): 최소 샘플 수

**Returns:**
- `str`: 테스트 ID

**Example:**
```python
ab_manager = ABTestManager()
test_id = ab_manager.create_test(
    name="Model v2.0 vs v1.5",
    variants=[
        {'name': 'control', 'model_path': 'models/v1.5.pkl', 'traffic_percentage': 0.5},
        {'name': 'treatment', 'model_path': 'models/v2.0.pkl', 'traffic_percentage': 0.5}
    ],
    min_samples=200
)
```

##### `assign_variant(test_id: str, user_id: str = None) -> Variant`

사용자에게 변형 할당

##### `record_result(test_id: str, variant_name: str, accuracy: float, false_positive: bool, false_negative: bool, processing_time: float)`

테스트 결과 기록

##### `analyze_test(test_id: str) -> Dict`

테스트 분석 (통계적 유의성 검증)

##### `gradual_rollout(test_id: str, winning_variant: str) -> List[Dict]`

점진적 롤아웃 계획 생성

---

### ModelRegistry

모델 버전 관리

**위치:** `ai_models/model_versioning.py`

#### 클래스: `ModelRegistry`

```python
class ModelRegistry:
    def __init__(
        self,
        registry_path: str = "ai_models/model_registry",
        db_path: str = "ai_models/model_registry.db"
    )
```

**메서드:**

##### `register_model(model, name: str, version: str, description: str, created_by: str, model_type: str, framework: str, metrics: Dict = None, ...) -> str`

새 모델 등록

**Returns:**
- `str`: 모델 ID

**Example:**
```python
registry = ModelRegistry()
model_id = registry.register_model(
    model=trained_model,
    name="ensemble_validator",
    version="2.0.0",
    description="개선된 앙상블 모델",
    created_by="data_team",
    model_type="Ensemble",
    framework="scikit-learn",
    metrics={'accuracy': 0.97}
)
```

##### `load_model(model_id: str = None, name: str = None, version: str = None) -> Tuple[Any, ModelMetadata]`

모델 로드

**Returns:**
- `Tuple`: (모델, 메타데이터)

##### `promote_to_production(model_id: str, deployed_by: str, config: Dict = None)`

프로덕션 승격

##### `rollback(current_model_id: str, target_model_id: str, rolled_back_by: str)`

롤백

##### `compare_models(model_a_id: str, model_b_id: str) -> Dict`

모델 비교

---

### ModelExplainer

모델 설명 생성기 (XAI)

**위치:** `ai_models/explainable_ai.py`

#### 클래스: `ModelExplainer`

```python
class ModelExplainer:
    def __init__(self, model, feature_names: List[str], class_names: List[str] = None)
```

**메서드:**

##### `explain_instance(instance: np.ndarray, top_k: int = 5) -> Dict`

개별 인스턴스 설명

**Returns:**
- `Dict`: 설명 정보

**Example:**
```python
explainer = ModelExplainer(model, feature_names, ['정상', '이상'])
explanation = explainer.explain_instance(X_test[0])

print(f"예측: {explanation['prediction_label']}")
print(f"확률: {explanation['anomaly_probability']:.2%}")
for feature in explanation['top_features']:
    print(f"  {feature['name']}: {feature['importance']:.3f}")
```

##### `get_feature_importance_global(X: np.ndarray) -> Dict[str, float]`

전역 특성 중요도

---

### ValidationExplainer

검증 설명 생성기

**위치:** `ai_models/explainable_ai.py`

#### 클래스: `ValidationExplainer`

```python
class ValidationExplainer:
    def __init__(self, feature_descriptions: Dict[str, str] = None)
```

**메서드:**

##### `explain_validation_result(record: pd.Series, prediction: int, probabilities: np.ndarray, feature_importance: Dict) -> str`

검증 결과 자연어 설명 생성

**Returns:**
- `str`: 마크다운 형식 설명

**Example:**
```python
val_explainer = ValidationExplainer()
explanation = val_explainer.explain_validation_result(
    record=df_test.iloc[0],
    prediction=1,
    probabilities=np.array([0.15, 0.85]),
    feature_importance={'급여': 0.3, '나이': 0.2}
)
print(explanation)
```

##### `generate_report(validation_results: pd.DataFrame, model_explanations: List[Dict]) -> str`

전체 검증 리포트 생성

---

## 데이터 타입 참고

### 공통 데이터 구조

#### 성능 메트릭 딕셔너리

```python
metrics = {
    'accuracy': float,  # 정확도 (0~1)
    'precision': float,  # 정밀도
    'recall': float,  # 재현율
    'f1_score': float,  # F1 점수
    'false_positive_rate': float,  # 오탐률
    'false_negative_rate': float  # 미탐률
}
```

#### 변형 정보 (A/B 테스트)

```python
variant = {
    'name': str,
    'model_path': str,
    'traffic_percentage': float,  # 0~1
    'description': str
}
```

---

**문서 버전:** 1.0.0
**최종 업데이트:** 2026-01-11
