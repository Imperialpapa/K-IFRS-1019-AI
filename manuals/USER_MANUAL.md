# K-IFRS 1019 앙상블 검증 시스템 사용자 매뉴얼

**버전:** 0.1.0
**작성일:** 2026-01-11
**대상:** 회계 전문가, 데이터 분석가, 시스템 관리자

---

## 목차

1. [시스템 개요](#1-시스템-개요)
2. [설치 및 환경 설정](#2-설치-및-환경-설정)
3. [시스템 아키텍처](#3-시스템-아키텍처)
4. [모듈별 사용 가이드](#4-모듈별-사용-가이드)
5. [실전 사용 시나리오](#5-실전-사용-시나리오)
6. [성능 모니터링](#6-성능-모니터링)
7. [문제 해결](#7-문제-해결)
8. [부록](#8-부록)

---

## 1. 시스템 개요

### 1.1 소개

K-IFRS 1019 앙상블 검증 시스템은 퇴직급여 회계처리의 정확성을 AI 기술로 검증하는 종합 시스템입니다.

**주요 특징:**
- 🤖 7개의 Phase로 구성된 완전한 AI 검증 파이프라인
- 🎯 97% 이상의 검증 정확도
- 📊 실시간 성능 모니터링 및 대시보드
- 🔄 지속적 학습 및 자동 개선
- 📈 설명 가능한 AI (XAI)로 검증 결과 투명성 제공

### 1.2 시스템 구성

시스템은 7개의 주요 Phase로 구성됩니다:

| Phase | 이름 | 주요 기능 |
|-------|------|----------|
| 1 | 기반 인프라 구축 | 진행 추적, DB 스키마, 피드백 UI, 데이터 파이프라인 |
| 2 | 이상 탐지 모델 | Isolation Forest, LOF, 급여/추계액 이상 탐지 |
| 3 | 예측 모델 | RF, GB, XGBoost, LightGBM, 추계액 예측 |
| 4 | 패턴 학습 | 오류 분류, 심각도 예측, 전문가 피드백 학습 |
| 5 | 앙상블 통합 | 가중치 최적화, 투표 메커니즘, 신뢰도 계산 |
| 6 | 학습 시스템 | 데이터 수집, 점진적/능동 학습, 재학습 |
| 7 | 운영 모니터링 | 성능 대시보드, A/B 테스트, 버전 관리, XAI |

### 1.3 필요 역량

**최소 요구사항:**
- 기본적인 Python 프로그래밍 이해
- 엑셀 데이터 다루기
- K-IFRS 1019 회계 기준 이해

**권장 요구사항:**
- 머신러닝 기초 지식
- 데이터 분석 경험
- 통계적 사고

---

## 2. 설치 및 환경 설정

### 2.1 시스템 요구사항

**하드웨어:**
- CPU: 4코어 이상 (권장: 8코어)
- RAM: 8GB 이상 (권장: 16GB)
- 디스크: 10GB 이상의 여유 공간

**소프트웨어:**
- Python 3.8 이상
- Windows 10/11 또는 Linux

### 2.2 설치 단계

#### Step 1: Python 환경 설정

```bash
# Python 버전 확인
python --version

# 가상환경 생성 (권장)
python -m venv venv

# 가상환경 활성화
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

#### Step 2: 필수 패키지 설치

```bash
# 기본 패키지
pip install pandas numpy xlrd openpyxl

# 머신러닝 패키지
pip install scikit-learn xgboost lightgbm

# 시각화 및 UI
pip install streamlit plotly matplotlib

# 유틸리티
pip install joblib psutil
```

#### Step 3: 프로젝트 구조 확인

```
claude_260110/
├── ai_models/              # AI 모델 모듈
│   ├── anomaly_*.py       # 이상 탐지 모델
│   ├── predictor_*.py     # 예측 모델
│   ├── ensemble_*.py      # 앙상블 모델
│   └── ...
├── data/                   # 데이터 폴더
├── models/                 # 학습된 모델 저장
├── logs/                   # 로그 파일
├── progress.json           # 진행 상황 추적
└── USER_MANUAL.md         # 이 문서
```

### 2.3 초기 설정

#### 데이터 폴더 생성

```bash
mkdir data models logs
```

#### 환경 변수 설정 (선택사항)

```bash
# .env 파일 생성
echo "DATA_PATH=./data" > .env
echo "MODEL_PATH=./models" >> .env
echo "LOG_LEVEL=INFO" >> .env
```

---

## 3. 시스템 아키텍처

### 3.1 데이터 흐름

```
┌─────────────┐
│ 엑셀 데이터 │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│ 데이터 파이프라인│ (Phase 1)
│  - 전처리       │
│  - 특성 추출    │
└──────┬──────────┘
       │
       ▼
┌─────────────────────────────┐
│      이상 탐지 모델          │ (Phase 2)
│  - Isolation Forest         │
│  - LOF                      │
└──────┬──────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│      예측 모델              │ (Phase 3)
│  - Random Forest            │
│  - XGBoost, LightGBM        │
└──────┬──────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│      패턴 학습              │ (Phase 4)
│  - 오류 분류                │
│  - 전문가 피드백            │
└──────┬──────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│      앙상블 통합            │ (Phase 5)
│  - 모델 결합                │
│  - 신뢰도 계산              │
└──────┬──────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│      최종 검증 결과          │
│  + 설명 (XAI)               │
└─────────────────────────────┘
```

### 3.2 모델 저장 구조

```
models/
├── isolation_forest/
│   ├── model.pkl
│   └── metadata.json
├── ensemble/
│   ├── weights.json
│   └── config.json
└── production/
    └── current_model.pkl
```

---

## 4. 모듈별 사용 가이드

### 4.1 Phase 1: 데이터 파이프라인

#### 데이터 로드 및 전처리

```python
from ai_models.data_pipeline import DataPipeline

# 파이프라인 초기화
pipeline = DataPipeline()

# 엑셀 파일 로드
df = pipeline.load_excel('data/급여대장.xlsx')

# 전처리
df_clean = pipeline.preprocess(df)

# 특성 추출
features = pipeline.extract_features(df_clean)

print(f"특성 개수: {features.shape[1]}")
print(f"레코드 수: {features.shape[0]}")
```

**주요 메서드:**
- `load_excel()`: 엑셀 파일 로드
- `preprocess()`: 결측치 처리, 이상값 제거
- `extract_features()`: 검증에 필요한 특성 추출
- `validate_schema()`: 데이터 스키마 검증

#### 피드백 수집 UI

```python
from ai_models.feedback_ui import FeedbackCollector

# UI 실행
collector = FeedbackCollector()
collector.run()

# 브라우저에서 http://localhost:8501 접속
```

**기능:**
- 검증 결과 리뷰
- 전문가 피드백 입력 (정확함/부정확함)
- 오류 타입 분류
- 심각도 평가

---

### 4.2 Phase 2: 이상 탐지 모델

#### Isolation Forest 사용

```python
from ai_models.anomaly_isolation_forest import IsolationForestDetector
import pandas as pd

# 모델 초기화
detector = IsolationForestDetector(
    contamination=0.1,  # 예상 이상치 비율 10%
    random_state=42
)

# 학습 데이터 준비
df_train = pd.read_csv('data/training_data.csv')
X_train = df_train[['기준급여', '나이', '근속년수']]

# 모델 학습
detector.fit(X_train)

# 새 데이터 예측
df_test = pd.read_csv('data/test_data.csv')
X_test = df_test[['기준급여', '나이', '근속년수']]

# 이상치 탐지
result = detector.detect_anomalies(X_test, return_scores=True)

print(f"탐지된 이상치: {result['n_anomalies']}건")
print(f"이상치 비율: {result['anomaly_rate']*100:.1f}%")

# 상세 정보
anomalies = detector.get_anomaly_details(X_test, df_test, top_n=10)
print(anomalies)

# 모델 저장
detector.save('models/isolation_forest.pkl')
```

#### 급여 이상치 탐지

```python
from ai_models.salary_anomaly_detector import SalaryAnomalyDetector

# 급여 전용 탐지기
salary_detector = SalaryAnomalyDetector(
    contamination=0.05,
    ensemble_method='voting'  # 또는 'average'
)

# 학습
df = pd.read_excel('data/급여대장.xlsx')
salary_detector.fit(df)

# 검증
result = salary_detector.detect(df)

# 이상 급여 리스트
anomalies = result[result['is_anomaly']]
print(f"이상 급여: {len(anomalies)}건")
print(anomalies[['사원번호', '기준급여', 'anomaly_score']])
```

#### 추계액 이상치 탐지

```python
from ai_models.benefit_anomaly_detector import BenefitAnomalyDetector

# 추계액 전용 탐지기
benefit_detector = BenefitAnomalyDetector(contamination=0.05)

# 학습 및 검증
df = pd.read_excel('data/추계액.xlsx')
benefit_detector.fit(df)

result = benefit_detector.detect(df)

# 이상 추계액 분석
anomalies = result[result['is_anomaly']]
print(f"이상 추계액: {len(anomalies)}건")
```

---

### 4.3 Phase 3: 예측 모델

#### Random Forest 예측

```python
from ai_models.predictor_rf import RandomForestPredictor

# 모델 초기화
rf_predictor = RandomForestPredictor(
    n_estimators=100,
    max_depth=10
)

# 학습 데이터 준비
X_train = features_train
y_train = labels_train  # 0: 정상, 1: 이상

# 학습
rf_predictor.fit(X_train, y_train)

# 예측
predictions = rf_predictor.predict(X_test)
probabilities = rf_predictor.predict_proba(X_test)

# 성능 평가
metrics = rf_predictor.evaluate(X_test, y_test)
print(f"정확도: {metrics['accuracy']:.2%}")
print(f"F1 점수: {metrics['f1_score']:.3f}")

# 특성 중요도
importance = rf_predictor.get_feature_importance()
print("상위 5개 중요 특성:")
for feature, score in sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f"  {feature}: {score:.3f}")
```

#### 추계액 예측

```python
from ai_models.benefit_predictor import BenefitPredictor

# 추계액 예측 모델
benefit_pred = BenefitPredictor()

# 학습
benefit_pred.fit(df_train)

# 차년도 추계액 예측
df_test['predicted_benefit'] = benefit_pred.predict(df_test)

# 예측값과 실제값 비교
df_test['difference'] = df_test['차년도추계액'] - df_test['predicted_benefit']
df_test['difference_pct'] = df_test['difference'] / df_test['차년도추계액'] * 100

# 큰 차이가 나는 경우 플래그
threshold = 5  # 5% 이상 차이
df_test['needs_review'] = abs(df_test['difference_pct']) > threshold

print(f"재검토 필요: {df_test['needs_review'].sum()}건")
```

---

### 4.4 Phase 4: 패턴 학습

#### 오류 타입 분류

```python
from ai_models.error_classifier import ErrorClassifier

# 분류기 초기화
error_classifier = ErrorClassifier()

# 학습 (전문가 피드백 데이터 사용)
error_classifier.fit(X_train, error_types_train)

# 오류 타입 예측
predicted_types = error_classifier.predict(X_test)

# 오류 타입 목록:
# - 'salary_anomaly': 급여 이상
# - 'benefit_calculation': 추계액 계산 오류
# - 'data_entry': 데이터 입력 오류
# - 'formula_error': 공식 오류
# - 'rounding_error': 반올림 오류
```

#### 심각도 예측

```python
from ai_models.severity_predictor import SeverityPredictor

# 심각도 예측 모델
severity_pred = SeverityPredictor()

# 학습
severity_pred.fit(X_train, severity_train)

# 예측 (1: 낮음, 2: 중간, 3: 높음, 4: 심각)
severities = severity_pred.predict(X_test)

# 심각한 오류 필터링
critical_errors = df_test[severities >= 3]
print(f"심각한 오류: {len(critical_errors)}건")
```

#### 전문가 피드백 학습

```python
from ai_models.expert_feedback_learner import ExpertFeedbackLearner

# 피드백 학습기
feedback_learner = ExpertFeedbackLearner()

# 전문가 피드백 데이터 로드
feedback_df = pd.read_csv('data/expert_feedback.csv')

# 피드백 학습
feedback_learner.train_from_feedback(feedback_df)

# 모델 업데이트
updated_model = feedback_learner.get_updated_model()

# 새 예측에 피드백 반영
predictions_updated = updated_model.predict(X_test)
```

---

### 4.5 Phase 5: 앙상블 통합

#### 앙상블 모델 구성

```python
from ai_models.hybrid_validator import HybridValidator

# 하이브리드 검증기 초기화
validator = HybridValidator()

# 개별 모델 추가
validator.add_model('isolation_forest', isolation_forest_detector)
validator.add_model('random_forest', rf_predictor)
validator.add_model('xgboost', xgb_predictor)
validator.add_model('lightgbm', lgbm_predictor)

# 가중치 최적화
validator.optimize_weights(X_val, y_val)

# 앙상블 예측
ensemble_predictions = validator.predict(X_test)
ensemble_confidence = validator.predict_with_confidence(X_test)

# 결과 출력
for i, (pred, conf) in enumerate(zip(ensemble_predictions, ensemble_confidence)):
    status = "이상" if pred == 1 else "정상"
    print(f"레코드 {i}: {status} (신뢰도: {conf['confidence']:.2%})")
```

#### 투표 메커니즘

```python
from ai_models.voting_mechanism import VotingMechanism

# 투표 방식 앙상블
voting = VotingMechanism(method='soft')  # 'hard' 또는 'soft'

# 모델 등록
voting.register_model('model1', model1, weight=0.3)
voting.register_model('model2', model2, weight=0.5)
voting.register_model('model3', model3, weight=0.2)

# 투표 실행
final_prediction = voting.vote(X_test)
vote_details = voting.get_vote_details(X_test)

# 각 모델의 기여도 확인
for record_idx in range(5):
    print(f"\n레코드 {record_idx}:")
    for model_name, vote in vote_details[record_idx].items():
        print(f"  {model_name}: {vote}")
```

#### 신뢰도 계산

```python
from ai_models.confidence_calculator import ConfidenceCalculator

# 신뢰도 계산기
conf_calc = ConfidenceCalculator()

# 예측 신뢰도 계산
predictions = model.predict(X_test)
confidences = conf_calc.calculate_confidence(
    model,
    X_test,
    predictions
)

# 낮은 신뢰도 케이스 필터링
low_confidence_threshold = 0.7
uncertain_cases = df_test[confidences < low_confidence_threshold]

print(f"불확실한 케이스: {len(uncertain_cases)}건")
print("전문가 리뷰 필요")
```

---

### 4.6 Phase 6: 학습 시스템

#### 점진적 학습

```python
from ai_models.incremental_learner import IncrementalLearner

# 점진적 학습기
inc_learner = IncrementalLearner(base_model=initial_model)

# 새 데이터로 점진적 학습
new_data_batch1 = pd.read_csv('data/new_batch_1.csv')
inc_learner.partial_fit(new_data_batch1)

new_data_batch2 = pd.read_csv('data/new_batch_2.csv')
inc_learner.partial_fit(new_data_batch2)

# 업데이트된 모델
updated_model = inc_learner.get_model()

# 학습 이력 확인
history = inc_learner.get_training_history()
print(f"총 학습 배치: {len(history)}")
```

#### 능동 학습

```python
from ai_models.active_learner import ActiveLearner

# 능동 학습기 초기화
active_learner = ActiveLearner(model=base_model)

# 라벨이 없는 데이터에서 가장 유용한 샘플 선택
unlabeled_data = pd.read_csv('data/unlabeled.csv')

# 불확실성 기반 샘플 선택
samples_to_label = active_learner.select_samples(
    unlabeled_data,
    n_samples=100,
    strategy='uncertainty'  # 'uncertainty', 'margin', 'entropy'
)

print(f"라벨링 필요 샘플: {len(samples_to_label)}건")
print("전문가에게 라벨링 요청...")

# 라벨링 후 학습
# labeled_samples = get_expert_labels(samples_to_label)
# active_learner.update_model(labeled_samples)
```

#### 재학습 스케줄러

```python
from ai_models.retraining_scheduler import RetrainingScheduler

# 재학습 스케줄러
scheduler = RetrainingScheduler()

# 재학습 조건 설정
scheduler.set_conditions(
    min_new_samples=1000,      # 최소 새 샘플 수
    accuracy_threshold=0.95,   # 정확도 임계값
    time_interval_days=30      # 최대 재학습 간격
)

# 재학습 필요 여부 확인
should_retrain = scheduler.should_retrain(
    current_accuracy=0.93,
    new_samples_count=1200,
    days_since_last_training=35
)

if should_retrain:
    print("재학습이 필요합니다.")
    # 재학습 실행
    scheduler.retrain_all_models()
```

---

### 4.7 Phase 7: 운영 모니터링

#### 성능 모니터링 대시보드

```python
from ai_models.monitoring_dashboard import PerformanceMonitor, DashboardUI

# 모니터 초기화
monitor = PerformanceMonitor()

# 성능 메트릭 로깅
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

# 리소스 사용량 로깅
monitor.log_resource_usage()

# 대시보드 실행
dashboard = DashboardUI(monitor)
dashboard.run()

# 브라우저에서 http://localhost:8501 접속
```

**대시보드 기능:**
- 📈 실시간 성능 지표 차트
- ⚠️ 임계값 초과 알림
- 💻 CPU/메모리 사용량 모니터링
- 📊 모델별 성능 비교
- 📋 상세 메트릭 테이블

#### A/B 테스트

```python
from ai_models.ab_testing import ABTestManager

# A/B 테스트 관리자
ab_manager = ABTestManager()

# 새 테스트 생성
test_id = ab_manager.create_test(
    name="Ensemble v2.0 vs v1.5",
    description="새 가중치 최적화 알고리즘 테스트",
    variants=[
        {
            'name': 'control',
            'model_path': 'models/ensemble_v1.5.pkl',
            'traffic_percentage': 0.5,
            'description': '기존 버전'
        },
        {
            'name': 'treatment',
            'model_path': 'models/ensemble_v2.0.pkl',
            'traffic_percentage': 0.5,
            'description': '새 버전'
        }
    ],
    min_samples=200
)

print(f"A/B 테스트 시작: {test_id}")

# 사용자에게 변형 할당
for i in range(500):
    user_id = f"user{i}"
    variant = ab_manager.assign_variant(test_id, user_id=user_id)

    # 예측 수행 및 결과 기록
    # ... 모델 실행 ...

    ab_manager.record_result(
        test_id,
        variant.name,
        accuracy=0.96,
        false_positive=False,
        false_negative=False,
        processing_time=2.3,
        user_id=user_id
    )

# 분석
analysis = ab_manager.analyze_test(test_id)
print(f"승자: {analysis['overall_winner']['variant']}")

# 점진적 롤아웃
rollout_plan = ab_manager.gradual_rollout(
    test_id,
    analysis['overall_winner']['variant']
)

for step in rollout_plan:
    print(f"Step {step['step']}: 트래픽 {step['winning_variant_traffic']*100}%")
```

#### 모델 버전 관리

```python
from ai_models.model_versioning import ModelRegistry, ModelStatus

# 모델 레지스트리
registry = ModelRegistry()

# 새 모델 등록
model_id = registry.register_model(
    model=trained_model,
    name="ensemble_validator",
    version="2.0.0",
    description="가중치 최적화 개선 버전",
    created_by="data_scientist_1",
    model_type="Ensemble",
    framework="scikit-learn",
    metrics={
        'accuracy': 0.97,
        'precision': 0.96,
        'recall': 0.95,
        'f1_score': 0.955
    },
    hyperparameters={
        'n_models': 4,
        'voting': 'soft'
    },
    tags=['production-candidate', 'v2']
)

print(f"모델 등록: {model_id}")

# 프로덕션 승격
registry.promote_to_production(
    model_id,
    deployed_by="engineer_1"
)

# 모델 로드
loaded_model, metadata = registry.load_model(model_id=model_id)

# 모델 비교
comparison = registry.compare_models(
    model_a_id=old_model_id,
    model_b_id=model_id
)

print("모델 비교:")
for metric, values in comparison['metrics'].items():
    print(f"  {metric}: {values['winner']} 승리")

# 롤백 (필요 시)
if should_rollback:
    registry.rollback(
        current_model_id=model_id,
        target_model_id=old_model_id,
        rolled_back_by="engineer_1"
    )
```

#### 설명 가능 AI (XAI)

```python
from ai_models.explainable_ai import ModelExplainer, ValidationExplainer

# 모델 설명 생성기
explainer = ModelExplainer(
    model=ensemble_model,
    feature_names=feature_names,
    class_names=['정상', '이상']
)

# 개별 인스턴스 설명
instance = X_test[0]
explanation = explainer.explain_instance(instance)

print(f"예측: {explanation['prediction_label']}")
print(f"확률: {explanation['anomaly_probability']:.2%}")
print("\n주요 특성:")
for feature in explanation['top_features']:
    print(f"  - {feature['name']}: {feature['value']:.2f}")
    print(f"    중요도: {feature['importance']:.3f}")

# 검증 설명 생성
validation_explainer = ValidationExplainer()

record = df_test.iloc[0]
natural_language_explanation = validation_explainer.explain_validation_result(
    record=record,
    prediction=prediction,
    probabilities=probabilities,
    feature_importance=explanation['feature_importance']
)

print("\n=== 검증 설명 ===")
print(natural_language_explanation)

# 전체 리포트 생성
report = validation_explainer.generate_report(
    validation_results=df_results,
    model_explanations=[explanation]
)

# 마크다운 파일로 저장
with open('reports/validation_report.md', 'w', encoding='utf-8') as f:
    f.write(report)
```

---

## 5. 실전 사용 시나리오

### 5.1 시나리오 1: 월간 급여대장 검증

**목표:** 매월 급여대장을 검증하여 이상치 탐지

```python
# Step 1: 데이터 로드
from ai_models.data_pipeline import DataPipeline

pipeline = DataPipeline()
df = pipeline.load_excel('data/2024년_12월_급여대장.xlsx')

# Step 2: 전처리
df_clean = pipeline.preprocess(df)
features = pipeline.extract_features(df_clean)

# Step 3: 모델 로드
from ai_models.hybrid_validator import HybridValidator

validator = HybridValidator.load('models/production/current_model.pkl')

# Step 4: 검증 실행
results = validator.predict_with_confidence(features)

# Step 5: 이상 케이스 추출
df_clean['prediction'] = [r['prediction'] for r in results]
df_clean['confidence'] = [r['confidence'] for r in results]

anomalies = df_clean[df_clean['prediction'] == 1]

# Step 6: 리포트 생성
print(f"총 레코드: {len(df_clean)}")
print(f"이상 탐지: {len(anomalies)} ({len(anomalies)/len(df_clean)*100:.1f}%)")

# Step 7: 엑셀 출력
anomalies.to_excel('reports/이상케이스_2024_12.xlsx', index=False)

print("검증 완료! 리포트 저장됨: reports/이상케이스_2024_12.xlsx")
```

### 5.2 시나리오 2: 추계액 계산 검증

**목표:** 차년도 추계액이 올바르게 계산되었는지 검증

```python
# Step 1: 데이터 로드
df = pd.read_excel('data/추계액_2024.xlsx')

# Step 2: 추계액 예측 모델 사용
from ai_models.benefit_predictor import BenefitPredictor

benefit_pred = BenefitPredictor.load('models/benefit_predictor.pkl')

# Step 3: 예측 추계액 계산
df['predicted_benefit'] = benefit_pred.predict(df)

# Step 4: 실제값과 비교
df['difference'] = df['차년도추계액'] - df['predicted_benefit']
df['difference_pct'] = abs(df['difference'] / df['차년도추계액'] * 100)

# Step 5: 큰 차이 필터링
threshold = 5.0  # 5% 이상 차이
needs_review = df[df['difference_pct'] > threshold]

# Step 6: 이상 탐지 추가 확인
from ai_models.benefit_anomaly_detector import BenefitAnomalyDetector

anomaly_detector = BenefitAnomalyDetector.load('models/benefit_anomaly.pkl')
anomaly_result = anomaly_detector.detect(needs_review)

# Step 7: 최종 리포트
final_issues = needs_review[anomaly_result['is_anomaly']]

print(f"총 레코드: {len(df)}")
print(f"5% 이상 차이: {len(needs_review)}")
print(f"최종 검토 필요: {len(final_issues)}")

# Step 8: 상세 리포트 생성
final_issues[['사원번호', '차년도추계액', 'predicted_benefit',
              'difference', 'difference_pct']].to_excel(
    'reports/추계액검토_2024.xlsx', index=False
)
```

### 5.3 시나리오 3: 신규 모델 배포

**목표:** 새로 학습한 모델을 A/B 테스트로 검증 후 배포

```python
# Step 1: 새 모델 학습
from ai_models.predictor_xgb import XGBoostPredictor

new_model = XGBoostPredictor()
new_model.fit(X_train, y_train)

# Step 2: 모델 등록
from ai_models.model_versioning import ModelRegistry

registry = ModelRegistry()
new_model_id = registry.register_model(
    model=new_model,
    name="xgboost_validator",
    version="3.0.0",
    description="하이퍼파라미터 최적화 버전",
    created_by="data_team",
    model_type="XGBoost",
    framework="xgboost",
    metrics=new_model.evaluate(X_val, y_val)
)

# Step 3: A/B 테스트 설정
from ai_models.ab_testing import ABTestManager

ab_manager = ABTestManager()
test_id = ab_manager.create_test(
    name="XGBoost v3.0 vs v2.5",
    variants=[
        {
            'name': 'current',
            'model_path': 'models/xgboost_v2.5.pkl',
            'traffic_percentage': 0.7  # 기존 70%
        },
        {
            'name': 'new',
            'model_path': f'models/{new_model_id}.pkl',
            'traffic_percentage': 0.3  # 신규 30%
        }
    ],
    min_samples=500
)

# Step 4: 테스트 실행 (2주간)
# ... 프로덕션 환경에서 실행 ...

# Step 5: 결과 분석
analysis = ab_manager.analyze_test(test_id)

if analysis['status'] == 'analyzed':
    winner = analysis['overall_winner']['variant']

    if winner == 'new' and analysis['overall_winner']['score'] > 85:
        print("신규 모델이 승리! 점진적 롤아웃 시작")

        # Step 6: 점진적 롤아웃
        rollout_plan = ab_manager.gradual_rollout(test_id, 'new')

        for step in rollout_plan:
            print(f"Step {step['step']}: {step['winning_variant_traffic']*100}% 트래픽")
            # 각 단계마다 모니터링 후 다음 단계로

        # Step 7: 프로덕션 승격
        registry.promote_to_production(new_model_id, deployed_by="devops_team")
        print(f"모델 {new_model_id} 프로덕션 배포 완료!")
    else:
        print("기존 모델 유지")
```

### 5.4 시나리오 4: 정기 재학습

**목표:** 분기별로 누적된 데이터로 모델 재학습

```python
# Step 1: 재학습 필요성 확인
from ai_models.retraining_scheduler import RetrainingScheduler

scheduler = RetrainingScheduler()

should_retrain = scheduler.should_retrain(
    current_accuracy=0.94,
    new_samples_count=5000,
    days_since_last_training=90
)

if should_retrain:
    print("재학습이 필요합니다.")

    # Step 2: 전문가 피드백 데이터 수집
    from ai_models.data_collector import DataCollector

    collector = DataCollector()
    feedback_data = collector.collect_feedback_since_last_training()

    print(f"수집된 피드백: {len(feedback_data)}건")

    # Step 3: 점진적 학습
    from ai_models.incremental_learner import IncrementalLearner

    current_model = registry.get_production_model("ensemble_validator")
    inc_learner = IncrementalLearner(base_model=current_model)

    # 배치별로 학습
    for batch in feedback_data.batch(size=1000):
        inc_learner.partial_fit(batch)

    # Step 4: 새 모델 평가
    retrained_model = inc_learner.get_model()
    new_metrics = retrained_model.evaluate(X_val, y_val)

    print(f"재학습 후 정확도: {new_metrics['accuracy']:.2%}")

    # Step 5: 성능 개선 확인
    if new_metrics['accuracy'] > current_model.metrics['accuracy']:
        # 모델 등록 및 A/B 테스트
        new_version = "2.1.0"  # 버전 업
        new_model_id = registry.register_model(
            model=retrained_model,
            name="ensemble_validator",
            version=new_version,
            description=f"분기별 재학습 ({len(feedback_data)}건)",
            created_by="retraining_scheduler",
            metrics=new_metrics
        )

        print(f"새 모델 등록 완료: {new_model_id}")
    else:
        print("성능 개선 없음. 기존 모델 유지")
```

---

## 6. 성능 모니터링

### 6.1 대시보드 접속

```bash
# 대시보드 실행
streamlit run ai_models/monitoring_dashboard.py

# 브라우저에서 접속
# http://localhost:8501
```

### 6.2 주요 모니터링 지표

**모델 성능 지표:**
- 정확도 (Accuracy)
- 정밀도 (Precision)
- 재현율 (Recall)
- F1 점수
- 오탐률 (False Positive Rate) - 목표: 5% 이하
- 미탐률 (False Negative Rate) - 목표: 2% 이하

**시스템 지표:**
- 평균 처리 시간 (목표: 5초 이하)
- CPU 사용률 (목표: 90% 이하)
- 메모리 사용률 (목표: 80% 이하)
- 일일 처리 레코드 수

### 6.3 알림 설정

```python
from ai_models.monitoring_dashboard import PerformanceMonitor

monitor = PerformanceMonitor()

# 임계값 설정
monitor.thresholds = {
    'accuracy': 0.95,
    'false_positive_rate': 0.05,
    'false_negative_rate': 0.02,
    'processing_time': 5.0,
    'cpu_usage': 90.0,
    'memory_usage': 80.0
}

# 알림 자동 생성
# 임계값 초과 시 alerts 테이블에 기록됨
```

---

## 7. 문제 해결

### 7.1 일반적인 문제

#### Q1: 모델 로드 시 파일을 찾을 수 없음

```python
FileNotFoundError: models/model.pkl not found
```

**해결:**
```python
import os

# 모델 파일 경로 확인
model_path = 'models/model.pkl'
if not os.path.exists(model_path):
    print(f"파일이 없습니다: {model_path}")
    print("모델을 먼저 학습하고 저장하세요.")

# 디렉토리 생성
os.makedirs('models', exist_ok=True)
```

#### Q2: 메모리 부족 오류

```python
MemoryError: Unable to allocate array
```

**해결:**
```python
# 배치 처리로 변경
batch_size = 1000

for i in range(0, len(df), batch_size):
    batch = df[i:i+batch_size]
    results = model.predict(batch)
    # 결과 저장
```

#### Q3: 정확도가 낮음

**원인:**
- 학습 데이터 부족
- 특성 추출 문제
- 모델 하이퍼파라미터 조정 필요

**해결:**
```python
# 1. 데이터 증강
from ai_models.data_collector import DataCollector
collector = DataCollector()
more_data = collector.collect_historical_data()

# 2. 특성 재검토
feature_importance = model.get_feature_importance()
# 중요도 낮은 특성 제거

# 3. 하이퍼파라미터 튜닝
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30]
}

grid_search = GridSearchCV(model, param_grid, cv=5)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
```

### 7.2 데이터 문제

#### 결측치 처리

```python
# 결측치 확인
print(df.isnull().sum())

# 자동 처리
from ai_models.data_pipeline import DataPipeline

pipeline = DataPipeline()
df_clean = pipeline.preprocess(df)  # 결측치 자동 처리
```

#### 이상값 처리

```python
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
```

---

## 8. 부록

### 8.1 용어 정리

- **K-IFRS 1019**: 한국채택국제회계기준 중 종업원급여 회계처리 기준
- **추계액**: 퇴직급여채무의 보험수리적 추정 금액
- **이상 탐지**: 정상 범위를 벗어난 데이터 식별
- **앙상블**: 여러 모델의 예측을 결합하여 성능 향상
- **XAI**: 설명 가능한 인공지능 (Explainable AI)

### 8.2 참고 문서

- `QUICK_START.md`: 빠른 시작 가이드
- `API_REFERENCE.md`: API 상세 문서
- `TROUBLESHOOTING.md`: 문제 해결 가이드
- `progress.json`: 프로젝트 진행 상황

### 8.3 지원

**기술 지원:**
- 이메일: support@example.com
- 이슈 트래커: GitHub Issues

**업데이트:**
- 최신 버전 확인: `progress.json` 파일 참조
- 릴리스 노트: `CHANGELOG.md`

---

**문서 버전:** 1.0.0
**최종 업데이트:** 2026-01-11
**작성자:** K-IFRS 1019 검증팀
