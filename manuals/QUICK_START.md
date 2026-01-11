# K-IFRS 1019 앙상블 검증 시스템 - 빠른 시작 가이드

10분 안에 시스템을 실행하고 첫 검증을 완료하세요!

---

## 목차

1. [5분 설치](#5분-설치)
2. [첫 검증 실행](#첫-검증-실행)
3. [결과 확인](#결과-확인)
4. [다음 단계](#다음-단계)

---

## 5분 설치

### Step 1: Python 설치 확인

```bash
python --version
# Python 3.8 이상이어야 합니다
```

Python이 없다면 [python.org](https://www.python.org/downloads/)에서 다운로드하세요.

### Step 2: 필수 패키지 설치

```bash
# 한 번에 설치
pip install pandas numpy scikit-learn xgboost lightgbm streamlit plotly joblib psutil xlrd openpyxl
```

또는 requirements.txt 사용:

```bash
pip install -r requirements.txt
```

### Step 3: 폴더 생성

```bash
# Windows
mkdir data models logs reports

# Linux/Mac
mkdir -p data models logs reports
```

완료! 이제 시스템을 사용할 준비가 되었습니다.

---

## 첫 검증 실행

### 예제 1: 급여 이상치 탐지 (3분)

#### 1-1. 샘플 데이터 준비

엑셀 파일을 `data/급여대장.xlsx`에 저장하세요.

**필수 컬럼:**
- `사원번호`
- `기준급여`
- `나이`
- `근속년수`

#### 1-2. 스크립트 실행

`quick_validation.py` 파일을 생성:

```python
"""
급여 이상치 빠른 검증
"""

import pandas as pd
from ai_models.salary_anomaly_detector import SalaryAnomalyDetector

# 1. 데이터 로드
print("데이터 로드 중...")
df = pd.read_excel('data/급여대장.xlsx')
print(f"총 {len(df)}건 로드됨")

# 2. 이상 탐지 모델 초기화
print("\n모델 초기화 중...")
detector = SalaryAnomalyDetector(contamination=0.05)

# 3. 학습
print("모델 학습 중...")
detector.fit(df)

# 4. 검증
print("\n검증 실행 중...")
result = detector.detect(df)

# 5. 결과 출력
anomalies = result[result['is_anomaly']]
print(f"\n✅ 검증 완료!")
print(f"   - 총 레코드: {len(df)}건")
print(f"   - 이상 탐지: {len(anomalies)}건 ({len(anomalies)/len(df)*100:.1f}%)")

# 6. 이상 케이스 저장
if len(anomalies) > 0:
    anomalies.to_excel('reports/급여_이상케이스.xlsx', index=False)
    print(f"\n📊 상세 리포트: reports/급여_이상케이스.xlsx")

    # 상위 5개 출력
    print("\n🔍 상위 5개 이상 케이스:")
    print(anomalies[['사원번호', '기준급여', 'anomaly_score']].head())
else:
    print("\n✨ 이상 케이스가 없습니다!")

# 7. 모델 저장
detector.save('models/salary_detector.pkl')
print("\n💾 모델 저장: models/salary_detector.pkl")
```

#### 1-3. 실행

```bash
python quick_validation.py
```

**예상 출력:**

```
데이터 로드 중...
총 100건 로드됨

모델 초기화 중...
모델 학습 중...
Isolation Forest 학습 시작...
  - 데이터 크기: (100, 8)
  - 특성 개수: 8
  - 예상 이상치 비율: 5.0%
✅ 학습 완료!

LOF 학습 중...
✅ 학습 완료!

검증 실행 중...

✅ 검증 완료!
   - 총 레코드: 100건
   - 이상 탐지: 5건 (5.0%)

📊 상세 리포트: reports/급여_이상케이스.xlsx

🔍 상위 5개 이상 케이스:
   사원번호      기준급여  anomaly_score
0  E001    150000000         -0.234
1  E045     15000000         -0.189
2  E078     98000000         -0.156
3  E023    120000000         -0.142
4  E067     12000000         -0.138

💾 모델 저장: models/salary_detector.pkl
```

---

### 예제 2: 추계액 검증 (3분)

#### 2-1. 데이터 준비

엑셀 파일을 `data/추계액.xlsx`에 저장하세요.

**필수 컬럼:**
- `사원번호`
- `당년도추계액`
- `차년도추계액`
- `기준급여`
- `근속년수`

#### 2-2. 스크립트 실행

`benefit_validation.py` 파일 생성:

```python
"""
추계액 빠른 검증
"""

import pandas as pd
from ai_models.benefit_anomaly_detector import BenefitAnomalyDetector

# 1. 데이터 로드
print("데이터 로드 중...")
df = pd.read_excel('data/추계액.xlsx')
print(f"총 {len(df)}건 로드됨")

# 2. 이상 탐지
print("\n모델 초기화 및 학습 중...")
detector = BenefitAnomalyDetector(contamination=0.05)
detector.fit(df)

# 3. 검증
print("검증 실행 중...")
result = detector.detect(df)

# 4. 결과
anomalies = result[result['is_anomaly']]
print(f"\n✅ 검증 완료!")
print(f"   - 이상 추계액: {len(anomalies)}건")

# 5. 저장
if len(anomalies) > 0:
    anomalies.to_excel('reports/추계액_이상케이스.xlsx', index=False)
    print(f"   - 리포트: reports/추계액_이상케이스.xlsx")

    # 증가율 분석
    if '당년도추계액' in df.columns and '차년도추계액' in df.columns:
        anomalies['증가율'] = (
            (anomalies['차년도추계액'] - anomalies['당년도추계액']) /
            anomalies['당년도추계액'] * 100
        )

        print("\n📈 이상 증가율:")
        for _, row in anomalies.head().iterrows():
            print(f"   {row['사원번호']}: {row['증가율']:.1f}%")

# 6. 모델 저장
detector.save('models/benefit_detector.pkl')
print("\n💾 모델 저장 완료")
```

#### 2-3. 실행

```bash
python benefit_validation.py
```

---

### 예제 3: 대시보드 실행 (1분)

실시간 모니터링 대시보드를 실행하세요.

```bash
# 대시보드 실행
streamlit run ai_models/monitoring_dashboard.py
```

브라우저가 자동으로 열립니다: `http://localhost:8501`

**대시보드 기능:**
- 📊 실시간 성능 지표
- 📈 모델별 정확도 추이
- ⚠️ 알림 및 경고
- 💻 시스템 리소스 모니터링

---

## 결과 확인

### 엑셀 리포트

검증 결과는 `reports/` 폴더에 자동 저장됩니다:

```
reports/
├── 급여_이상케이스.xlsx
├── 추계액_이상케이스.xlsx
└── validation_report.md
```

### 엑셀 파일 열기

```bash
# Windows
start reports\급여_이상케이스.xlsx

# Mac
open reports/급여_이상케이스.xlsx

# Linux
xdg-open reports/급여_이상케이스.xlsx
```

### 리포트 내용

이상 케이스 엑셀에는 다음 정보가 포함됩니다:

| 컬럼 | 설명 |
|------|------|
| `사원번호` | 직원 식별자 |
| `기준급여` | 급여 금액 |
| `anomaly_score` | 이상 점수 (낮을수록 이상) |
| `is_anomaly` | 이상 여부 (True/False) |
| `reason` | 이상 이유 (주요 특성) |

---

## 다음 단계

### 1. 전체 시스템 활용

더 많은 기능을 사용하려면 전체 매뉴얼을 참고하세요:

```bash
# 전체 매뉴얼 열기
# USER_MANUAL.md 파일 참조
```

**주요 기능:**
- 🎯 **예측 모델**: 추계액 예측 및 비교
- 🧠 **패턴 학습**: 오류 타입 자동 분류
- 🔄 **앙상블**: 여러 모델 결합으로 정확도 향상
- 📊 **XAI**: 검증 결과 설명

### 2. 모델 성능 개선

#### 2-1. 더 많은 데이터로 학습

```python
# 여러 월의 데이터 결합
df_jan = pd.read_excel('data/1월_급여.xlsx')
df_feb = pd.read_excel('data/2월_급여.xlsx')
df_mar = pd.read_excel('data/3월_급여.xlsx')

df_all = pd.concat([df_jan, df_feb, df_mar], ignore_index=True)

# 더 많은 데이터로 재학습
detector.fit(df_all)
```

#### 2-2. 전문가 피드백 반영

```python
from ai_models.expert_feedback_learner import ExpertFeedbackLearner

# 피드백 데이터 준비
feedback_df = pd.read_csv('data/expert_feedback.csv')

# 피드백 학습
feedback_learner = ExpertFeedbackLearner()
feedback_learner.train_from_feedback(feedback_df)

# 업데이트된 모델
improved_model = feedback_learner.get_updated_model()
```

### 3. 프로덕션 배포

#### 3-1. 배치 처리 스크립트

```python
"""
야간 배치 검증 스크립트
"""

import schedule
import time
from datetime import datetime

def daily_validation():
    print(f"\n[{datetime.now()}] 일일 검증 시작")

    # 데이터 로드
    df = pd.read_excel('data/daily_salary.xlsx')

    # 검증
    detector = SalaryAnomalyDetector.load('models/salary_detector.pkl')
    result = detector.detect(df)

    # 리포트 저장
    date_str = datetime.now().strftime('%Y%m%d')
    result.to_excel(f'reports/validation_{date_str}.xlsx', index=False)

    print(f"[{datetime.now()}] 검증 완료")

# 매일 오전 2시 실행
schedule.every().day.at("02:00").do(daily_validation)

while True:
    schedule.run_pending()
    time.sleep(60)
```

#### 3-2. API 서버 구축

```python
"""
FastAPI 검증 서버
"""

from fastapi import FastAPI, File, UploadFile
import pandas as pd
from io import BytesIO

app = FastAPI()

# 모델 로드
detector = SalaryAnomalyDetector.load('models/salary_detector.pkl')

@app.post("/validate")
async def validate_salary(file: UploadFile = File(...)):
    # 엑셀 파일 읽기
    contents = await file.read()
    df = pd.read_excel(BytesIO(contents))

    # 검증
    result = detector.detect(df)

    # 결과 반환
    anomalies = result[result['is_anomaly']]

    return {
        "total_records": len(df),
        "anomalies_detected": len(anomalies),
        "anomaly_rate": len(anomalies) / len(df),
        "anomaly_details": anomalies.to_dict('records')
    }

# 실행: uvicorn api_server:app --reload
```

### 4. 고급 기능 활용

#### 앙상블 모델

여러 모델을 결합하여 정확도를 높이세요:

```python
from ai_models.hybrid_validator import HybridValidator

validator = HybridValidator()

# 여러 모델 추가
validator.add_model('isolation_forest', if_detector)
validator.add_model('random_forest', rf_predictor)
validator.add_model('xgboost', xgb_predictor)

# 최적 가중치 자동 계산
validator.optimize_weights(X_val, y_val)

# 앙상블 예측
ensemble_result = validator.predict_with_confidence(X_test)
```

#### A/B 테스트

새 모델의 성능을 안전하게 검증:

```python
from ai_models.ab_testing import ABTestManager

ab_manager = ABTestManager()

# 테스트 생성
test_id = ab_manager.create_test(
    name="New Model Test",
    variants=[
        {'name': 'current', 'model_path': 'models/current.pkl', 'traffic_percentage': 0.7},
        {'name': 'new', 'model_path': 'models/new.pkl', 'traffic_percentage': 0.3}
    ]
)

# 결과 분석
analysis = ab_manager.analyze_test(test_id)
print(f"승자: {analysis['overall_winner']['variant']}")
```

---

## 유용한 명령어

### 모델 관리

```bash
# 모델 목록
ls models/

# 모델 정보 확인
python -c "import joblib; model = joblib.load('models/salary_detector.pkl'); print(model.get_training_summary())"

# 모델 삭제
rm models/old_model.pkl
```

### 데이터 관리

```bash
# 데이터 백업
cp data/급여대장.xlsx data/backups/급여대장_20240101.xlsx

# 리포트 아카이브
tar -czf reports_archive_2024.tar.gz reports/
```

### 로그 확인

```bash
# 최근 로그 보기
tail -n 50 logs/validation.log

# 오류만 필터링
grep "ERROR" logs/validation.log
```

---

## 문제 해결

### 문제 1: 패키지 설치 오류

```bash
# pip 업그레이드
python -m pip install --upgrade pip

# 패키지 재설치
pip install --force-reinstall pandas numpy scikit-learn
```

### 문제 2: 메모리 부족

```python
# 배치 처리로 변경
batch_size = 1000

for i in range(0, len(df), batch_size):
    batch = df[i:i+batch_size]
    result = detector.detect(batch)
    # 결과 저장
```

### 문제 3: 정확도가 낮음

```python
# contamination 값 조정 (예상 이상치 비율)
detector = SalaryAnomalyDetector(
    contamination=0.10  # 5%에서 10%로 증가
)

# 또는 더 많은 데이터로 학습
```

더 많은 문제 해결은 `TROUBLESHOOTING.md`를 참조하세요.

---

## 추가 리소스

- 📖 **전체 매뉴얼**: `USER_MANUAL.md`
- 🔧 **API 문서**: `API_REFERENCE.md`
- 🐛 **문제 해결**: `TROUBLESHOOTING.md`
- 📊 **진행 상황**: `progress.json`

---

## 도움이 필요하신가요?

**이메일**: support@example.com
**GitHub Issues**: [프로젝트 저장소]

---

**버전:** 1.0.0
**최종 업데이트:** 2026-01-11

축하합니다! K-IFRS 1019 앙상블 검증 시스템을 성공적으로 시작했습니다. 🎉
