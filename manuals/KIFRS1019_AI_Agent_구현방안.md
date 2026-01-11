# K-IFRS 1019 데이터 검증 AI Agent 구현 방안

## 1. Agent 아키텍처 설계

### 1.1 전체 구조
```
┌─────────────────────────────────────────────────────┐
│            사용자 인터페이스 (UI)                    │
│  - 파일 업로드                                       │
│  - 검증 결과 대시보드                                │
│  - 오류 수정 가이드                                  │
└──────────────────┬──────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────┐
│         AI Agent 오케스트레이터                      │
│  - 검증 워크플로우 관리                              │
│  - 병렬 처리 조정                                    │
│  - 결과 집계                                         │
└──────────────────┬──────────────────────────────────┘
                   │
    ┌──────────────┼──────────────┐
    │              │              │
┌───▼────┐   ┌────▼────┐   ┌────▼────┐
│ Agent  │   │ Agent   │   │ Agent   │
│  #1    │   │  #2     │   │  #3     │
│구조검증│   │품질검증 │   │교차검증 │
└───┬────┘   └────┬────┘   └────┬────┘
    │              │              │
┌───▼──────────────▼──────────────▼────┐
│       지식 베이스 (Knowledge Base)     │
│  - K-IFRS 1019 규정                  │
│  - 검증 규칙                          │
│  - 오류 패턴                          │
│  - 수정 템플릿                        │
└───────────────────┬───────────────────┘
                    │
┌───────────────────▼───────────────────┐
│    학습 모듈 (Learning Module)        │
│  - 피드백 수집                         │
│  - 패턴 학습                           │
│  - 규칙 업데이트                       │
└───────────────────────────────────────┘
```

---

## 2. Agent 세부 설계

### 2.1 Agent #1: 구조 검증 Agent

**역할:**
- 파일 구조 검증
- 시트 존재 여부
- 필수 컬럼 존재 여부
- 데이터 타입 검증

**기술 스택:**
```python
- pandas: 데이터 로드 및 분석
- openpyxl: Excel 파일 처리
- xlrd: .xls 파일 읽기
```

**핵심 로직:**
```python
class StructureValidator:
    def __init__(self, file_path):
        self.file_path = file_path
        self.workbook = None
        self.required_sheets = [
            'feedback_send',
            '재직자명부_시스템input',
            '퇴직자명부_시스템input',
            '추계액검증',
            '(1-1) self-checklist',
            '(1-2) 기초자료_퇴직급여',
            '(2-2) 재직자 명부',
            '(2-3) 퇴직자 및 DC전환자 명부'
        ]
    
    def validate_file_format(self):
        """파일 형식 검증"""
        pass
    
    def validate_sheets(self):
        """시트 존재 여부 검증"""
        pass
    
    def validate_columns(self, sheet_name):
        """필수 컬럼 검증"""
        column_schema = {
            '(2-2) 재직자 명부': [
                '사원번호', '생년월일', '성별', '입사일자',
                '기준급여', '당년도\n퇴직금추계액', '차년도\n퇴직금추계액',
                '종업원 구분\n(1:직원, 3:임원, \n4:계약직)'
            ]
        }
        return self._check_columns(sheet_name, column_schema)
```

---

### 2.2 Agent #2: 품질 검증 Agent

**역할:**
- 데이터 품질 검증
- NULL 값 체크
- 데이터 범위 검증
- 형식 검증

**핵심 로직:**
```python
class QualityValidator:
    def __init__(self, dataframe):
        self.df = dataframe
        self.errors = []
        self.warnings = []
    
    def validate_required_fields(self):
        """필수 항목 NULL 체크"""
        required_cols = ['사원번호', '생년월일', '성별', '입사일자', '기준급여']
        for col in required_cols:
            null_count = self.df[col].isnull().sum()
            if null_count > 0:
                self.errors.append({
                    'severity': 'CRITICAL',
                    'column': col,
                    'message': f'{col}에 {null_count}건의 NULL 값 존재'
                })
    
    def validate_date_format(self):
        """날짜 형식 검증 (YYYYMMDD)"""
        date_cols = ['생년월일', '입사일자', '중간정산기준일']
        for col in date_cols:
            invalid_dates = self.df[
                ~self.df[col].astype(str).str.match(r'^\d{8}$')
            ]
            if len(invalid_dates) > 0:
                self.errors.append({
                    'severity': 'CRITICAL',
                    'column': col,
                    'rows': invalid_dates.index.tolist(),
                    'message': f'{col} 형식 오류 (YYYYMMDD 필요)'
                })
    
    def validate_number_range(self):
        """숫자 범위 검증"""
        # 성별: 1 또는 2
        invalid_gender = self.df[~self.df['성별'].isin([1, 2])]
        if len(invalid_gender) > 0:
            self.errors.append({
                'severity': 'HIGH',
                'column': '성별',
                'rows': invalid_gender.index.tolist(),
                'message': '성별은 1(남) 또는 2(여)만 가능'
            })
        
        # 기준급여: 양수
        invalid_salary = self.df[self.df['기준급여'] <= 0]
        if len(invalid_salary) > 0:
            self.errors.append({
                'severity': 'HIGH',
                'column': '기준급여',
                'rows': invalid_salary.index.tolist(),
                'message': '기준급여는 0보다 커야 함'
            })
    
    def validate_logic(self):
        """논리적 검증"""
        # 차년도 추계액 >= 당년도 추계액
        invalid_logic = self.df[
            self.df['차년도\n퇴직금추계액'] < self.df['당년도\n퇴직금추계액']
        ]
        if len(invalid_logic) > 0:
            self.errors.append({
                'severity': 'HIGH',
                'column': '퇴직금추계액',
                'rows': invalid_logic.index.tolist(),
                'message': '차년도 추계액이 당년도 추계액보다 작음'
            })
```

---

### 2.3 Agent #3: 교차 검증 Agent

**역할:**
- 시트 간 데이터 정합성
- 계산 검증
- 통계적 이상치 탐지

**핵심 로직:**
```python
class CrossValidator:
    def __init__(self, sheets_dict):
        self.sheets = sheets_dict
        self.inconsistencies = []
    
    def validate_cross_sheet(self):
        """시트 간 정합성 검증"""
        # 재직자명부_시스템input vs (2-2)재직자명부
        system_df = self.sheets['재직자명부_시스템input']
        manual_df = self.sheets['(2-2) 재직자 명부']
        
        # 사원번호 교집합
        system_ids = set(system_df['사원번호'])
        manual_ids = set(manual_df['사원번호'])
        
        only_in_system = system_ids - manual_ids
        only_in_manual = manual_ids - system_ids
        
        if only_in_system:
            self.inconsistencies.append({
                'type': 'CROSS_SHEET',
                'message': f'시스템input에만 존재: {len(only_in_system)}건'
            })
    
    def validate_calculation(self):
        """추계액 계산 검증"""
        df = self.sheets['(2-2) 재직자 명부']
        
        # 근속년수 계산
        df['근속년수'] = (
            pd.to_datetime('20221231', format='%Y%m%d') - 
            pd.to_datetime(df['입사일자'], format='%Y%m%d')
        ).dt.days / 365
        
        # 예상 당년도 추계액 = 기준급여 × 근속년수 × 30/365
        df['예상추계액'] = df['기준급여'] * df['근속년수'] * (30/365)
        
        # 실제값과 비교 (±10% 허용)
        df['차이율'] = abs(
            df['당년도\n퇴직금추계액'] - df['예상추계액']
        ) / df['예상추계액']
        
        outliers = df[df['차이율'] > 0.1]
        if len(outliers) > 0:
            self.inconsistencies.append({
                'type': 'CALCULATION',
                'severity': 'MEDIUM',
                'rows': outliers.index.tolist(),
                'message': '추계액 계산값 이상치 탐지'
            })
    
    def validate_statistics(self):
        """통계적 이상치 탐지"""
        df = self.sheets['(2-2) 재직자 명부']
        
        # 기준급여 Z-score
        z_scores = np.abs(stats.zscore(df['기준급여'].dropna()))
        outliers = df[z_scores > 3]
        
        if len(outliers) > 0:
            self.inconsistencies.append({
                'type': 'STATISTICAL',
                'severity': 'LOW',
                'rows': outliers.index.tolist(),
                'message': '기준급여 통계적 이상치 (Z-score > 3)'
            })
```

---

## 3. 학습 메커니즘 설계

### 3.1 학습 데이터 수집

**피드백 유형:**
```python
class FeedbackCollector:
    def __init__(self):
        self.feedback_db = []
    
    def collect_validation_feedback(self, 
                                    file_id, 
                                    error_id, 
                                    user_action):
        """검증 결과에 대한 사용자 피드백"""
        feedback = {
            'timestamp': datetime.now(),
            'file_id': file_id,
            'error_id': error_id,
            'error_type': error_id.split('_')[0],
            'user_action': user_action,  # 'confirmed', 'false_positive', 'corrected'
            'correction_method': None
        }
        self.feedback_db.append(feedback)
    
    def collect_correction_pattern(self,
                                   error_type,
                                   original_value,
                                   corrected_value,
                                   correction_method):
        """수정 패턴 학습"""
        pattern = {
            'error_type': error_type,
            'original': original_value,
            'corrected': corrected_value,
            'method': correction_method,
            'frequency': 1
        }
        return pattern
```

### 3.2 패턴 학습 알고리즘

**1. 오류 패턴 학습:**
```python
class ErrorPatternLearner:
    def __init__(self):
        self.patterns = {}
        self.confidence_threshold = 0.8
    
    def learn_from_feedback(self, feedback_history):
        """피드백으로부터 패턴 학습"""
        # False Positive 패턴 학습
        false_positives = [
            f for f in feedback_history 
            if f['user_action'] == 'false_positive'
        ]
        
        # 빈도수 기반 패턴 추출
        pattern_freq = defaultdict(int)
        for fp in false_positives:
            pattern_key = (
                fp['error_type'],
                fp.get('data_pattern')
            )
            pattern_freq[pattern_key] += 1
        
        # 신뢰도 계산
        total_count = len(feedback_history)
        for pattern, count in pattern_freq.items():
            confidence = count / total_count
            if confidence >= self.confidence_threshold:
                self.patterns[pattern] = {
                    'confidence': confidence,
                    'action': 'skip_validation'
                }
    
    def apply_learned_patterns(self, error):
        """학습된 패턴 적용"""
        pattern_key = (
            error['error_type'],
            error.get('data_pattern')
        )
        
        if pattern_key in self.patterns:
            pattern = self.patterns[pattern_key]
            if pattern['confidence'] >= self.confidence_threshold:
                return False  # 검증 스킵
        return True  # 검증 수행
```

**2. 수정 제안 학습:**
```python
class CorrectionSuggester:
    def __init__(self):
        self.correction_rules = {}
    
    def learn_correction_patterns(self, correction_history):
        """수정 패턴 학습"""
        for correction in correction_history:
            error_type = correction['error_type']
            
            if error_type not in self.correction_rules:
                self.correction_rules[error_type] = []
            
            rule = {
                'original_pattern': correction['original'],
                'correction_pattern': correction['corrected'],
                'method': correction['method'],
                'frequency': 1
            }
            
            # 기존 규칙 업데이트 또는 신규 추가
            existing = next(
                (r for r in self.correction_rules[error_type] 
                 if r['original_pattern'] == rule['original_pattern']),
                None
            )
            
            if existing:
                existing['frequency'] += 1
            else:
                self.correction_rules[error_type].append(rule)
    
    def suggest_correction(self, error):
        """수정 제안"""
        error_type = error['error_type']
        
        if error_type in self.correction_rules:
            # 빈도수 기준 정렬
            rules = sorted(
                self.correction_rules[error_type],
                key=lambda x: x['frequency'],
                reverse=True
            )
            
            # 상위 3개 제안
            return rules[:3]
        return []
```

**3. 강화학습 기반 검증 우선순위 최적화:**
```python
class ValidationPrioritizer:
    def __init__(self):
        self.priority_weights = defaultdict(lambda: 0.5)
        self.learning_rate = 0.1
    
    def update_priority(self, error_type, found_actual_error):
        """검증 우선순위 업데이트"""
        # Q-learning 방식
        reward = 1 if found_actual_error else -0.1
        
        current_weight = self.priority_weights[error_type]
        self.priority_weights[error_type] = (
            current_weight + 
            self.learning_rate * (reward - current_weight)
        )
    
    def get_validation_order(self, error_types):
        """검증 순서 결정"""
        return sorted(
            error_types,
            key=lambda x: self.priority_weights[x],
            reverse=True
        )
```

### 3.3 지식 베이스 업데이트

**자동 규칙 업데이트:**
```python
class KnowledgeBaseUpdater:
    def __init__(self, knowledge_base):
        self.kb = knowledge_base
        self.update_threshold = 10  # 최소 피드백 수
    
    def update_validation_rules(self, learned_patterns):
        """검증 규칙 자동 업데이트"""
        for pattern, info in learned_patterns.items():
            if info['frequency'] >= self.update_threshold:
                # 새로운 예외 규칙 추가
                self.kb['exception_rules'][pattern] = {
                    'confidence': info['confidence'],
                    'created_at': datetime.now(),
                    'source': 'learned'
                }
    
    def version_control(self):
        """지식 베이스 버전 관리"""
        version = {
            'version': f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'rules_count': len(self.kb['exception_rules']),
            'timestamp': datetime.now()
        }
        self.kb['versions'].append(version)
```

---

## 4. Agent 통합 워크플로우

```python
class KIFRS1019ValidationAgent:
    def __init__(self):
        self.structure_validator = StructureValidator()
        self.quality_validator = QualityValidator()
        self.cross_validator = CrossValidator()
        self.pattern_learner = ErrorPatternLearner()
        self.suggester = CorrectionSuggester()
        self.prioritizer = ValidationPrioritizer()
    
    async def validate_file(self, file_path):
        """파일 검증 메인 워크플로우"""
        results = {
            'structure': None,
            'quality': None,
            'cross': None,
            'overall_score': 0
        }
        
        # 1단계: 구조 검증
        print("1단계: 구조 검증 시작...")
        results['structure'] = await self.structure_validator.validate(file_path)
        if results['structure']['critical_errors'] > 0:
            return self._generate_report(results, status='FAILED')
        
        # 2단계: 품질 검증
        print("2단계: 품질 검증 시작...")
        sheets = self._load_sheets(file_path)
        
        # 학습된 패턴 적용
        validation_order = self.prioritizer.get_validation_order(
            list(sheets.keys())
        )
        
        for sheet_name in validation_order:
            df = sheets[sheet_name]
            errors = await self.quality_validator.validate(df)
            
            # 학습된 패턴으로 필터링
            filtered_errors = [
                e for e in errors 
                if self.pattern_learner.apply_learned_patterns(e)
            ]
            
            # 수정 제안 추가
            for error in filtered_errors:
                error['suggestions'] = self.suggester.suggest_correction(error)
            
            results['quality'][sheet_name] = filtered_errors
        
        # 3단계: 교차 검증
        print("3단계: 교차 검증 시작...")
        results['cross'] = await self.cross_validator.validate(sheets)
        
        # 4단계: 종합 평가
        overall_score = self._calculate_score(results)
        results['overall_score'] = overall_score
        
        # 5단계: 리포트 생성
        return self._generate_report(results)
    
    def learn_from_feedback(self, feedback_data):
        """사용자 피드백으로부터 학습"""
        # 패턴 학습
        self.pattern_learner.learn_from_feedback(feedback_data)
        
        # 수정 패턴 학습
        correction_history = [
            f for f in feedback_data 
            if f['user_action'] == 'corrected'
        ]
        self.suggester.learn_correction_patterns(correction_history)
        
        # 우선순위 업데이트
        for feedback in feedback_data:
            self.prioritizer.update_priority(
                feedback['error_type'],
                feedback['user_action'] == 'confirmed'
            )
```

---

## 5. 실시간 학습 파이프라인

```
┌──────────────┐
│ 파일 검증    │
└──────┬───────┘
       │
       ▼
┌──────────────┐     ┌──────────────┐
│ 오류 탐지    │────▶│ 사용자 확인  │
└──────────────┘     └──────┬───────┘
                            │
                            ▼
                     ┌──────────────┐
                     │ 피드백 수집  │
                     └──────┬───────┘
                            │
       ┌────────────────────┼────────────────────┐
       │                    │                    │
       ▼                    ▼                    ▼
┌──────────┐         ┌──────────┐        ┌──────────┐
│패턴 학습 │         │규칙 업데이트│      │우선순위  │
│          │         │            │       │조정      │
└────┬─────┘         └─────┬──────┘       └────┬─────┘
     │                     │                   │
     └─────────────────────┼───────────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │ 모델 재훈련  │
                    │ (주기적)     │
                    └──────────────┘
```

---

## 6. 배포 및 모니터링

### 6.1 배포 구조

```yaml
deployment:
  frontend:
    - Streamlit / Gradio 웹 인터페이스
    - 파일 업로드 UI
    - 실시간 검증 진행 상황
    - 대화형 오류 수정
  
  backend:
    - FastAPI REST API
    - 비동기 검증 처리
    - 큐 기반 작업 관리 (Celery + Redis)
    - 결과 캐싱
  
  database:
    - PostgreSQL: 피드백, 검증 이력
    - MongoDB: 학습 패턴, 지식 베이스
    - Redis: 캐시, 큐
  
  ml_pipeline:
    - MLflow: 모델 버전 관리
    - Airflow: 재훈련 스케줄링
    - TensorBoard: 학습 모니터링
```

### 6.2 모니터링 지표

```python
monitoring_metrics = {
    'accuracy': {
        'true_positive_rate': 0.95,  # 실제 오류 탐지율
        'false_positive_rate': 0.05,  # 오탐율
        'precision': 0.90,
        'recall': 0.95
    },
    'performance': {
        'avg_validation_time': '< 5분',
        'concurrent_users': 100,
        'throughput': '20 files/hour'
    },
    'learning': {
        'pattern_accuracy': 0.85,
        'suggestion_adoption_rate': 0.70,
        'model_improvement_rate': '5% per month'
    }
}
```

---

## 7. 확장 계획

### Phase 1 (현재)
- ✓ 기본 검증 Agent 구현
- ✓ 규칙 기반 검증
- ✓ 피드백 수집

### Phase 2 (3개월)
- 패턴 학습 알고리즘 도입
- 수정 제안 기능
- 우선순위 최적화

### Phase 3 (6개월)
- 딥러닝 기반 이상 탐지
- 자연어 기반 오류 설명
- 자동 수정 제안 (80% 이상 신뢰도)

### Phase 4 (12개월)
- 다른 보험계리 평가 확장
- K-IFRS 1017, 1109 등
- 통합 플랫폼 구축

---

## 8. 성공 지표 (KPI)

```
1. 검증 정확도
   - 목표: 오탐율 < 5%
   - 측정: 사용자 피드백 기반

2. 효율성
   - 목표: 검증 시간 90% 단축 (수동 대비)
   - 측정: 평균 검증 시간

3. 사용자 만족도
   - 목표: NPS > 50
   - 측정: 분기별 설문

4. 학습 효과
   - 목표: 월별 5% 정확도 향상
   - 측정: A/B 테스트

5. 비즈니스 임팩트
   - 목표: 평가 리드타임 50% 단축
   - 측정: 평균 처리 시간
```
