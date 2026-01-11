"""
데이터 전처리 파이프라인
검증 데이터를 AI 모델 학습에 적합한 형태로 변환
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os


class DataPreprocessor:
    """데이터 전처리기"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.fitted = False

    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """특성 추출"""

        features = pd.DataFrame()

        # 1. 기본 특성
        features['기준급여'] = df['기준급여']
        features['나이'] = self._calculate_age(df['생년월일'])
        features['근속년수'] = self._calculate_tenure(df['입사일자'])

        # 2. 추계액 관련
        if '당년도\n퇴직금추계액' in df.columns:
            features['당년도추계액'] = df['당년도\n퇴직금추계액']
            features['차년도추계액'] = df['차년도\n퇴직금추계액']

            # 파생 특성
            features['추계액_급여비율'] = \
                features['당년도추계액'] / features['기준급여']
            features['추계액_증가율'] = \
                (features['차년도추계액'] - features['당년도추계액']) / \
                features['당년도추계액']

        # 3. 범주형 특성
        if '성별\n(1:남자, 2:여자)' in df.columns:
            features['성별'] = df['성별\n(1:남자, 2:여자)']

        emp_type_col = '종업원 구분\n(1:직원, 3:임원, \n4:계약직)'
        if emp_type_col in df.columns:
            features['종업원구분'] = df[emp_type_col]

        # 4. 상호작용 특성
        features['급여_나이'] = features['기준급여'] * features['나이']
        features['급여_근속'] = features['기준급여'] * features['근속년수']

        # 5. 통계적 특성
        features['급여_표준화'] = \
            (features['기준급여'] - features['기준급여'].mean()) / \
            features['기준급여'].std()

        self.feature_names = features.columns.tolist()

        return features

    def _calculate_age(self, birth_dates: pd.Series) -> pd.Series:
        """생년월일로부터 나이 계산"""
        try:
            birth_years = birth_dates.astype(str).str[:4].astype(float)
            current_year = 2022  # 평가 기준 연도
            return current_year - birth_years
        except:
            return pd.Series([np.nan] * len(birth_dates))

    def _calculate_tenure(self, hire_dates: pd.Series) -> pd.Series:
        """입사일로부터 근속년수 계산"""
        try:
            hire_years = hire_dates.astype(str).str[:4].astype(float)
            current_year = 2022
            return current_year - hire_years
        except:
            return pd.Series([np.nan] * len(hire_dates))

    def fit(self, X: pd.DataFrame):
        """스케일러 학습"""
        # 수치형 특성만 선택
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        self.scaler.fit(X[numeric_cols])

        # 범주형 특성 인코딩
        categorical_cols = X.select_dtypes(exclude=[np.number]).columns
        for col in categorical_cols:
            le = LabelEncoder()
            le.fit(X[col].astype(str))
            self.label_encoders[col] = le

        self.fitted = True

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """데이터 변환"""
        if not self.fitted:
            raise ValueError("먼저 fit()을 호출하세요")

        X_copy = X.copy()

        # 범주형 인코딩
        for col, le in self.label_encoders.items():
            if col in X_copy.columns:
                X_copy[col] = le.transform(X_copy[col].astype(str))

        # 수치형 스케일링
        numeric_cols = X_copy.select_dtypes(include=[np.number]).columns
        X_copy[numeric_cols] = self.scaler.transform(X_copy[numeric_cols])

        return X_copy.values

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """학습 + 변환"""
        self.fit(X)
        return self.transform(X)

    def save(self, path: str = "models/preprocessor.pkl"):
        """전처리기 저장"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'fitted': self.fitted
        }, path)
        print(f"전처리기 저장 완료: {path}")

    def load(self, path: str = "models/preprocessor.pkl"):
        """전처리기 로드"""
        if os.path.exists(path):
            data = joblib.load(path)
            self.scaler = data['scaler']
            self.label_encoders = data['label_encoders']
            self.feature_names = data['feature_names']
            self.fitted = data['fitted']
            print(f"전처리기 로드 완료: {path}")
        else:
            print(f"파일이 없습니다: {path}")


class TrainingDataBuilder:
    """학습 데이터 생성기"""

    def __init__(self, validation_history_db):
        self.db = validation_history_db
        self.preprocessor = DataPreprocessor()

    def build_anomaly_detection_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """이상 탐지용 데이터"""

        all_data = []

        for record in self.db.get_training_data():
            # 정상 데이터와 이상 데이터 구분
            has_errors = len(record.errors) > 0

            # 통계에서 특성 추출
            row = {
                'avg_salary': record.statistics.avg_salary,
                'avg_age': record.statistics.avg_age,
                'avg_tenure': record.statistics.avg_tenure_years,
                'total_employees': record.statistics.total_employees,
                'total_benefit_current': record.statistics.total_benefit_current,
                'benefit_per_employee': \
                    record.statistics.total_benefit_current / \
                    record.statistics.total_employees,
                'has_anomaly': 1 if has_errors else 0
            }

            all_data.append(row)

        df = pd.DataFrame(all_data)
        X = df.drop('has_anomaly', axis=1)
        y = df['has_anomaly']

        return X, y

    def build_prediction_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """추계액 예측용 데이터"""

        # TODO: 상세 행 데이터 필요
        # 현재는 통계 수준 데이터만 있음
        raise NotImplementedError(
            "행 단위 데이터 수집 후 구현 예정"
        )

    def build_classification_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """오류 분류용 데이터"""

        all_errors = []

        for record in self.db.get_training_data():
            if not record.expert_feedback:
                continue

            for error in record.errors:
                row = {
                    'error_type': error.error_type,
                    'detected_severity': error.severity,
                    'affected_count': error.affected_count,
                    'company_size': record.company_info.size,
                    'industry': record.company_info.industry,

                    # 전문가 피드백
                    'actual_severity': error.severity,  # TODO: 피드백에서 추출
                    'is_false_positive': False  # TODO: 피드백에서 추출
                }

                all_errors.append(row)

        df = pd.DataFrame(all_errors)

        # 특성과 타겟 분리
        X = df.drop(['actual_severity', 'is_false_positive'], axis=1)
        y_severity = df['actual_severity']
        y_false_positive = df['is_false_positive']

        return X, y_severity, y_false_positive


# 체크포인트 저장
class CheckpointManager:
    """진행 상황 체크포인트 관리"""

    def __init__(self, checkpoint_file: str = "checkpoint.json"):
        self.checkpoint_file = checkpoint_file

    def save_checkpoint(self, phase: int, step: str, data: dict):
        """체크포인트 저장"""
        import json

        checkpoint = {
            'timestamp': pd.Timestamp.now().isoformat(),
            'phase': phase,
            'step': step,
            'data': data
        }

        with open(self.checkpoint_file, 'w') as f:
            json.dump(checkpoint, f, indent=2)

        print(f"체크포인트 저장: Phase {phase}, Step {step}")

    def load_checkpoint(self):
        """체크포인트 로드"""
        import json

        if os.path.exists(self.checkpoint_file):
            with open(self.checkpoint_file, 'r') as f:
                checkpoint = json.load(f)
            print(f"체크포인트 로드: Phase {checkpoint['phase']}, "
                  f"Step {checkpoint['step']}")
            return checkpoint
        else:
            print("체크포인트 파일이 없습니다")
            return None


# 테스트
if __name__ == "__main__":
    print("=== 데이터 전처리 파이프라인 테스트 ===\n")

    # 샘플 데이터 생성
    sample_data = pd.DataFrame({
        '사원번호': [1, 2, 3, 4, 5],
        '생년월일': [19800101, 19850315, 19900620, 19750910, 19881225],
        '성별\n(1:남자, 2:여자)': [1, 2, 1, 1, 2],
        '입사일자': [20100101, 20120501, 20150301, 20050701, 20180915],
        '기준급여': [5000000, 4500000, 3800000, 6200000, 4200000],
        '당년도\n퇴직금추계액': [15000000, 12000000, 8000000, 25000000, 10000000],
        '차년도\n퇴직금추계액': [16000000, 13000000, 9000000, 26000000, 11000000],
        '종업원 구분\n(1:직원, 3:임원, \n4:계약직)': [1, 1, 1, 3, 1]
    })

    # 전처리기 테스트
    preprocessor = DataPreprocessor()
    features = preprocessor.extract_features(sample_data)

    print("추출된 특성:")
    print(features.head())
    print(f"\n특성 개수: {len(features.columns)}")
    print(f"특성 목록: {features.columns.tolist()}")

    # 변환 테스트
    X_scaled = preprocessor.fit_transform(features)
    print(f"\n스케일링 후 shape: {X_scaled.shape}")

    # 저장/로드 테스트
    preprocessor.save("models/test_preprocessor.pkl")
    preprocessor2 = DataPreprocessor()
    preprocessor2.load("models/test_preprocessor.pkl")

    print("\n✅ Phase 1.4 완료: 데이터 전처리 파이프라인")
