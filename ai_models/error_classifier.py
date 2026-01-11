"""
오류 타입 분류기
K-IFRS 1019 검증 오류를 자동으로 분류하는 시스템
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
from datetime import datetime
from typing import Dict, List, Tuple, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ErrorClassifier:
    """
    오류 타입 분류기

    오류 타입:
    - data_entry: 데이터 입력 오류
    - calculation: 계산 오류
    - assumption: 가정 오류
    - method: 방법론 오류
    - system: 시스템 오류
    """

    ERROR_TYPES = [
        'data_entry',      # 데이터 입력 오류
        'calculation',     # 계산 오류
        'assumption',      # 가정 오류 (할인율, 승급률 등)
        'method',          # 방법론 오류
        'system'           # 시스템 오류
    ]

    def __init__(self, model_type: str = 'random_forest'):
        """
        Args:
            model_type: 모델 타입 ('random_forest', 'gradient_boosting')
        """
        self.model_type = model_type

        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.feature_importance = None
        self.training_history = []

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        오류 분류를 위한 특징 준비

        Args:
            df: 원본 데이터프레임 (오류 정보 포함)

        Returns:
            특징 데이터프레임
        """
        features = df.copy()
        feature_cols = []

        # 1. 오차 관련 특징
        if '오차' in features.columns:
            feature_cols.append('오차')
            features['오차_절대값'] = abs(features['오차'])
            features['오차_제곱'] = features['오차'] ** 2
            features['오차_log'] = np.log1p(features['오차_절대값'])
            feature_cols.extend(['오차_절대값', '오차_제곱', '오차_log'])

        if '오차율' in features.columns:
            feature_cols.append('오차율')
            features['오차율_구간'] = pd.cut(
                features['오차율'],
                bins=[0, 5, 10, 20, 50, float('inf')],
                labels=[1, 2, 3, 4, 5]
            ).astype(float)
            feature_cols.append('오차율_구간')

        # 2. 예측값 vs 실제값 비율
        if '예측값' in features.columns and '실제값' in features.columns:
            features['예측_실제_비율'] = features['예측값'] / (features['실제값'] + 1)
            features['과대예측'] = (features['예측값'] > features['실제값']).astype(int)
            features['예측_실제_차이율'] = abs(features['예측값'] - features['실제값']) / (features['실제값'] + 1)
            feature_cols.extend(['예측_실제_비율', '과대예측', '예측_실제_차이율'])

        # 3. 직원 특성 관련 특징
        if '나이' in features.columns:
            feature_cols.append('나이')
            features['나이_구간'] = pd.cut(
                features['나이'],
                bins=[0, 30, 40, 50, 60, 100],
                labels=[1, 2, 3, 4, 5]
            ).astype(float)
            feature_cols.append('나이_구간')

        if '근속년수' in features.columns:
            feature_cols.append('근속년수')
            features['근속_구간'] = pd.cut(
                features['근속년수'],
                bins=[0, 5, 10, 15, 20, 50],
                labels=[1, 2, 3, 4, 5]
            ).astype(float)
            feature_cols.append('근속_구간')

        if '급여' in features.columns:
            feature_cols.append('급여')
            features['급여_log'] = np.log1p(features['급여'])
            feature_cols.append('급여_log')

        # 4. 범주형 변수 인코딩
        categorical_cols = ['직급', '부서', '성별', '고용형태']
        for col in categorical_cols:
            if col in features.columns:
                dummies = pd.get_dummies(features[col], prefix=col, drop_first=True)
                features = pd.concat([features, dummies], axis=1)
                feature_cols.extend(dummies.columns.tolist())

        # 5. 검증 이력 관련 특징 (있는 경우)
        if '이전_오류_횟수' in features.columns:
            feature_cols.append('이전_오류_횟수')

        if '연속_오류_횟수' in features.columns:
            feature_cols.append('연속_오류_횟수')

        # 6. 시간 관련 특징
        if '검증일자' in features.columns:
            features['검증일자'] = pd.to_datetime(features['검증일자'], errors='coerce')
            features['월'] = features['검증일자'].dt.month
            features['분기'] = features['검증일자'].dt.quarter
            features['요일'] = features['검증일자'].dt.dayofweek
            feature_cols.extend(['월', '분기', '요일'])

        # 7. 복합 특징
        if '오차율' in features.columns and '급여' in features.columns:
            features['오차율_급여_곱'] = features['오차율'] * features['급여'] / 10000
            feature_cols.append('오차율_급여_곱')

        if '나이' in features.columns and '근속년수' in features.columns:
            features['입사나이'] = features['나이'] - features['근속년수']
            feature_cols.append('입사나이')

        # NaN 처리
        features = features.fillna(0)
        features = features.replace([np.inf, -np.inf], 0)

        return features[feature_cols]

    def train(self,
              X: pd.DataFrame,
              y: pd.Series,
              validation_split: float = 0.2) -> Dict[str, Any]:
        """
        모델 학습

        Args:
            X: 특징 데이터
            y: 타겟 데이터 (오류 타입)
            validation_split: 검증 데이터 비율

        Returns:
            학습 결과 메트릭
        """
        logger.info(f"오류 분류 모델 학습 시작: {X.shape[0]} 샘플, {X.shape[1]} 특징")

        # 특징 이름 저장
        self.feature_names = X.columns.tolist()

        # 레이블 인코딩
        y_encoded = self.label_encoder.fit_transform(y)

        # 학습/검증 분할
        X_train, X_val, y_train, y_val = train_test_split(
            X, y_encoded, test_size=validation_split, random_state=42, stratify=y_encoded
        )

        # 학습
        self.model.fit(X_train, y_train)

        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)

        # 예측
        y_train_pred = self.model.predict(X_train)
        y_val_pred = self.model.predict(X_val)

        # 메트릭 계산
        train_accuracy = accuracy_score(y_train, y_train_pred)
        val_accuracy = accuracy_score(y_val, y_val_pred)

        # Cross-validation
        cv_scores = cross_val_score(self.model, X, y_encoded, cv=5, scoring='accuracy')

        # 혼동 행렬
        conf_matrix = confusion_matrix(y_val, y_val_pred)

        # 분류 리포트
        class_report = classification_report(
            y_val, y_val_pred,
            target_names=self.label_encoder.classes_,
            output_dict=True,
            zero_division=0
        )

        metrics = {
            'train_accuracy': train_accuracy,
            'val_accuracy': val_accuracy,
            'cv_accuracy_mean': cv_scores.mean(),
            'cv_accuracy_std': cv_scores.std(),
            'confusion_matrix': conf_matrix.tolist(),
            'classification_report': class_report
        }

        # 학습 이력 저장
        training_record = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': len(X),
            'n_features': len(self.feature_names),
            'n_classes': len(self.label_encoder.classes_),
            'metrics': metrics
        }
        self.training_history.append(training_record)

        logger.info(f"학습 완료 - 검증 정확도: {val_accuracy:.4f}")
        logger.info(f"CV 정확도: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        오류 타입 예측

        Args:
            X: 특징 데이터

        Returns:
            예측된 오류 타입
        """
        y_encoded = self.model.predict(X)
        return self.label_encoder.inverse_transform(y_encoded)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        오류 타입별 확률 예측

        Args:
            X: 특징 데이터

        Returns:
            각 오류 타입별 확률
        """
        return self.model.predict_proba(X)

    def predict_with_confidence(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        신뢰도와 함께 예측

        Args:
            X: 특징 데이터

        Returns:
            (예측 오류 타입, 신뢰도)
        """
        probas = self.predict_proba(X)
        predictions = self.predict(X)
        confidence = probas.max(axis=1)

        return predictions, confidence

    def classify_error(self, error_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        단일 오류 분류

        Args:
            error_data: 오류 데이터 딕셔너리

        Returns:
            분류 결과
        """
        # 데이터프레임으로 변환
        df = pd.DataFrame([error_data])

        # 특징 준비
        X = self.prepare_features(df)

        # 예측
        error_type, confidence = self.predict_with_confidence(X)
        probas = self.predict_proba(X)[0]

        # 각 타입별 확률
        type_probabilities = {
            self.label_encoder.classes_[i]: probas[i]
            for i in range(len(self.label_encoder.classes_))
        }

        result = {
            'error_type': error_type[0],
            'confidence': confidence[0],
            'probabilities': type_probabilities,
            'top_3_types': sorted(
                type_probabilities.items(),
                key=lambda x: x[1],
                reverse=True
            )[:3],
            'timestamp': datetime.now().isoformat()
        }

        return result

    def get_error_type_description(self, error_type: str) -> Dict[str, str]:
        """
        오류 타입 설명 반환

        Args:
            error_type: 오류 타입

        Returns:
            오류 설명 및 해결 방안
        """
        descriptions = {
            'data_entry': {
                'name': '데이터 입력 오류',
                'description': '급여, 나이, 근속년수 등 기초 데이터 입력 오류',
                'common_causes': [
                    '수기 입력 실수',
                    '시스템 연동 오류',
                    '단위 변환 오류 (만원/원)',
                    '날짜 계산 오류'
                ],
                'solutions': [
                    '입력 데이터 재확인',
                    '원본 인사 데이터와 대조',
                    '자동 검증 규칙 적용',
                    '이중 확인 프로세스'
                ]
            },
            'calculation': {
                'name': '계산 오류',
                'description': '추계액 계산 과정에서의 수식 오류',
                'common_causes': [
                    '엑셀 수식 오류',
                    '반올림/올림/내림 오류',
                    '누적 계산 오류',
                    '조건부 계산 누락'
                ],
                'solutions': [
                    '수식 검증',
                    '샘플 수동 계산 대조',
                    '계산 로직 리뷰',
                    '단위 테스트 작성'
                ]
            },
            'assumption': {
                'name': '가정 오류',
                'description': '할인율, 승급률, 이직률 등 보험수리적 가정 오류',
                'common_causes': [
                    '부적절한 할인율 적용',
                    '과거 데이터 기반 승급률 오류',
                    '이직률 추정 오류',
                    '급여 상승률 가정 오류'
                ],
                'solutions': [
                    '가정 재검토',
                    '과거 실적 데이터 분석',
                    '외부 벤치마크 참조',
                    '민감도 분석 수행'
                ]
            },
            'method': {
                'name': '방법론 오류',
                'description': 'K-IFRS 1019 적용 방법론의 오류',
                'common_causes': [
                    '부적절한 추계 방법 선택',
                    '기준서 해석 오류',
                    '과거 근무 기간 산정 오류',
                    '급여 범위 정의 오류'
                ],
                'solutions': [
                    '기준서 재확인',
                    '감사인/전문가 자문',
                    '타사 사례 참조',
                    '내부 회계 정책 검토'
                ]
            },
            'system': {
                'name': '시스템 오류',
                'description': '검증 시스템 자체의 오류',
                'common_causes': [
                    'AI 모델 예측 오류',
                    '데이터 파이프라인 오류',
                    '버전 불일치',
                    '설정 오류'
                ],
                'solutions': [
                    '모델 재학습',
                    '시스템 로그 확인',
                    '버전 동기화',
                    '설정 값 검증'
                ]
            }
        }

        return descriptions.get(error_type, {
            'name': '알 수 없는 오류',
            'description': '분류되지 않은 오류 타입',
            'common_causes': [],
            'solutions': ['전문가 검토 필요']
        })

    def get_feature_importance(self, top_n: int = 10) -> pd.DataFrame:
        """
        중요 특징 반환

        Args:
            top_n: 상위 N개 특징

        Returns:
            특징 중요도 데이터프레임
        """
        if self.feature_importance is None:
            raise ValueError("모델이 학습되지 않았습니다.")

        return self.feature_importance.head(top_n)

    def save_model(self, filepath: str):
        """모델 저장"""
        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance,
            'training_history': self.training_history,
            'model_type': self.model_type
        }
        joblib.dump(model_data, filepath)
        logger.info(f"모델 저장: {filepath}")

    def load_model(self, filepath: str):
        """모델 로드"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.label_encoder = model_data['label_encoder']
        self.feature_names = model_data['feature_names']
        self.feature_importance = model_data['feature_importance']
        self.training_history = model_data['training_history']
        self.model_type = model_data.get('model_type', self.model_type)
        logger.info(f"모델 로드: {filepath}")


def demo_error_classifier():
    """오류 타입 분류기 데모"""
    print("=" * 70)
    print("오류 타입 분류기 데모")
    print("=" * 70)

    # 샘플 데이터 생성
    np.random.seed(42)
    n_samples = 1000

    # 오류 타입별 특징 패턴 생성
    error_types = []
    data = {
        '나이': [],
        '근속년수': [],
        '급여': [],
        '실제값': [],
        '예측값': [],
        '오차': [],
        '오차율': [],
        '직급': [],
        '부서': []
    }

    for i in range(n_samples):
        # 오류 타입 결정
        error_type = np.random.choice(ErrorClassifier.ERROR_TYPES)
        error_types.append(error_type)

        # 기본 데이터
        age = np.random.randint(25, 65)
        tenure = np.random.randint(1, min(age - 20, 30))
        salary = np.random.randint(3000, 15000)
        actual = salary * tenure * 800 + age * 500

        # 오류 타입별 패턴
        if error_type == 'data_entry':
            # 데이터 입력 오류: 큰 오차, 특정 값 패턴
            predicted = actual + np.random.choice([-1, 1]) * np.random.uniform(50000, 200000)
        elif error_type == 'calculation':
            # 계산 오류: 체계적 오차
            predicted = actual * np.random.uniform(0.7, 1.3)
        elif error_type == 'assumption':
            # 가정 오류: 중간 정도 오차, 일관된 방향
            predicted = actual * np.random.uniform(1.1, 1.4)
        elif error_type == 'method':
            # 방법론 오류: 특정 구간에서 큰 오차
            if age > 50:
                predicted = actual * np.random.uniform(0.6, 0.8)
            else:
                predicted = actual * np.random.uniform(0.95, 1.05)
        else:  # system
            # 시스템 오류: 랜덤한 오차
            predicted = actual + np.random.normal(0, 30000)

        error = actual - predicted
        error_rate = abs(error / actual) * 100

        data['나이'].append(age)
        data['근속년수'].append(tenure)
        data['급여'].append(salary)
        data['실제값'].append(actual)
        data['예측값'].append(predicted)
        data['오차'].append(error)
        data['오차율'].append(error_rate)
        data['직급'].append(np.random.choice(['사원', '대리', '과장', '차장', '부장']))
        data['부서'].append(np.random.choice(['영업', '개발', '관리', '재무']))

    df = pd.DataFrame(data)
    df['오류타입'] = error_types

    print(f"\n1. 데이터 로드: {len(df)} 건")
    print("\n오류 타입 분포:")
    print(df['오류타입'].value_counts())

    # 학습/테스트 분할
    train_size = int(len(df) * 0.8)
    train_df = df[:train_size]
    test_df = df[train_size:]

    # 분류기 생성 및 학습
    classifier = ErrorClassifier(model_type='random_forest')

    X_train = classifier.prepare_features(train_df)
    y_train = train_df['오류타입']

    print(f"\n2. 특징 준비: {X_train.shape[1]} 개 특징")

    print("\n3. 모델 학습...")
    metrics = classifier.train(X_train, y_train, validation_split=0.2)

    print("\n4. 학습 결과:")
    print(f"   학습 정확도: {metrics['train_accuracy']:.4f}")
    print(f"   검증 정확도: {metrics['val_accuracy']:.4f}")
    print(f"   CV 정확도: {metrics['cv_accuracy_mean']:.4f} ± {metrics['cv_accuracy_std']:.4f}")

    # 분류 리포트
    print("\n5. 오류 타입별 성능:")
    report = metrics['classification_report']
    for error_type in ErrorClassifier.ERROR_TYPES:
        if error_type in report:
            metrics_type = report[error_type]
            print(f"   {error_type:15s}: Precision={metrics_type['precision']:.3f}, "
                  f"Recall={metrics_type['recall']:.3f}, F1={metrics_type['f1-score']:.3f}")

    # Feature importance
    print("\n6. 중요 특징 Top 10:")
    importance = classifier.get_feature_importance(10)
    for idx, row in importance.iterrows():
        bar = '█' * int(row['importance'] * 100)
        print(f"   {row['feature']:25s}: {bar} {row['importance']:.4f}")

    # 테스트 예측
    print("\n7. 테스트 샘플 분류:")
    samples = test_df.sample(5)
    X_test = classifier.prepare_features(samples)

    for i, (idx, row) in enumerate(samples.iterrows()):
        error_data = row.to_dict()
        result = classifier.classify_error(error_data)

        actual_type = row['오류타입']
        predicted_type = result['error_type']
        confidence = result['confidence']

        print(f"\n   샘플 {i+1}:")
        print(f"   - 오차: {row['오차']:,.0f} ({row['오차율']:.2f}%)")
        print(f"   - 실제 타입: {actual_type}")
        print(f"   - 예측 타입: {predicted_type} (신뢰도: {confidence:.2%})")
        print(f"   - 일치 여부: {'✓' if actual_type == predicted_type else '✗'}")
        print(f"   - Top 3:")
        for error_type, prob in result['top_3_types']:
            print(f"      {error_type:15s}: {prob:.2%}")

        # 오류 설명
        desc = classifier.get_error_type_description(predicted_type)
        print(f"   - 설명: {desc['name']} - {desc['description']}")

    # 모델 저장
    model_path = "D:/dev/kihoon_/claude_260110/models/error_classifier.pkl"
    classifier.save_model(model_path)
    print(f"\n8. 모델 저장: {model_path}")

    print("\n" + "=" * 70)
    print("데모 완료!")
    print("=" * 70)


if __name__ == "__main__":
    demo_error_classifier()
