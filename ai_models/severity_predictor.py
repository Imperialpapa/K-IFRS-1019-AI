"""
심각도 예측 모델
K-IFRS 1019 검증 오류의 심각도를 예측하여 우선순위 결정
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
import joblib
from datetime import datetime
from typing import Dict, List, Tuple, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SeverityPredictor:
    """
    심각도 예측 모델

    심각도 레벨:
    - low: 낮음 (오차율 <= 5%)
    - medium: 중간 (오차율 5-10%)
    - high: 높음 (오차율 10-20%)
    - critical: 심각 (오차율 > 20%)
    """

    SEVERITY_LEVELS = ['low', 'medium', 'high', 'critical']

    SEVERITY_DESCRIPTIONS = {
        'low': {
            'level': 1,
            'name': '낮음',
            'priority': 'P4',
            'response_time': '1주일 이내',
            'action': '정기 검토 시 확인',
            'impact': '재무제표 영향 미미'
        },
        'medium': {
            'level': 2,
            'name': '중간',
            'priority': 'P3',
            'response_time': '3일 이내',
            'action': '담당자 검토 필요',
            'impact': '재무제표 일부 영향 가능'
        },
        'high': {
            'level': 3,
            'name': '높음',
            'priority': 'P2',
            'response_time': '당일 내',
            'action': '즉시 조사 및 수정',
            'impact': '재무제표 상당한 영향'
        },
        'critical': {
            'level': 4,
            'name': '심각',
            'priority': 'P1',
            'response_time': '즉시',
            'action': '긴급 대응팀 소집',
            'impact': '재무제표 중대한 왜곡 가능'
        }
    }

    def __init__(self, model_type: str = 'gradient_boosting'):
        """
        Args:
            model_type: 모델 타입 ('gradient_boosting', 'random_forest')
        """
        self.model_type = model_type

        if model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=5,
                min_samples_split=10,
                random_state=42
            )
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                min_samples_split=8,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.feature_importance = None
        self.training_history = []

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        심각도 예측을 위한 특징 준비

        Args:
            df: 원본 데이터프레임

        Returns:
            특징 데이터프레임
        """
        features = df.copy()
        feature_cols = []

        # 1. 오차 관련 특징 (가장 중요)
        if '오차' in features.columns:
            feature_cols.append('오차')
            features['오차_절대값'] = abs(features['오차'])
            features['오차_제곱'] = features['오차'] ** 2
            features['오차_log'] = np.log1p(features['오차_절대값'])
            features['오차_sqrt'] = np.sqrt(features['오차_절대값'])
            feature_cols.extend(['오차_절대값', '오차_제곱', '오차_log', '오차_sqrt'])

        if '오차율' in features.columns:
            feature_cols.append('오차율')
            features['오차율_제곱'] = features['오차율'] ** 2
            features['오차율_log'] = np.log1p(features['오차율'])

            # 오차율 구간 (심각도와 직접 연관)
            features['오차율_구간'] = pd.cut(
                features['오차율'],
                bins=[0, 5, 10, 20, 50, float('inf')],
                labels=[1, 2, 3, 4, 5]
            ).astype(float)
            feature_cols.extend(['오차율_제곱', '오차율_log', '오차율_구간'])

        # 2. 금액 규모 (영향력)
        if '실제값' in features.columns:
            feature_cols.append('실제값')
            features['실제값_log'] = np.log1p(features['실제값'])
            features['실제값_구간'] = pd.cut(
                features['실제값'],
                bins=[0, 50000, 100000, 200000, 500000, float('inf')],
                labels=[1, 2, 3, 4, 5]
            ).astype(float)
            feature_cols.extend(['실제값_log', '실제값_구간'])

        # 3. 절대 오차 금액 (재무제표 영향)
        if '오차_절대값' in features.columns and '실제값' in features.columns:
            features['절대오차_금액'] = features['오차_절대값']
            features['절대오차_금액_log'] = np.log1p(features['절대오차_금액'])
            features['영향도'] = features['절대오차_금액'] / 10000  # 만원 단위

            # 금액 구간
            features['절대오차_구간'] = pd.cut(
                features['절대오차_금액'],
                bins=[0, 10000, 30000, 50000, 100000, float('inf')],
                labels=[1, 2, 3, 4, 5]
            ).astype(float)

            feature_cols.extend([
                '절대오차_금액', '절대오차_금액_log', '영향도', '절대오차_구간'
            ])

        # 4. 직원 특성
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
            features['급여_구간'] = pd.cut(
                features['급여'],
                bins=[0, 3000, 5000, 7000, 10000, 1000000],
                labels=[1, 2, 3, 4, 5]
            ).astype(float)
            feature_cols.extend(['급여_log', '급여_구간'])

        # 5. 범주형 변수
        categorical_cols = ['직급', '부서', '성별', '고용형태']
        for col in categorical_cols:
            if col in features.columns:
                dummies = pd.get_dummies(features[col], prefix=col, drop_first=True)
                features = pd.concat([features, dummies], axis=1)
                feature_cols.extend(dummies.columns.tolist())

        # 6. 오류 타입 (있는 경우)
        if '오류타입' in features.columns:
            # 오류 타입별 심각도 가중치
            error_severity_weight = {
                'data_entry': 2,
                'calculation': 3,
                'assumption': 4,
                'method': 4,
                'system': 3
            }
            features['오류타입_가중치'] = features['오류타입'].map(
                lambda x: error_severity_weight.get(x, 3)
            )
            feature_cols.append('오류타입_가중치')

            # 원-핫 인코딩
            error_dummies = pd.get_dummies(features['오류타입'], prefix='오류타입', drop_first=True)
            features = pd.concat([features, error_dummies], axis=1)
            feature_cols.extend(error_dummies.columns.tolist())

        # 7. 검증 이력
        if '이전_오류_횟수' in features.columns:
            feature_cols.append('이전_오류_횟수')
            features['반복_오류'] = (features['이전_오류_횟수'] > 2).astype(int)
            feature_cols.append('반복_오류')

        if '연속_오류_횟수' in features.columns:
            feature_cols.append('연속_오류_횟수')

        # 8. 복합 특징
        if '오차율' in features.columns and '실제값' in features.columns:
            # 가중 심각도 점수
            features['심각도_점수'] = (
                features['오차율'] * 0.6 +
                np.log1p(features['실제값']) * 0.4
            )
            feature_cols.append('심각도_점수')

        if '오차율' in features.columns and '급여' in features.columns:
            features['오차율_급여_곱'] = features['오차율'] * features['급여'] / 10000
            feature_cols.append('오차율_급여_곱')

        # 9. 시간 관련 특징
        if '검증일자' in features.columns:
            features['검증일자'] = pd.to_datetime(features['검증일자'], errors='coerce')
            features['월'] = features['검증일자'].dt.month
            features['분기'] = features['검증일자'].dt.quarter
            # 결산 시즌 가중치
            features['결산월'] = features['월'].isin([3, 6, 9, 12]).astype(int)
            feature_cols.extend(['월', '분기', '결산월'])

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
            y: 타겟 데이터 (심각도)
            validation_split: 검증 데이터 비율

        Returns:
            학습 결과 메트릭
        """
        logger.info(f"심각도 예측 모델 학습 시작: {X.shape[0]} 샘플, {X.shape[1]} 특징")

        # 특징 이름 저장
        self.feature_names = X.columns.tolist()

        # 레이블 인코딩 (순서 보존)
        self.label_encoder.fit(self.SEVERITY_LEVELS)
        y_encoded = self.label_encoder.transform(y)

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
        train_f1 = f1_score(y_train, y_train_pred, average='weighted')
        val_f1 = f1_score(y_val, y_val_pred, average='weighted')

        # Cross-validation
        cv_scores = cross_val_score(self.model, X, y_encoded, cv=5, scoring='accuracy')
        cv_f1_scores = cross_val_score(self.model, X, y_encoded, cv=5, scoring='f1_weighted')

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
            'train_f1': train_f1,
            'val_f1': val_f1,
            'cv_accuracy_mean': cv_scores.mean(),
            'cv_accuracy_std': cv_scores.std(),
            'cv_f1_mean': cv_f1_scores.mean(),
            'cv_f1_std': cv_f1_scores.std(),
            'confusion_matrix': conf_matrix.tolist(),
            'classification_report': class_report
        }

        # 학습 이력 저장
        training_record = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': len(X),
            'n_features': len(self.feature_names),
            'metrics': metrics
        }
        self.training_history.append(training_record)

        logger.info(f"학습 완료 - 검증 정확도: {val_accuracy:.4f}, F1: {val_f1:.4f}")

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        심각도 예측

        Args:
            X: 특징 데이터

        Returns:
            예측된 심각도
        """
        y_encoded = self.model.predict(X)
        return self.label_encoder.inverse_transform(y_encoded)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        심각도별 확률 예측

        Args:
            X: 특징 데이터

        Returns:
            각 심각도별 확률
        """
        return self.model.predict_proba(X)

    def predict_with_confidence(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        신뢰도와 함께 예측

        Args:
            X: 특징 데이터

        Returns:
            (예측 심각도, 신뢰도)
        """
        probas = self.predict_proba(X)
        predictions = self.predict(X)
        confidence = probas.max(axis=1)

        return predictions, confidence

    def assess_severity(self, error_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        오류 심각도 평가

        Args:
            error_data: 오류 데이터 딕셔너리

        Returns:
            심각도 평가 결과
        """
        # 데이터프레임으로 변환
        df = pd.DataFrame([error_data])

        # 특징 준비
        X = self.prepare_features(df)

        # 예측
        severity, confidence = self.predict_with_confidence(X)
        probas = self.predict_proba(X)[0]

        # 각 심각도별 확률
        severity_probabilities = {
            self.label_encoder.classes_[i]: probas[i]
            for i in range(len(self.label_encoder.classes_))
        }

        # 심각도 설명
        severity_info = self.SEVERITY_DESCRIPTIONS[severity[0]]

        result = {
            'severity': severity[0],
            'severity_level': severity_info['level'],
            'confidence': confidence[0],
            'probabilities': severity_probabilities,
            'priority': severity_info['priority'],
            'response_time': severity_info['response_time'],
            'recommended_action': severity_info['action'],
            'impact': severity_info['impact'],
            'timestamp': datetime.now().isoformat()
        }

        return result

    def calculate_risk_score(self, error_data: Dict[str, Any]) -> float:
        """
        리스크 점수 계산 (0-100)

        Args:
            error_data: 오류 데이터

        Returns:
            리스크 점수
        """
        assessment = self.assess_severity(error_data)

        # 기본 점수 (심각도 기반)
        severity_scores = {'low': 20, 'medium': 40, 'high': 70, 'critical': 95}
        base_score = severity_scores[assessment['severity']]

        # 신뢰도 가중치
        confidence_weight = assessment['confidence']

        # 최종 점수
        risk_score = base_score * confidence_weight

        return risk_score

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


def demo_severity_predictor():
    """심각도 예측 모델 데모"""
    print("=" * 70)
    print("심각도 예측 모델 데모")
    print("=" * 70)

    # 샘플 데이터 생성
    np.random.seed(42)
    n_samples = 1000

    data = {
        '나이': [],
        '근속년수': [],
        '급여': [],
        '실제값': [],
        '예측값': [],
        '오차': [],
        '오차율': [],
        '직급': [],
        '부서': [],
        '심각도': []
    }

    for i in range(n_samples):
        age = np.random.randint(25, 65)
        tenure = np.random.randint(1, min(age - 20, 30))
        salary = np.random.randint(3000, 15000)
        actual = salary * tenure * 800 + age * 500

        # 오차율에 따른 심각도
        error_rate = np.random.exponential(8)  # 지수 분포

        if error_rate <= 5:
            severity = 'low'
            predicted = actual * np.random.uniform(0.97, 1.03)
        elif error_rate <= 10:
            severity = 'medium'
            predicted = actual * np.random.uniform(0.92, 1.08)
        elif error_rate <= 20:
            severity = 'high'
            predicted = actual * np.random.uniform(0.82, 1.18)
        else:
            severity = 'critical'
            predicted = actual * np.random.uniform(0.6, 1.4)

        error = actual - predicted
        actual_error_rate = abs(error / actual) * 100

        data['나이'].append(age)
        data['근속년수'].append(tenure)
        data['급여'].append(salary)
        data['실제값'].append(actual)
        data['예측값'].append(predicted)
        data['오차'].append(error)
        data['오차율'].append(actual_error_rate)
        data['직급'].append(np.random.choice(['사원', '대리', '과장', '차장', '부장']))
        data['부서'].append(np.random.choice(['영업', '개발', '관리', '재무']))
        data['심각도'].append(severity)

    df = pd.DataFrame(data)

    print(f"\n1. 데이터 로드: {len(df)} 건")
    print("\n심각도 분포:")
    print(df['심각도'].value_counts().sort_index())

    # 학습/테스트 분할
    train_size = int(len(df) * 0.8)
    train_df = df[:train_size]
    test_df = df[train_size:]

    # 예측기 생성 및 학습
    predictor = SeverityPredictor(model_type='gradient_boosting')

    X_train = predictor.prepare_features(train_df)
    y_train = train_df['심각도']

    print(f"\n2. 특징 준비: {X_train.shape[1]} 개 특징")

    print("\n3. 모델 학습...")
    metrics = predictor.train(X_train, y_train, validation_split=0.2)

    print("\n4. 학습 결과:")
    print(f"   학습 정확도: {metrics['train_accuracy']:.4f}")
    print(f"   검증 정확도: {metrics['val_accuracy']:.4f}")
    print(f"   학습 F1: {metrics['train_f1']:.4f}")
    print(f"   검증 F1: {metrics['val_f1']:.4f}")
    print(f"   CV 정확도: {metrics['cv_accuracy_mean']:.4f} ± {metrics['cv_accuracy_std']:.4f}")

    # 심각도별 성능
    print("\n5. 심각도별 성능:")
    report = metrics['classification_report']
    for severity in SeverityPredictor.SEVERITY_LEVELS:
        if severity in report:
            metrics_sev = report[severity]
            print(f"   {severity:10s}: Precision={metrics_sev['precision']:.3f}, "
                  f"Recall={metrics_sev['recall']:.3f}, F1={metrics_sev['f1-score']:.3f}")

    # Feature importance
    print("\n6. 중요 특징 Top 10:")
    importance = predictor.get_feature_importance(10)
    for idx, row in importance.iterrows():
        bar = '█' * int(row['importance'] * 100)
        print(f"   {row['feature']:30s}: {bar} {row['importance']:.4f}")

    # 테스트 예측
    print("\n7. 테스트 샘플 평가:")
    samples = test_df.sample(5)

    for i, (idx, row) in enumerate(samples.iterrows()):
        error_data = row.to_dict()
        assessment = predictor.assess_severity(error_data)
        risk_score = predictor.calculate_risk_score(error_data)

        actual_severity = row['심각도']
        predicted_severity = assessment['severity']

        print(f"\n   샘플 {i+1}:")
        print(f"   - 오차: {row['오차']:,.0f}원 (오차율: {row['오차율']:.2f}%)")
        print(f"   - 실제 심각도: {actual_severity}")
        print(f"   - 예측 심각도: {predicted_severity} (신뢰도: {assessment['confidence']:.2%})")
        print(f"   - 일치 여부: {'✓' if actual_severity == predicted_severity else '✗'}")
        print(f"   - 우선순위: {assessment['priority']}")
        print(f"   - 대응 시간: {assessment['response_time']}")
        print(f"   - 권장 조치: {assessment['recommended_action']}")
        print(f"   - 리스크 점수: {risk_score:.1f}/100")

    # 모델 저장
    model_path = "D:/dev/kihoon_/claude_260110/models/severity_predictor.pkl"
    predictor.save_model(model_path)
    print(f"\n8. 모델 저장: {model_path}")

    print("\n" + "=" * 70)
    print("데모 완료!")
    print("=" * 70)


if __name__ == "__main__":
    demo_severity_predictor()
