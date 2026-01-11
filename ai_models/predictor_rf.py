"""
Random Forest 예측 모델
K-IFRS 1019 추계액 예측 및 검증을 위한 Random Forest 기반 모델
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
from datetime import datetime
from typing import Dict, List, Tuple, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RandomForestPredictor:
    """
    Random Forest 기반 추계액 예측 모델

    특징:
    - 앙상블 기반 강건한 예측
    - 비선형 관계 학습
    - Feature importance 제공
    - 과적합 방지
    """

    def __init__(self,
                 n_estimators: int = 100,
                 max_depth: int = None,
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 random_state: int = 42):
        """
        Args:
            n_estimators: 트리 개수
            max_depth: 최대 깊이
            min_samples_split: 분할 최소 샘플 수
            min_samples_leaf: 리프 최소 샘플 수
            random_state: 랜덤 시드
        """
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1  # 병렬 처리
        )
        self.feature_names = None
        self.feature_importance = None
        self.training_history = []

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        학습용 특징 준비

        Args:
            df: 원본 데이터프레임

        Returns:
            특징 데이터프레임
        """
        features = df.copy()

        # 1. 기본 특징
        feature_cols = []

        # 나이 관련 특징
        if '나이' in features.columns:
            feature_cols.append('나이')
            features['나이_제곱'] = features['나이'] ** 2
            features['나이_구간'] = pd.cut(features['나이'],
                                          bins=[0, 30, 40, 50, 60, 100],
                                          labels=[1, 2, 3, 4, 5])
            feature_cols.extend(['나이_제곱', '나이_구간'])

        # 근속 관련 특징
        if '근속년수' in features.columns:
            feature_cols.append('근속년수')
            features['근속_제곱'] = features['근속년수'] ** 2
            features['근속_구간'] = pd.cut(features['근속년수'],
                                          bins=[0, 5, 10, 15, 20, 50],
                                          labels=[1, 2, 3, 4, 5])
            feature_cols.extend(['근속_제곱', '근속_구간'])

        # 급여 관련 특징
        if '급여' in features.columns:
            feature_cols.append('급여')
            features['급여_log'] = np.log1p(features['급여'])
            features['급여_구간'] = pd.cut(features['급여'],
                                          bins=[0, 3000, 5000, 7000, 10000, 1000000],
                                          labels=[1, 2, 3, 4, 5])
            feature_cols.extend(['급여_log', '급여_구간'])

        # 2. 상호작용 특징
        if '나이' in features.columns and '급여' in features.columns:
            features['나이_급여_비율'] = features['나이'] / (features['급여'] / 1000 + 1)
            feature_cols.append('나이_급여_비율')

        if '근속년수' in features.columns and '급여' in features.columns:
            features['근속_급여_비율'] = features['근속년수'] / (features['급여'] / 1000 + 1)
            features['연평균_급여증가'] = features['급여'] / (features['근속년수'] + 1)
            feature_cols.extend(['근속_급여_비율', '연평균_급여증가'])

        # 3. 범주형 변수 인코딩
        categorical_cols = ['직급', '부서', '성별', '고용형태']
        for col in categorical_cols:
            if col in features.columns:
                # 원-핫 인코딩
                dummies = pd.get_dummies(features[col], prefix=col, drop_first=True)
                features = pd.concat([features, dummies], axis=1)
                feature_cols.extend(dummies.columns.tolist())

        # 4. 통계 특징 (그룹별)
        if '부서' in features.columns and '급여' in features.columns:
            dept_stats = features.groupby('부서')['급여'].agg(['mean', 'median', 'std'])
            dept_stats.columns = ['부서_평균급여', '부서_중간급여', '부서_급여편차']
            features = features.join(dept_stats, on='부서')
            feature_cols.extend(['부서_평균급여', '부서_중간급여', '부서_급여편차'])

        # NaN 처리
        features = features.fillna(0)

        return features[feature_cols]

    def train(self,
              X: pd.DataFrame,
              y: pd.Series,
              validation_split: float = 0.2,
              optimize_hyperparameters: bool = False) -> Dict[str, Any]:
        """
        모델 학습

        Args:
            X: 특징 데이터
            y: 타겟 데이터 (추계액)
            validation_split: 검증 데이터 비율
            optimize_hyperparameters: 하이퍼파라미터 최적화 여부

        Returns:
            학습 결과 메트릭
        """
        logger.info(f"모델 학습 시작: {X.shape[0]} 샘플, {X.shape[1]} 특징")

        # 특징 이름 저장
        self.feature_names = X.columns.tolist()

        # 학습/검증 분할
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42
        )

        # 하이퍼파라미터 최적화
        if optimize_hyperparameters:
            logger.info("하이퍼파라미터 최적화 시작...")
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }

            grid_search = GridSearchCV(
                self.model,
                param_grid,
                cv=5,
                scoring='neg_mean_squared_error',
                n_jobs=-1,
                verbose=1
            )
            grid_search.fit(X_train, y_train)

            self.model = grid_search.best_estimator_
            logger.info(f"최적 파라미터: {grid_search.best_params_}")
        else:
            # 기본 학습
            self.model.fit(X_train, y_train)

        # Feature importance 계산
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        # 예측 및 평가
        y_train_pred = self.model.predict(X_train)
        y_val_pred = self.model.predict(X_val)

        # 메트릭 계산
        metrics = {
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'train_r2': r2_score(y_train, y_train_pred),
            'val_rmse': np.sqrt(mean_squared_error(y_val, y_val_pred)),
            'val_mae': mean_absolute_error(y_val, y_val_pred),
            'val_r2': r2_score(y_val, y_val_pred),
            'train_mape': np.mean(np.abs((y_train - y_train_pred) / (y_train + 1))) * 100,
            'val_mape': np.mean(np.abs((y_val - y_val_pred) / (y_val + 1))) * 100
        }

        # Cross-validation 점수
        cv_scores = cross_val_score(
            self.model, X, y,
            cv=5,
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        metrics['cv_rmse_mean'] = np.sqrt(-cv_scores.mean())
        metrics['cv_rmse_std'] = np.sqrt(cv_scores.std())

        # 학습 이력 저장
        training_record = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': len(X),
            'n_features': len(self.feature_names),
            'metrics': metrics
        }
        self.training_history.append(training_record)

        logger.info(f"학습 완료 - 검증 RMSE: {metrics['val_rmse']:.2f}, R2: {metrics['val_r2']:.4f}")

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        추계액 예측

        Args:
            X: 특징 데이터

        Returns:
            예측 추계액
        """
        return self.model.predict(X)

    def predict_with_confidence(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        신뢰도와 함께 예측

        Args:
            X: 특징 데이터

        Returns:
            (예측값, 신뢰도)
        """
        # 각 트리의 예측을 수집
        tree_predictions = np.array([tree.predict(X) for tree in self.model.estimators_])

        # 평균과 표준편차 계산
        predictions = tree_predictions.mean(axis=0)
        std_predictions = tree_predictions.std(axis=0)

        # 신뢰도 = 1 / (1 + normalized_std)
        confidence = 1 / (1 + std_predictions / (predictions + 1))

        return predictions, confidence

    def validate_prediction(self,
                          actual: float,
                          predicted: float,
                          threshold_percent: float = 10.0) -> Dict[str, Any]:
        """
        예측 검증

        Args:
            actual: 실제 추계액
            predicted: 예측 추계액
            threshold_percent: 허용 오차 (%)

        Returns:
            검증 결과
        """
        error = actual - predicted
        error_percent = abs(error / (actual + 1)) * 100

        result = {
            'actual': actual,
            'predicted': predicted,
            'error': error,
            'error_percent': error_percent,
            'is_valid': error_percent <= threshold_percent,
            'severity': self._calculate_severity(error_percent)
        }

        return result

    def _calculate_severity(self, error_percent: float) -> str:
        """오차율 기반 심각도 계산"""
        if error_percent <= 5:
            return 'low'
        elif error_percent <= 10:
            return 'medium'
        elif error_percent <= 20:
            return 'high'
        else:
            return 'critical'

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
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance,
            'training_history': self.training_history
        }
        joblib.dump(model_data, filepath)
        logger.info(f"모델 저장: {filepath}")

    def load_model(self, filepath: str):
        """모델 로드"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.feature_importance = model_data['feature_importance']
        self.training_history = model_data['training_history']
        logger.info(f"모델 로드: {filepath}")


def demo_random_forest_predictor():
    """Random Forest 예측 모델 데모"""
    print("=" * 60)
    print("Random Forest 추계액 예측 모델 데모")
    print("=" * 60)

    # 샘플 데이터 생성
    np.random.seed(42)
    n_samples = 1000

    data = {
        '나이': np.random.randint(25, 65, n_samples),
        '근속년수': np.random.randint(1, 30, n_samples),
        '급여': np.random.randint(3000, 15000, n_samples),
        '직급': np.random.choice(['사원', '대리', '과장', '차장', '부장'], n_samples),
        '부서': np.random.choice(['영업', '개발', '관리', '재무'], n_samples),
        '성별': np.random.choice(['남', '여'], n_samples)
    }
    df = pd.DataFrame(data)

    # 추계액 생성 (복잡한 비선형 관계)
    df['추계액'] = (
        df['급여'] * df['근속년수'] * 0.8 +
        df['나이'] * 500 +
        (df['급여'] ** 1.2) * 0.1 +
        np.random.normal(0, 5000, n_samples)
    )

    print(f"\n1. 데이터 로드: {len(df)} 건")
    print(df.head())

    # 모델 생성 및 학습
    predictor = RandomForestPredictor(n_estimators=100, max_depth=20)

    # 특징 준비
    X = predictor.prepare_features(df)
    y = df['추계액']

    print(f"\n2. 특징 준비 완료: {X.shape[1]} 개 특징")
    print(X.columns.tolist()[:10], "...")

    # 학습
    print("\n3. 모델 학습...")
    metrics = predictor.train(X, y, validation_split=0.2)

    print("\n4. 학습 결과:")
    print(f"   - 학습 RMSE: {metrics['train_rmse']:,.2f}")
    print(f"   - 검증 RMSE: {metrics['val_rmse']:,.2f}")
    print(f"   - 학습 R2: {metrics['train_r2']:.4f}")
    print(f"   - 검증 R2: {metrics['val_r2']:.4f}")
    print(f"   - 검증 MAPE: {metrics['val_mape']:.2f}%")
    print(f"   - CV RMSE: {metrics['cv_rmse_mean']:,.2f} ± {metrics['cv_rmse_std']:,.2f}")

    # Feature importance
    print("\n5. 중요 특징 Top 10:")
    importance = predictor.get_feature_importance(10)
    for idx, row in importance.iterrows():
        print(f"   {row['feature']:20s}: {row['importance']:.4f}")

    # 예측 테스트
    print("\n6. 예측 테스트:")
    test_samples = df.sample(5)
    X_test = predictor.prepare_features(test_samples)

    predictions, confidence = predictor.predict_with_confidence(X_test)

    for i, (idx, row) in enumerate(test_samples.iterrows()):
        actual = row['추계액']
        predicted = predictions[i]
        conf = confidence[i]

        validation = predictor.validate_prediction(actual, predicted)

        print(f"\n   샘플 {i+1}:")
        print(f"   - 나이: {row['나이']}, 근속: {row['근속년수']}, 급여: {row['급여']:,}")
        print(f"   - 실제: {actual:,.0f}")
        print(f"   - 예측: {predicted:,.0f} (신뢰도: {conf:.2%})")
        print(f"   - 오차: {validation['error']:,.0f} ({validation['error_percent']:.2f}%)")
        print(f"   - 검증: {'✓ 통과' if validation['is_valid'] else '✗ 실패'} ({validation['severity']})")

    # 모델 저장
    model_path = "D:/dev/kihoon_/claude_260110/models/rf_predictor.pkl"
    predictor.save_model(model_path)
    print(f"\n7. 모델 저장: {model_path}")

    print("\n" + "=" * 60)
    print("데모 완료!")
    print("=" * 60)


if __name__ == "__main__":
    demo_random_forest_predictor()
