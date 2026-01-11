"""
Gradient Boosting 예측 모델
K-IFRS 1019 추계액 예측 및 검증을 위한 Gradient Boosting 기반 모델
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
from datetime import datetime
from typing import Dict, List, Tuple, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GradientBoostingPredictor:
    """
    Gradient Boosting 기반 추계액 예측 모델

    특징:
    - 순차적 학습으로 오차 최소화
    - 높은 예측 정확도
    - 잔차(residual) 기반 학습
    - 다양한 손실 함수 지원
    """

    def __init__(self,
                 n_estimators: int = 100,
                 learning_rate: float = 0.1,
                 max_depth: int = 3,
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 subsample: float = 1.0,
                 loss: str = 'squared_error',
                 random_state: int = 42):
        """
        Args:
            n_estimators: 부스팅 단계 수
            learning_rate: 학습률
            max_depth: 최대 트리 깊이
            min_samples_split: 분할 최소 샘플 수
            min_samples_leaf: 리프 최소 샘플 수
            subsample: 서브샘플 비율 (0-1)
            loss: 손실 함수 ('squared_error', 'absolute_error', 'huber', 'quantile')
            random_state: 랜덤 시드
        """
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            subsample=subsample,
            loss=loss,
            random_state=random_state,
            verbose=0
        )
        self.feature_names = None
        self.feature_importance = None
        self.training_history = []
        self.staged_predictions = None  # 학습 단계별 예측

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        학습용 특징 준비

        Args:
            df: 원본 데이터프레임

        Returns:
            특징 데이터프레임
        """
        features = df.copy()
        feature_cols = []

        # 1. 기본 특징
        if '나이' in features.columns:
            feature_cols.append('나이')
            features['나이_제곱'] = features['나이'] ** 2
            features['나이_세제곱'] = features['나이'] ** 3
            features['나이_log'] = np.log1p(features['나이'])
            feature_cols.extend(['나이_제곱', '나이_세제곱', '나이_log'])

        if '근속년수' in features.columns:
            feature_cols.append('근속년수')
            features['근속_제곱'] = features['근속년수'] ** 2
            features['근속_log'] = np.log1p(features['근속년수'])
            feature_cols.extend(['근속_제곱', '근속_log'])

        if '급여' in features.columns:
            feature_cols.append('급여')
            features['급여_log'] = np.log1p(features['급여'])
            features['급여_sqrt'] = np.sqrt(features['급여'])
            feature_cols.extend(['급여_log', '급여_sqrt'])

        # 2. 복합 특징
        if '나이' in features.columns and '급여' in features.columns:
            features['나이_급여_곱'] = features['나이'] * features['급여'] / 1000
            features['나이_급여_비율'] = features['나이'] / (features['급여'] / 1000 + 1)
            feature_cols.extend(['나이_급여_곱', '나이_급여_비율'])

        if '근속년수' in features.columns and '급여' in features.columns:
            features['근속_급여_곱'] = features['근속년수'] * features['급여'] / 1000
            features['평균_연봉증가'] = features['급여'] / (features['근속년수'] + 1)
            feature_cols.extend(['근속_급여_곱', '평균_연봉증가'])

        if '나이' in features.columns and '근속년수' in features.columns:
            features['입사나이'] = features['나이'] - features['근속년수']
            features['나이_근속_비율'] = features['나이'] / (features['근속년수'] + 1)
            feature_cols.extend(['입사나이', '나이_근속_비율'])

        # 3. 3차 상호작용
        if all(col in features.columns for col in ['나이', '근속년수', '급여']):
            features['3차_곱'] = (features['나이'] * features['근속년수'] * features['급여']) / 1000000
            feature_cols.append('3차_곱')

        # 4. 범주형 변수 인코딩
        categorical_cols = ['직급', '부서', '성별', '고용형태']
        for col in categorical_cols:
            if col in features.columns:
                # 원-핫 인코딩
                dummies = pd.get_dummies(features[col], prefix=col, drop_first=True)
                features = pd.concat([features, dummies], axis=1)
                feature_cols.extend(dummies.columns.tolist())

        # 5. 그룹 통계 특징
        if '부서' in features.columns:
            for value_col in ['급여', '나이', '근속년수']:
                if value_col in features.columns:
                    group_stats = features.groupby('부서')[value_col].agg(['mean', 'median', 'std', 'min', 'max'])
                    group_stats.columns = [f'부서_{value_col}_{stat}' for stat in ['평균', '중간', '편차', '최소', '최대']]
                    features = features.join(group_stats, on='부서')
                    feature_cols.extend(group_stats.columns.tolist())

        # 6. 비율 특징
        if '부서' in features.columns and '급여' in features.columns:
            dept_mean = features.groupby('부서')['급여'].transform('mean')
            features['급여_부서평균_비율'] = features['급여'] / (dept_mean + 1)
            feature_cols.append('급여_부서평균_비율')

        # NaN 처리
        features = features.fillna(0)

        # 무한대 처리
        features = features.replace([np.inf, -np.inf], 0)

        return features[feature_cols]

    def train(self,
              X: pd.DataFrame,
              y: pd.Series,
              validation_split: float = 0.2,
              optimize_hyperparameters: bool = False,
              early_stopping_rounds: int = None) -> Dict[str, Any]:
        """
        모델 학습

        Args:
            X: 특징 데이터
            y: 타겟 데이터 (추계액)
            validation_split: 검증 데이터 비율
            optimize_hyperparameters: 하이퍼파라미터 최적화 여부
            early_stopping_rounds: 조기 종료 라운드 수

        Returns:
            학습 결과 메트릭
        """
        logger.info(f"Gradient Boosting 학습 시작: {X.shape[0]} 샘플, {X.shape[1]} 특징")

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
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'max_depth': [3, 4, 5, 6],
                'min_samples_split': [2, 5, 10],
                'subsample': [0.8, 0.9, 1.0]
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
            if early_stopping_rounds:
                # 조기 종료 사용
                self.model.set_params(n_iter_no_change=early_stopping_rounds, validation_fraction=0.1)

            self.model.fit(X_train, y_train)

        # Feature importance 계산
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        # 학습 단계별 예측 저장 (오버피팅 분석용)
        self.staged_predictions = {
            'train': list(self.model.staged_predict(X_train)),
            'val': list(self.model.staged_predict(X_val))
        }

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

        # 학습 곡선 분석
        train_errors = [np.sqrt(mean_squared_error(y_train, pred)) for pred in self.staged_predictions['train']]
        val_errors = [np.sqrt(mean_squared_error(y_val, pred)) for pred in self.staged_predictions['val']]

        metrics['best_iteration'] = np.argmin(val_errors) + 1
        metrics['overfitting_gap'] = train_errors[-1] - val_errors[-1]

        # 학습 이력 저장
        training_record = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': len(X),
            'n_features': len(self.feature_names),
            'metrics': metrics,
            'learning_curve': {
                'train_errors': train_errors[::10],  # 10개마다 샘플링
                'val_errors': val_errors[::10]
            }
        }
        self.training_history.append(training_record)

        logger.info(f"학습 완료 - 검증 RMSE: {metrics['val_rmse']:.2f}, R2: {metrics['val_r2']:.4f}")
        logger.info(f"최적 반복: {metrics['best_iteration']}, 과적합 갭: {metrics['overfitting_gap']:.2f}")

        return metrics

    def predict(self, X: pd.DataFrame, n_iterations: int = None) -> np.ndarray:
        """
        추계액 예측

        Args:
            X: 특징 데이터
            n_iterations: 사용할 반복 횟수 (None이면 전체 사용)

        Returns:
            예측 추계액
        """
        if n_iterations is None:
            return self.model.predict(X)
        else:
            # 특정 반복까지만 예측
            predictions = list(self.model.staged_predict(X))
            return predictions[min(n_iterations - 1, len(predictions) - 1)]

    def predict_with_uncertainty(self, X: pd.DataFrame, n_quantiles: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        불확실성 구간과 함께 예측

        Args:
            X: 특징 데이터
            n_quantiles: 분위수 예측 개수

        Returns:
            (예측값, 하한, 상한)
        """
        # 기본 예측
        predictions = self.model.predict(X)

        # 학습 단계별 예측의 분산 계산
        if self.staged_predictions:
            # 마지막 50개 단계의 예측 분산 사용
            recent_stages = list(self.model.staged_predict(X))[-50:]
            std_predictions = np.std(recent_stages, axis=0)
        else:
            # 대안: 잔차 기반 추정
            std_predictions = predictions * 0.1  # 기본값

        # 95% 신뢰구간
        lower = predictions - 1.96 * std_predictions
        upper = predictions + 1.96 * std_predictions

        return predictions, lower, upper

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
            'severity': self._calculate_severity(error_percent),
            'confidence': self._calculate_confidence(error_percent)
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

    def _calculate_confidence(self, error_percent: float) -> float:
        """오차율 기반 신뢰도 계산"""
        return max(0, 1 - error_percent / 100)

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

    def get_learning_curve(self) -> Dict[str, List[float]]:
        """
        학습 곡선 반환

        Returns:
            {'train_errors': [...], 'val_errors': [...]}
        """
        if not self.training_history:
            raise ValueError("학습 이력이 없습니다.")

        return self.training_history[-1]['learning_curve']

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


def demo_gradient_boosting_predictor():
    """Gradient Boosting 예측 모델 데모"""
    print("=" * 60)
    print("Gradient Boosting 추계액 예측 모델 데모")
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

    # 추계액 생성 (복잡한 비선형 관계 + 노이즈)
    df['추계액'] = (
        df['급여'] * df['근속년수'] * 0.8 +
        df['나이'] * 500 +
        (df['급여'] ** 1.2) * 0.1 +
        df['근속년수'] ** 2 * 100 +
        np.where(df['직급'] == '부장', 50000, 0) +
        np.random.normal(0, 3000, n_samples)
    )

    print(f"\n1. 데이터 로드: {len(df)} 건")
    print(df.head())

    # 모델 생성 및 학습
    predictor = GradientBoostingPredictor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=4,
        subsample=0.8
    )

    # 특징 준비
    X = predictor.prepare_features(df)
    y = df['추계액']

    print(f"\n2. 특징 준비 완료: {X.shape[1]} 개 특징")
    print("주요 특징:", X.columns.tolist()[:15])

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
    print(f"   - 최적 반복: {metrics['best_iteration']}")
    print(f"   - 과적합 갭: {metrics['overfitting_gap']:,.2f}")

    # Feature importance
    print("\n5. 중요 특징 Top 10:")
    importance = predictor.get_feature_importance(10)
    for idx, row in importance.iterrows():
        bar = '█' * int(row['importance'] * 100)
        print(f"   {row['feature']:30s}: {bar} {row['importance']:.4f}")

    # 예측 테스트
    print("\n6. 예측 테스트:")
    test_samples = df.sample(5)
    X_test = predictor.prepare_features(test_samples)

    predictions, lower, upper = predictor.predict_with_uncertainty(X_test)

    for i, (idx, row) in enumerate(test_samples.iterrows()):
        actual = row['추계액']
        predicted = predictions[i]
        ci_lower = lower[i]
        ci_upper = upper[i]

        validation = predictor.validate_prediction(actual, predicted)

        print(f"\n   샘플 {i+1}:")
        print(f"   - 프로필: {row['나이']}세, {row['직급']}, {row['부서']}, 근속 {row['근속년수']}년, 급여 {row['급여']:,}")
        print(f"   - 실제: {actual:,.0f}")
        print(f"   - 예측: {predicted:,.0f} (95% CI: [{ci_lower:,.0f}, {ci_upper:,.0f}])")
        print(f"   - 오차: {validation['error']:,.0f} ({validation['error_percent']:.2f}%)")
        print(f"   - 신뢰도: {validation['confidence']:.2%}")
        print(f"   - 검증: {'✓ 통과' if validation['is_valid'] else '✗ 실패'} ({validation['severity']})")

    # 모델 저장
    model_path = "D:/dev/kihoon_/claude_260110/models/gb_predictor.pkl"
    predictor.save_model(model_path)
    print(f"\n7. 모델 저장: {model_path}")

    print("\n" + "=" * 60)
    print("데모 완료!")
    print("=" * 60)


if __name__ == "__main__":
    demo_gradient_boosting_predictor()
