"""
XGBoost 예측 모델
K-IFRS 1019 추계액 예측 및 검증을 위한 XGBoost 기반 모델
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class XGBoostPredictor:
    """
    XGBoost 기반 추계액 예측 모델

    특징:
    - 빠른 학습 속도
    - 정규화 기법 내장
    - GPU 가속 지원
    - 높은 예측 정확도
    - 결측치 자동 처리
    """

    def __init__(self,
                 n_estimators: int = 100,
                 learning_rate: float = 0.1,
                 max_depth: int = 6,
                 min_child_weight: int = 1,
                 subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 gamma: float = 0,
                 reg_alpha: float = 0,
                 reg_lambda: float = 1,
                 random_state: int = 42):
        """
        Args:
            n_estimators: 부스팅 라운드 수
            learning_rate: 학습률
            max_depth: 최대 트리 깊이
            min_child_weight: 최소 자식 가중치
            subsample: 행 서브샘플 비율
            colsample_bytree: 열 서브샘플 비율
            gamma: 최소 분할 손실 감소
            reg_alpha: L1 정규화
            reg_lambda: L2 정규화
            random_state: 랜덤 시드
        """
        self.params = {
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'max_depth': max_depth,
            'min_child_weight': min_child_weight,
            'subsample': subsample,
            'colsample_bytree': colsample_bytree,
            'gamma': gamma,
            'reg_alpha': reg_alpha,
            'reg_lambda': reg_lambda,
            'objective': 'reg:squarederror',
            'random_state': random_state,
            'n_jobs': -1,
            'tree_method': 'hist'  # 빠른 히스토그램 기반 학습
        }

        self.model = xgb.XGBRegressor(**self.params)
        self.feature_names = None
        self.feature_importance = None
        self.training_history = []
        self.evals_result = None  # 학습 과정 기록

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

        # 1. 수치형 기본 특징
        numeric_cols = ['나이', '근속년수', '급여']
        for col in numeric_cols:
            if col in features.columns:
                feature_cols.append(col)

                # 다항 특징
                features[f'{col}_제곱'] = features[col] ** 2
                features[f'{col}_log'] = np.log1p(features[col])
                features[f'{col}_sqrt'] = np.sqrt(features[col])
                feature_cols.extend([f'{col}_제곱', f'{col}_log', f'{col}_sqrt'])

                # 구간화
                if col == '나이':
                    features['나이_구간'] = pd.cut(features[col], bins=[0, 30, 40, 50, 60, 100],
                                                  labels=[1, 2, 3, 4, 5]).astype(float)
                    feature_cols.append('나이_구간')
                elif col == '근속년수':
                    features['근속_구간'] = pd.cut(features[col], bins=[0, 5, 10, 15, 20, 50],
                                                   labels=[1, 2, 3, 4, 5]).astype(float)
                    feature_cols.append('근속_구간')
                elif col == '급여':
                    features['급여_구간'] = pd.cut(features[col], bins=[0, 3000, 5000, 7000, 10000, 1000000],
                                                  labels=[1, 2, 3, 4, 5]).astype(float)
                    feature_cols.append('급여_구간')

        # 2. 2차 상호작용
        if '나이' in features.columns and '급여' in features.columns:
            features['나이_급여_곱'] = features['나이'] * features['급여'] / 10000
            features['나이_급여_비율'] = features['나이'] / (features['급여'] / 1000 + 1)
            features['급여_나이_비율'] = features['급여'] / (features['나이'] + 1)
            feature_cols.extend(['나이_급여_곱', '나이_급여_비율', '급여_나이_비율'])

        if '근속년수' in features.columns and '급여' in features.columns:
            features['근속_급여_곱'] = features['근속년수'] * features['급여'] / 10000
            features['평균_연봉증가'] = features['급여'] / (features['근속년수'] + 1)
            features['급여_근속_비율'] = features['급여'] / (features['근속년수'] + 1)
            feature_cols.extend(['근속_급여_곱', '평균_연봉증가', '급여_근속_비율'])

        if '나이' in features.columns and '근속년수' in features.columns:
            features['입사나이'] = features['나이'] - features['근속년수']
            features['나이_근속_비율'] = features['나이'] / (features['근속년수'] + 1)
            features['근속_나이_비율'] = features['근속년수'] / (features['나이'] + 1)
            feature_cols.extend(['입사나이', '나이_근속_비율', '근속_나이_비율'])

        # 3. 3차 상호작용
        if all(col in features.columns for col in ['나이', '근속년수', '급여']):
            features['3차_곱'] = (features['나이'] * features['근속년수'] * features['급여']) / 1000000
            features['복합_지수1'] = (features['나이'] * features['급여']) / (features['근속년수'] + 1) / 1000
            features['복합_지수2'] = (features['근속년수'] * features['급여']) / (features['나이'] + 1) / 100
            feature_cols.extend(['3차_곱', '복합_지수1', '복합_지수2'])

        # 4. 범주형 변수 인코딩 (XGBoost는 숫자만 처리)
        categorical_cols = ['직급', '부서', '성별', '고용형태']
        for col in categorical_cols:
            if col in features.columns:
                # 레이블 인코딩
                features[f'{col}_코드'] = pd.Categorical(features[col]).codes
                feature_cols.append(f'{col}_코드')

                # 원-핫 인코딩
                dummies = pd.get_dummies(features[col], prefix=col, drop_first=True)
                features = pd.concat([features, dummies], axis=1)
                feature_cols.extend(dummies.columns.tolist())

        # 5. 그룹 통계 특징
        for group_col in ['부서', '직급']:
            if group_col in features.columns:
                for value_col in ['급여', '나이', '근속년수']:
                    if value_col in features.columns:
                        # 평균, 중간값, 표준편차
                        group_mean = features.groupby(group_col)[value_col].transform('mean')
                        group_median = features.groupby(group_col)[value_col].transform('median')
                        group_std = features.groupby(group_col)[value_col].transform('std')

                        features[f'{group_col}_{value_col}_평균'] = group_mean
                        features[f'{group_col}_{value_col}_중간'] = group_median
                        features[f'{group_col}_{value_col}_편차'] = group_std
                        features[f'{value_col}_{group_col}_차이'] = features[value_col] - group_mean
                        features[f'{value_col}_{group_col}_비율'] = features[value_col] / (group_mean + 1)

                        feature_cols.extend([
                            f'{group_col}_{value_col}_평균',
                            f'{group_col}_{value_col}_중간',
                            f'{group_col}_{value_col}_편차',
                            f'{value_col}_{group_col}_차이',
                            f'{value_col}_{group_col}_비율'
                        ])

        # 6. 순위 특징
        for col in ['급여', '나이', '근속년수']:
            if col in features.columns:
                features[f'{col}_순위'] = features[col].rank(pct=True)  # 백분위 순위
                feature_cols.append(f'{col}_순위')

        # NaN 처리 (XGBoost는 NaN 처리 가능하지만 명시적 처리)
        features = features.fillna(-999)  # XGBoost가 인식할 수 있는 특수값

        # 무한대 처리
        features = features.replace([np.inf, -np.inf], -999)

        return features[feature_cols]

    def train(self,
              X: pd.DataFrame,
              y: pd.Series,
              validation_split: float = 0.2,
              early_stopping_rounds: int = 50,
              verbose: bool = True) -> Dict[str, Any]:
        """
        모델 학습

        Args:
            X: 특징 데이터
            y: 타겟 데이터 (추계액)
            validation_split: 검증 데이터 비율
            early_stopping_rounds: 조기 종료 라운드 수
            verbose: 학습 과정 출력 여부

        Returns:
            학습 결과 메트릭
        """
        logger.info(f"XGBoost 학습 시작: {X.shape[0]} 샘플, {X.shape[1]} 특징")

        # 특징 이름 저장
        self.feature_names = X.columns.tolist()

        # 학습/검증 분할
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42
        )

        # 학습 (조기 종료 사용)
        eval_set = [(X_train, y_train), (X_val, y_val)]

        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds,
            verbose=verbose
        )

        # 학습 과정 기록
        self.evals_result = self.model.evals_result()

        # Feature importance 계산 (여러 방법)
        importance_gain = self.model.get_booster().get_score(importance_type='gain')
        importance_weight = self.model.get_booster().get_score(importance_type='weight')
        importance_cover = self.model.get_booster().get_score(importance_type='cover')

        # 데이터프레임으로 정리
        importance_df = pd.DataFrame({
            'feature': list(importance_gain.keys()),
            'gain': [importance_gain.get(f, 0) for f in importance_gain.keys()],
            'weight': [importance_weight.get(f, 0) for f in importance_gain.keys()],
            'cover': [importance_cover.get(f, 0) for f in importance_gain.keys()]
        }).sort_values('gain', ascending=False)

        # 특징 이름 복원
        feature_map = {f'f{i}': name for i, name in enumerate(self.feature_names)}
        importance_df['feature'] = importance_df['feature'].map(lambda x: feature_map.get(x, x))

        self.feature_importance = importance_df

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
            'val_mape': np.mean(np.abs((y_val - y_val_pred) / (y_val + 1))) * 100,
            'best_iteration': self.model.best_iteration,
            'best_score': self.model.best_score
        }

        # 학습 이력 저장
        training_record = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': len(X),
            'n_features': len(self.feature_names),
            'metrics': metrics,
            'params': self.params
        }
        self.training_history.append(training_record)

        logger.info(f"학습 완료 - 검증 RMSE: {metrics['val_rmse']:.2f}, R2: {metrics['val_r2']:.4f}")
        logger.info(f"최적 반복: {metrics['best_iteration']}, 최적 점수: {metrics['best_score']:.4f}")

        return metrics

    def predict(self, X: pd.DataFrame, ntree_limit: Optional[int] = None) -> np.ndarray:
        """
        추계액 예측

        Args:
            X: 특징 데이터
            ntree_limit: 사용할 트리 개수 제한

        Returns:
            예측 추계액
        """
        if ntree_limit:
            return self.model.predict(X, iteration_range=(0, ntree_limit))
        else:
            return self.model.predict(X)

    def predict_with_leaf(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        리프 노드 인덱스와 함께 예측

        Args:
            X: 특징 데이터

        Returns:
            (예측값, 리프 인덱스)
        """
        predictions = self.model.predict(X)
        leaf_indices = self.model.apply(X)  # 각 샘플이 속한 리프 노드

        return predictions, leaf_indices

    def predict_with_margin(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        마진(신뢰도)과 함께 예측

        Args:
            X: 특징 데이터

        Returns:
            (예측값, 마진)
        """
        predictions = self.model.predict(X)

        # 마진: 변환 전 원시 예측값 (클수록 신뢰도 높음)
        margins = self.model.predict(X, output_margin=True)

        # 신뢰도로 변환 (정규화)
        confidence = 1 / (1 + np.exp(-np.abs(margins) / 10000))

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

    def get_feature_importance(self, top_n: int = 10, importance_type: str = 'gain') -> pd.DataFrame:
        """
        중요 특징 반환

        Args:
            top_n: 상위 N개 특징
            importance_type: 중요도 타입 ('gain', 'weight', 'cover')

        Returns:
            특징 중요도 데이터프레임
        """
        if self.feature_importance is None:
            raise ValueError("모델이 학습되지 않았습니다.")

        return self.feature_importance.nlargest(top_n, importance_type)

    def save_model(self, filepath: str):
        """모델 저장"""
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance,
            'training_history': self.training_history,
            'params': self.params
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
        self.params = model_data.get('params', self.params)
        logger.info(f"모델 로드: {filepath}")


def demo_xgboost_predictor():
    """XGBoost 예측 모델 데모"""
    print("=" * 60)
    print("XGBoost 추계액 예측 모델 데모")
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

    # 추계액 생성
    df['추계액'] = (
        df['급여'] * df['근속년수'] * 0.8 +
        df['나이'] * 500 +
        (df['급여'] ** 1.2) * 0.1 +
        df['근속년수'] ** 2 * 100 +
        np.where(df['직급'] == '부장', 50000, 0) +
        np.where(df['부서'] == '개발', 20000, 0) +
        np.random.normal(0, 2500, n_samples)
    )

    print(f"\n1. 데이터 로드: {len(df)} 건")
    print(df.head())

    # 모델 생성 및 학습
    predictor = XGBoostPredictor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0
    )

    # 특징 준비
    X = predictor.prepare_features(df)
    y = df['추계액']

    print(f"\n2. 특징 준비 완료: {X.shape[1]} 개 특징")
    print("샘플 특징:", X.columns.tolist()[:20])

    # 학습
    print("\n3. 모델 학습...")
    metrics = predictor.train(X, y, validation_split=0.2, early_stopping_rounds=30, verbose=False)

    print("\n4. 학습 결과:")
    print(f"   - 학습 RMSE: {metrics['train_rmse']:,.2f}")
    print(f"   - 검증 RMSE: {metrics['val_rmse']:,.2f}")
    print(f"   - 학습 R2: {metrics['train_r2']:.4f}")
    print(f"   - 검증 R2: {metrics['val_r2']:.4f}")
    print(f"   - 검증 MAPE: {metrics['val_mape']:.2f}%")
    print(f"   - 최적 반복: {metrics['best_iteration']}")
    print(f"   - 최적 점수: {metrics['best_score']:.4f}")

    # Feature importance
    print("\n5. 중요 특징 Top 10 (Gain 기준):")
    importance = predictor.get_feature_importance(10, importance_type='gain')
    for idx, row in importance.iterrows():
        bar = '█' * int(row['gain'] / importance['gain'].max() * 50)
        print(f"   {row['feature']:35s}: {bar} {row['gain']:.2f}")

    # 예측 테스트
    print("\n6. 예측 테스트:")
    test_samples = df.sample(5)
    X_test = predictor.prepare_features(test_samples)

    predictions, confidence = predictor.predict_with_margin(X_test)

    for i, (idx, row) in enumerate(test_samples.iterrows()):
        actual = row['추계액']
        predicted = predictions[i]
        conf = confidence[i]

        validation = predictor.validate_prediction(actual, predicted)

        print(f"\n   샘플 {i+1}:")
        print(f"   - 프로필: {row['나이']}세, {row['직급']}, {row['부서']}, 근속 {row['근속년수']}년")
        print(f"   - 급여: {row['급여']:,}만원")
        print(f"   - 실제 추계액: {actual:,.0f}원")
        print(f"   - 예측 추계액: {predicted:,.0f}원")
        print(f"   - 오차: {validation['error']:,.0f}원 ({validation['error_percent']:.2f}%)")
        print(f"   - 신뢰도: {conf:.2%}")
        print(f"   - 검증 결과: {'✓ 통과' if validation['is_valid'] else '✗ 실패'} [{validation['severity']}]")

    # 모델 저장
    model_path = "D:/dev/kihoon_/claude_260110/models/xgb_predictor.pkl"
    predictor.save_model(model_path)
    print(f"\n7. 모델 저장: {model_path}")

    print("\n" + "=" * 60)
    print("XGBoost 데모 완료!")
    print("=" * 60)


if __name__ == "__main__":
    demo_xgboost_predictor()
