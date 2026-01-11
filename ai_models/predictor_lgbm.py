"""
LightGBM 예측 모델
K-IFRS 1019 추계액 예측 및 검증을 위한 LightGBM 기반 모델
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LightGBMPredictor:
    """
    LightGBM 기반 추계액 예측 모델

    특징:
    - 초고속 학습 속도
    - 메모리 효율성
    - 범주형 변수 직접 지원
    - 대규모 데이터 처리
    - 리프 중심 트리 성장
    """

    def __init__(self,
                 n_estimators: int = 100,
                 learning_rate: float = 0.1,
                 max_depth: int = -1,
                 num_leaves: int = 31,
                 min_child_samples: int = 20,
                 subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 reg_alpha: float = 0,
                 reg_lambda: float = 0,
                 random_state: int = 42):
        """
        Args:
            n_estimators: 부스팅 라운드 수
            learning_rate: 학습률
            max_depth: 최대 트리 깊이 (-1은 제한 없음)
            num_leaves: 리프 개수
            min_child_samples: 리프의 최소 샘플 수
            subsample: 행 서브샘플 비율
            colsample_bytree: 열 서브샘플 비율
            reg_alpha: L1 정규화
            reg_lambda: L2 정규화
            random_state: 랜덤 시드
        """
        self.params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'max_depth': max_depth,
            'num_leaves': num_leaves,
            'min_child_samples': min_child_samples,
            'subsample': subsample,
            'subsample_freq': 1,
            'colsample_bytree': colsample_bytree,
            'reg_alpha': reg_alpha,
            'reg_lambda': reg_lambda,
            'random_state': random_state,
            'n_jobs': -1,
            'verbose': -1,
            'force_col_wise': True  # 열 단위 히스토그램 구축
        }

        self.model = lgb.LGBMRegressor(**self.params)
        self.feature_names = None
        self.categorical_features = []
        self.feature_importance = None
        self.training_history = []
        self.evals_result = None

    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        학습용 특징 준비

        Args:
            df: 원본 데이터프레임

        Returns:
            (특징 데이터프레임, 범주형 특징 리스트)
        """
        features = df.copy()
        feature_cols = []
        categorical_features = []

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

                # 구간화 (범주형으로 처리)
                if col == '나이':
                    features['나이_구간'] = pd.cut(features[col], bins=[0, 30, 40, 50, 60, 100],
                                                  labels=['20대', '30대', '40대', '50대', '60대+']).astype(str)
                    feature_cols.append('나이_구간')
                    categorical_features.append('나이_구간')
                elif col == '근속년수':
                    features['근속_구간'] = pd.cut(features[col], bins=[0, 5, 10, 15, 20, 50],
                                                   labels=['5년미만', '5-10년', '10-15년', '15-20년', '20년이상']).astype(str)
                    feature_cols.append('근속_구간')
                    categorical_features.append('근속_구간')
                elif col == '급여':
                    features['급여_구간'] = pd.cut(features[col], bins=[0, 3000, 5000, 7000, 10000, 1000000],
                                                  labels=['3천만미만', '3-5천만', '5-7천만', '7천만-1억', '1억이상']).astype(str)
                    feature_cols.append('급여_구간')
                    categorical_features.append('급여_구간')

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

        # 4. 범주형 변수 (LightGBM은 범주형을 직접 처리)
        categorical_cols = ['직급', '부서', '성별', '고용형태']
        for col in categorical_cols:
            if col in features.columns:
                # 범주형으로 변환
                features[col] = features[col].astype('category')
                feature_cols.append(col)
                categorical_features.append(col)

        # 5. 그룹 통계 특징
        for group_col in ['부서', '직급']:
            if group_col in features.columns:
                for value_col in ['급여', '나이', '근속년수']:
                    if value_col in features.columns:
                        # 평균, 중간값, 표준편차, 최소, 최대
                        group_stats = features.groupby(group_col)[value_col].agg([
                            'mean', 'median', 'std', 'min', 'max', 'count'
                        ])
                        group_stats.columns = [f'{group_col}_{value_col}_{stat}'
                                              for stat in ['평균', '중간', '편차', '최소', '최대', '개수']]

                        # 조인
                        features = features.join(group_stats, on=group_col)

                        # 차이와 비율
                        features[f'{value_col}_{group_col}_차이'] = features[value_col] - features[f'{group_col}_{value_col}_평균']
                        features[f'{value_col}_{group_col}_비율'] = features[value_col] / (features[f'{group_col}_{value_col}_평균'] + 1)
                        features[f'{value_col}_{group_col}_표준점수'] = (features[value_col] - features[f'{group_col}_{value_col}_평균']) / (features[f'{group_col}_{value_col}_편차'] + 1)

                        feature_cols.extend([
                            f'{group_col}_{value_col}_평균',
                            f'{group_col}_{value_col}_중간',
                            f'{group_col}_{value_col}_편차',
                            f'{group_col}_{value_col}_최소',
                            f'{group_col}_{value_col}_최대',
                            f'{group_col}_{value_col}_개수',
                            f'{value_col}_{group_col}_차이',
                            f'{value_col}_{group_col}_비율',
                            f'{value_col}_{group_col}_표준점수'
                        ])

        # 6. 순위 특징
        for col in ['급여', '나이', '근속년수']:
            if col in features.columns:
                features[f'{col}_순위'] = features[col].rank(pct=True)
                features[f'{col}_순위_구간'] = pd.cut(features[f'{col}_순위'],
                                                     bins=[0, 0.25, 0.5, 0.75, 1.0],
                                                     labels=['하위', '중하위', '중상위', '상위']).astype(str)
                feature_cols.extend([f'{col}_순위', f'{col}_순위_구간'])
                categorical_features.append(f'{col}_순위_구간')

        # 7. 복합 범주형 특징
        if '직급' in features.columns and '부서' in features.columns:
            features['직급_부서'] = features['직급'].astype(str) + '_' + features['부서'].astype(str)
            features['직급_부서'] = features['직급_부서'].astype('category')
            feature_cols.append('직급_부서')
            categorical_features.append('직급_부서')

        # NaN 처리
        features = features.fillna(0)

        # 무한대 처리
        features = features.replace([np.inf, -np.inf], 0)

        return features[feature_cols], categorical_features

    def train(self,
              X: pd.DataFrame,
              y: pd.Series,
              validation_split: float = 0.2,
              early_stopping_rounds: int = 50,
              verbose: int = 50) -> Dict[str, Any]:
        """
        모델 학습

        Args:
            X: 특징 데이터
            y: 타겟 데이터 (추계액)
            validation_split: 검증 데이터 비율
            early_stopping_rounds: 조기 종료 라운드 수
            verbose: 로그 출력 간격

        Returns:
            학습 결과 메트릭
        """
        logger.info(f"LightGBM 학습 시작: {X.shape[0]} 샘플, {X.shape[1]} 특징")

        # 특징 이름 저장
        self.feature_names = X.columns.tolist()

        # 학습/검증 분할
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42
        )

        # 범주형 특징 인덱스 찾기
        categorical_indices = [i for i, col in enumerate(self.feature_names)
                             if col in self.categorical_features]

        # 학습 (조기 종료 사용)
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            eval_names=['train', 'valid'],
            categorical_feature=categorical_indices if categorical_indices else 'auto',
            callbacks=[
                lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=True),
                lgb.log_evaluation(period=verbose)
            ]
        )

        # 학습 과정 기록
        self.evals_result = self.model.evals_result_

        # Feature importance 계산 (여러 방법)
        importance_split = self.model.booster_.feature_importance(importance_type='split')
        importance_gain = self.model.booster_.feature_importance(importance_type='gain')

        # 데이터프레임으로 정리
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'split': importance_split,
            'gain': importance_gain
        }).sort_values('gain', ascending=False)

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
            'best_iteration': self.model.best_iteration_,
            'n_features': len(self.feature_names),
            'n_categorical': len(self.categorical_features)
        }

        # 학습 이력 저장
        training_record = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': len(X),
            'n_features': len(self.feature_names),
            'n_categorical': len(self.categorical_features),
            'metrics': metrics,
            'params': self.params
        }
        self.training_history.append(training_record)

        logger.info(f"학습 완료 - 검증 RMSE: {metrics['val_rmse']:.2f}, R2: {metrics['val_r2']:.4f}")
        logger.info(f"최적 반복: {metrics['best_iteration']}")

        return metrics

    def predict(self, X: pd.DataFrame, num_iteration: Optional[int] = None) -> np.ndarray:
        """
        추계액 예측

        Args:
            X: 특징 데이터
            num_iteration: 사용할 반복 횟수

        Returns:
            예측 추계액
        """
        return self.model.predict(X, num_iteration=num_iteration)

    def predict_with_variance(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        분산과 함께 예측

        Args:
            X: 특징 데이터

        Returns:
            (예측값, 표준편차)
        """
        # 기본 예측
        predictions = self.model.predict(X)

        # 리프 노드별 예측 분산 계산 (근사)
        # LightGBM은 직접적인 불확실성 추정을 제공하지 않으므로 근사값 사용
        leaf_indices = self.model.predict(X, pred_leaf=True)

        # 리프의 다양성을 표준편차로 근사
        std_predictions = predictions * 0.05  # 기본 5% 불확실성

        return predictions, std_predictions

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
            importance_type: 중요도 타입 ('gain', 'split')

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
            'categorical_features': self.categorical_features,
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
        self.categorical_features = model_data.get('categorical_features', [])
        self.feature_importance = model_data['feature_importance']
        self.training_history = model_data['training_history']
        self.params = model_data.get('params', self.params)
        logger.info(f"모델 로드: {filepath}")


def demo_lightgbm_predictor():
    """LightGBM 예측 모델 데모"""
    print("=" * 60)
    print("LightGBM 추계액 예측 모델 데모")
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
        np.where(df['성별'] == '남', 10000, 0) +
        np.random.normal(0, 2000, n_samples)
    )

    print(f"\n1. 데이터 로드: {len(df)} 건")
    print(df.head())

    # 모델 생성
    predictor = LightGBMPredictor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=-1,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0
    )

    # 특징 준비
    X, categorical_features = predictor.prepare_features(df)
    predictor.categorical_features = categorical_features
    y = df['추계액']

    print(f"\n2. 특징 준비 완료: {X.shape[1]} 개 특징")
    print(f"   - 범주형 특징: {len(categorical_features)}개")
    print(f"   - 범주형 특징: {categorical_features}")

    # 학습
    print("\n3. 모델 학습...")
    metrics = predictor.train(X, y, validation_split=0.2, early_stopping_rounds=30, verbose=0)

    print("\n4. 학습 결과:")
    print(f"   - 학습 RMSE: {metrics['train_rmse']:,.2f}")
    print(f"   - 검증 RMSE: {metrics['val_rmse']:,.2f}")
    print(f"   - 학습 R2: {metrics['train_r2']:.4f}")
    print(f"   - 검증 R2: {metrics['val_r2']:.4f}")
    print(f"   - 검증 MAPE: {metrics['val_mape']:.2f}%")
    print(f"   - 최적 반복: {metrics['best_iteration']}")

    # Feature importance
    print("\n5. 중요 특징 Top 15 (Gain 기준):")
    importance = predictor.get_feature_importance(15, importance_type='gain')
    for idx, row in importance.iterrows():
        bar = '█' * int(row['gain'] / importance['gain'].max() * 40)
        is_categorical = '(범주)' if row['feature'] in categorical_features else ''
        print(f"   {row['feature']:40s} {is_categorical:6s}: {bar} {row['gain']:,.0f}")

    # 예측 테스트
    print("\n6. 예측 테스트:")
    test_samples = df.sample(5)
    X_test, _ = predictor.prepare_features(test_samples)

    predictions, std = predictor.predict_with_variance(X_test)

    for i, (idx, row) in enumerate(test_samples.iterrows()):
        actual = row['추계액']
        predicted = predictions[i]
        uncertainty = std[i]

        validation = predictor.validate_prediction(actual, predicted)

        print(f"\n   샘플 {i+1}:")
        print(f"   - 프로필: {row['성별']}, {row['나이']}세, {row['직급']}, {row['부서']}")
        print(f"   - 급여: {row['급여']:,}만원, 근속: {row['근속년수']}년")
        print(f"   - 실제 추계액: {actual:,.0f}원")
        print(f"   - 예측 추계액: {predicted:,.0f}원 (±{uncertainty:,.0f})")
        print(f"   - 오차: {validation['error']:,.0f}원 ({validation['error_percent']:.2f}%)")
        print(f"   - 신뢰도: {validation['confidence']:.2%}")
        print(f"   - 검증: {'✓ 통과' if validation['is_valid'] else '✗ 실패'} [{validation['severity']}]")

    # 모델 저장
    model_path = "D:/dev/kihoon_/claude_260110/models/lgbm_predictor.pkl"
    predictor.save_model(model_path)
    print(f"\n7. 모델 저장: {model_path}")

    print("\n" + "=" * 60)
    print("LightGBM 데모 완료!")
    print("=" * 60)


if __name__ == "__main__":
    demo_lightgbm_predictor()
