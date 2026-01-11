"""
추계액 예측 검증 시스템
K-IFRS 1019 추계액 예측을 위한 앙상블 통합 시스템
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import logging
from datetime import datetime
import json

# 개별 예측 모델 임포트
try:
    from predictor_rf import RandomForestPredictor
    from predictor_gb import GradientBoostingPredictor
    from predictor_xgb import XGBoostPredictor
    from predictor_lgbm import LightGBMPredictor
except ImportError:
    # 상대 경로로 시도
    import sys
    import os
    sys.path.append(os.path.dirname(__file__))
    from predictor_rf import RandomForestPredictor
    from predictor_gb import GradientBoostingPredictor
    from predictor_xgb import XGBoostPredictor
    from predictor_lgbm import LightGBMPredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BenefitPredictor:
    """
    추계액 예측 검증 시스템

    특징:
    - 4가지 모델 앙상블 (RF, GB, XGB, LGBM)
    - 가중 평균 예측
    - 신뢰도 기반 검증
    - 다층 검증 메커니즘
    """

    def __init__(self,
                 ensemble_method: str = 'weighted_average',
                 threshold_percent: float = 10.0):
        """
        Args:
            ensemble_method: 앙상블 방법 ('simple_average', 'weighted_average', 'voting')
            threshold_percent: 검증 허용 오차 (%)
        """
        self.ensemble_method = ensemble_method
        self.threshold_percent = threshold_percent

        # 개별 모델 초기화
        self.models = {
            'random_forest': RandomForestPredictor(),
            'gradient_boosting': GradientBoostingPredictor(),
            'xgboost': XGBoostPredictor(),
            'lightgbm': LightGBMPredictor()
        }

        # 모델 가중치 (성능 기반으로 동적 업데이트)
        self.model_weights = {
            'random_forest': 0.25,
            'gradient_boosting': 0.25,
            'xgboost': 0.25,
            'lightgbm': 0.25
        }

        self.training_history = []
        self.validation_history = []

    def train_all_models(self,
                        df: pd.DataFrame,
                        target_col: str = '추계액',
                        validation_split: float = 0.2) -> Dict[str, Any]:
        """
        모든 모델 학습

        Args:
            df: 학습 데이터프레임
            target_col: 타겟 컬럼명
            validation_split: 검증 데이터 비율

        Returns:
            모든 모델의 학습 결과
        """
        logger.info("=" * 60)
        logger.info("전체 모델 학습 시작")
        logger.info("=" * 60)

        results = {}
        all_metrics = []

        # 1. Random Forest
        logger.info("\n1. Random Forest 학습...")
        X_rf = self.models['random_forest'].prepare_features(df)
        y = df[target_col]
        metrics_rf = self.models['random_forest'].train(X_rf, y, validation_split)
        results['random_forest'] = metrics_rf
        all_metrics.append(('random_forest', metrics_rf))

        # 2. Gradient Boosting
        logger.info("\n2. Gradient Boosting 학습...")
        X_gb = self.models['gradient_boosting'].prepare_features(df)
        metrics_gb = self.models['gradient_boosting'].train(X_gb, y, validation_split)
        results['gradient_boosting'] = metrics_gb
        all_metrics.append(('gradient_boosting', metrics_gb))

        # 3. XGBoost
        logger.info("\n3. XGBoost 학습...")
        X_xgb = self.models['xgboost'].prepare_features(df)
        metrics_xgb = self.models['xgboost'].train(X_xgb, y, validation_split, verbose=False)
        results['xgboost'] = metrics_xgb
        all_metrics.append(('xgboost', metrics_xgb))

        # 4. LightGBM
        logger.info("\n4. LightGBM 학습...")
        X_lgbm, categorical_features = self.models['lightgbm'].prepare_features(df)
        self.models['lightgbm'].categorical_features = categorical_features
        metrics_lgbm = self.models['lightgbm'].train(X_lgbm, y, validation_split, verbose=0)
        results['lightgbm'] = metrics_lgbm
        all_metrics.append(('lightgbm', metrics_lgbm))

        # 가중치 자동 업데이트 (검증 RMSE 역수 기반)
        self._update_weights(all_metrics)

        # 학습 이력 저장
        training_record = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': len(df),
            'results': results,
            'weights': self.model_weights
        }
        self.training_history.append(training_record)

        # 결과 요약
        logger.info("\n" + "=" * 60)
        logger.info("학습 완료 - 모델별 성능 비교")
        logger.info("=" * 60)
        for model_name, metrics in all_metrics:
            logger.info(f"\n{model_name}:")
            logger.info(f"  검증 RMSE: {metrics['val_rmse']:,.2f}")
            logger.info(f"  검증 R2: {metrics['val_r2']:.4f}")
            logger.info(f"  검증 MAPE: {metrics['val_mape']:.2f}%")
            logger.info(f"  가중치: {self.model_weights[model_name]:.4f}")

        return results

    def _update_weights(self, metrics_list: List[Tuple[str, Dict]]):
        """검증 성능 기반 가중치 자동 업데이트"""
        # RMSE 역수 기반
        rmse_scores = {name: 1 / metrics['val_rmse'] for name, metrics in metrics_list}
        total_score = sum(rmse_scores.values())

        # 정규화
        self.model_weights = {name: score / total_score for name, score in rmse_scores.items()}

        logger.info("\n가중치 업데이트:")
        for name, weight in self.model_weights.items():
            logger.info(f"  {name}: {weight:.4f}")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        앙상블 예측

        Args:
            df: 예측할 데이터프레임

        Returns:
            예측 추계액 배열
        """
        predictions = {}

        # 각 모델의 예측
        X_rf = self.models['random_forest'].prepare_features(df)
        predictions['random_forest'] = self.models['random_forest'].predict(X_rf)

        X_gb = self.models['gradient_boosting'].prepare_features(df)
        predictions['gradient_boosting'] = self.models['gradient_boosting'].predict(X_gb)

        X_xgb = self.models['xgboost'].prepare_features(df)
        predictions['xgboost'] = self.models['xgboost'].predict(X_xgb)

        X_lgbm, _ = self.models['lightgbm'].prepare_features(df)
        predictions['lightgbm'] = self.models['lightgbm'].predict(X_lgbm)

        # 앙상블
        if self.ensemble_method == 'simple_average':
            # 단순 평균
            ensemble_pred = np.mean(list(predictions.values()), axis=0)
        elif self.ensemble_method == 'weighted_average':
            # 가중 평균
            ensemble_pred = sum(
                predictions[name] * self.model_weights[name]
                for name in predictions.keys()
            )
        elif self.ensemble_method == 'voting':
            # 중간값 투표
            ensemble_pred = np.median(list(predictions.values()), axis=0)
        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")

        return ensemble_pred

    def predict_with_details(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        상세 정보와 함께 예측

        Args:
            df: 예측할 데이터프레임

        Returns:
            예측 상세 정보
        """
        results = {
            'predictions': {},
            'confidence': [],
            'agreement': [],
            'ensemble': None
        }

        # 각 모델의 예측
        X_rf = self.models['random_forest'].prepare_features(df)
        pred_rf, conf_rf = self.models['random_forest'].predict_with_confidence(X_rf)
        results['predictions']['random_forest'] = pred_rf

        X_gb = self.models['gradient_boosting'].prepare_features(df)
        pred_gb, lower_gb, upper_gb = self.models['gradient_boosting'].predict_with_uncertainty(X_gb)
        results['predictions']['gradient_boosting'] = pred_gb

        X_xgb = self.models['xgboost'].prepare_features(df)
        pred_xgb, conf_xgb = self.models['xgboost'].predict_with_margin(X_xgb)
        results['predictions']['xgboost'] = pred_xgb

        X_lgbm, _ = self.models['lightgbm'].prepare_features(df)
        pred_lgbm, std_lgbm = self.models['lightgbm'].predict_with_variance(X_lgbm)
        results['predictions']['lightgbm'] = pred_lgbm

        # 앙상블 예측
        if self.ensemble_method == 'weighted_average':
            ensemble_pred = (
                pred_rf * self.model_weights['random_forest'] +
                pred_gb * self.model_weights['gradient_boosting'] +
                pred_xgb * self.model_weights['xgboost'] +
                pred_lgbm * self.model_weights['lightgbm']
            )
        else:
            predictions = [pred_rf, pred_gb, pred_xgb, pred_lgbm]
            ensemble_pred = np.mean(predictions, axis=0)

        results['ensemble'] = ensemble_pred

        # 모델 간 일치도 계산
        all_predictions = np.array([pred_rf, pred_gb, pred_xgb, pred_lgbm])
        std_across_models = np.std(all_predictions, axis=0)
        mean_across_models = np.mean(all_predictions, axis=0)
        coefficient_of_variation = std_across_models / (mean_across_models + 1)

        # 일치도 (낮을수록 모델들이 일치)
        results['agreement'] = 1 / (1 + coefficient_of_variation)

        # 통합 신뢰도
        results['confidence'] = results['agreement'] * np.mean([conf_rf, conf_xgb], axis=0)

        return results

    def validate_prediction(self,
                          actual: float,
                          predicted: float,
                          confidence: float = None) -> Dict[str, Any]:
        """
        예측 검증

        Args:
            actual: 실제 추계액
            predicted: 예측 추계액
            confidence: 신뢰도 (선택)

        Returns:
            검증 결과
        """
        error = actual - predicted
        error_percent = abs(error / (actual + 1)) * 100

        # 심각도 계산
        if error_percent <= 5:
            severity = 'low'
            level = 1
        elif error_percent <= 10:
            severity = 'medium'
            level = 2
        elif error_percent <= 20:
            severity = 'high'
            level = 3
        else:
            severity = 'critical'
            level = 4

        # 검증 통과 여부
        is_valid = error_percent <= self.threshold_percent

        # 조치 권장사항
        if is_valid:
            action = 'none'
            message = '검증 통과 - 추가 조치 불필요'
        elif error_percent <= 15:
            action = 'review'
            message = '검토 권장 - 약간의 오차 발생'
        elif error_percent <= 25:
            action = 'investigate'
            message = '조사 필요 - 상당한 오차 발생'
        else:
            action = 'alert'
            message = '긴급 확인 필요 - 심각한 오차 발생'

        result = {
            'actual': actual,
            'predicted': predicted,
            'error': error,
            'error_percent': error_percent,
            'is_valid': is_valid,
            'severity': severity,
            'severity_level': level,
            'confidence': confidence if confidence is not None else self._estimate_confidence(error_percent),
            'action': action,
            'message': message,
            'timestamp': datetime.now().isoformat()
        }

        # 검증 이력 저장
        self.validation_history.append(result)

        return result

    def _estimate_confidence(self, error_percent: float) -> float:
        """오차율 기반 신뢰도 추정"""
        return max(0, 1 - error_percent / 100)

    def batch_validate(self,
                      df: pd.DataFrame,
                      target_col: str = '추계액') -> pd.DataFrame:
        """
        배치 검증

        Args:
            df: 검증할 데이터프레임
            target_col: 타겟 컬럼명

        Returns:
            검증 결과 데이터프레임
        """
        logger.info(f"배치 검증 시작: {len(df)} 건")

        # 예측
        detail_results = self.predict_with_details(df)
        predictions = detail_results['ensemble']
        confidence = detail_results['confidence']
        agreement = detail_results['agreement']

        # 결과 데이터프레임 생성
        results_df = df.copy()
        results_df['예측_추계액'] = predictions
        results_df['신뢰도'] = confidence
        results_df['모델_일치도'] = agreement

        if target_col in df.columns:
            results_df['오차'] = df[target_col] - predictions
            results_df['오차율'] = abs(results_df['오차'] / (df[target_col] + 1)) * 100
            results_df['검증통과'] = results_df['오차율'] <= self.threshold_percent

            # 심각도
            results_df['심각도'] = pd.cut(
                results_df['오차율'],
                bins=[0, 5, 10, 20, float('inf')],
                labels=['low', 'medium', 'high', 'critical']
            )

            # 통계
            logger.info("\n검증 결과 통계:")
            logger.info(f"  총 건수: {len(results_df)}")
            logger.info(f"  통과: {results_df['검증통과'].sum()} ({results_df['검증통과'].mean()*100:.1f}%)")
            logger.info(f"  실패: {(~results_df['검증통과']).sum()}")
            logger.info(f"  평균 오차율: {results_df['오차율'].mean():.2f}%")
            logger.info(f"  평균 신뢰도: {results_df['신뢰도'].mean():.2%}")
            logger.info(f"\n심각도별 분포:")
            for severity in ['low', 'medium', 'high', 'critical']:
                count = (results_df['심각도'] == severity).sum()
                pct = count / len(results_df) * 100
                logger.info(f"  {severity}: {count} ({pct:.1f}%)")

        return results_df

    def get_model_comparison(self, df: pd.DataFrame, target_col: str = '추계액') -> pd.DataFrame:
        """
        모델별 성능 비교

        Args:
            df: 테스트 데이터프레임
            target_col: 타겟 컬럼명

        Returns:
            모델 비교 결과
        """
        detail_results = self.predict_with_details(df)
        actual = df[target_col].values

        comparison = []

        for model_name, predictions in detail_results['predictions'].items():
            rmse = np.sqrt(np.mean((actual - predictions) ** 2))
            mae = np.mean(np.abs(actual - predictions))
            mape = np.mean(np.abs((actual - predictions) / (actual + 1))) * 100
            r2 = 1 - np.sum((actual - predictions) ** 2) / np.sum((actual - actual.mean()) ** 2)

            comparison.append({
                'model': model_name,
                'rmse': rmse,
                'mae': mae,
                'mape': mape,
                'r2': r2,
                'weight': self.model_weights[model_name]
            })

        # 앙상블
        ensemble_pred = detail_results['ensemble']
        rmse_ens = np.sqrt(np.mean((actual - ensemble_pred) ** 2))
        mae_ens = np.mean(np.abs(actual - ensemble_pred))
        mape_ens = np.mean(np.abs((actual - ensemble_pred) / (actual + 1))) * 100
        r2_ens = 1 - np.sum((actual - ensemble_pred) ** 2) / np.sum((actual - actual.mean()) ** 2)

        comparison.append({
            'model': 'ensemble',
            'rmse': rmse_ens,
            'mae': mae_ens,
            'mape': mape_ens,
            'r2': r2_ens,
            'weight': 1.0
        })

        comparison_df = pd.DataFrame(comparison)
        comparison_df = comparison_df.sort_values('rmse')

        return comparison_df

    def save_models(self, directory: str):
        """모든 모델 저장"""
        import os
        os.makedirs(directory, exist_ok=True)

        for name, model in self.models.items():
            filepath = os.path.join(directory, f'{name}.pkl')
            model.save_model(filepath)

        # 메타데이터 저장
        metadata = {
            'ensemble_method': self.ensemble_method,
            'threshold_percent': self.threshold_percent,
            'model_weights': self.model_weights,
            'training_history': self.training_history
        }
        metadata_path = os.path.join(directory, 'metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        logger.info(f"모든 모델 저장 완료: {directory}")

    def load_models(self, directory: str):
        """모든 모델 로드"""
        import os

        for name, model in self.models.items():
            filepath = os.path.join(directory, f'{name}.pkl')
            if os.path.exists(filepath):
                model.load_model(filepath)

        # 메타데이터 로드
        metadata_path = os.path.join(directory, 'metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
                self.ensemble_method = metadata.get('ensemble_method', self.ensemble_method)
                self.threshold_percent = metadata.get('threshold_percent', self.threshold_percent)
                self.model_weights = metadata.get('model_weights', self.model_weights)
                self.training_history = metadata.get('training_history', [])

        logger.info(f"모든 모델 로드 완료: {directory}")


def demo_benefit_predictor():
    """추계액 예측 검증 시스템 데모"""
    print("=" * 70)
    print("추계액 예측 검증 시스템 데모")
    print("=" * 70)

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
        np.random.normal(0, 2000, n_samples)
    )

    print(f"\n1. 데이터 로드: {len(df)} 건")
    print(df.head())

    # 학습/테스트 분할
    train_size = int(len(df) * 0.8)
    train_df = df[:train_size]
    test_df = df[train_size:]

    # 예측 시스템 생성
    predictor = BenefitPredictor(
        ensemble_method='weighted_average',
        threshold_percent=10.0
    )

    # 전체 모델 학습
    print("\n2. 전체 모델 학습...")
    train_results = predictor.train_all_models(train_df, validation_split=0.2)

    # 테스트 데이터 예측
    print("\n3. 테스트 데이터 예측...")
    test_results = predictor.batch_validate(test_df)

    # 모델 비교
    print("\n4. 모델 성능 비교:")
    comparison = predictor.get_model_comparison(test_df)
    print(comparison.to_string(index=False))

    # 샘플 예측 상세
    print("\n5. 샘플 예측 상세:")
    samples = test_df.sample(3)
    detail = predictor.predict_with_details(samples)

    for i, (idx, row) in enumerate(samples.iterrows()):
        print(f"\n샘플 {i+1}:")
        print(f"  프로필: {row['나이']}세, {row['직급']}, {row['부서']}, 근속 {row['근속년수']}년, 급여 {row['급여']:,}")
        print(f"  실제: {row['추계액']:,.0f}")
        print(f"  예측:")
        for model_name, pred_array in detail['predictions'].items():
            print(f"    {model_name:20s}: {pred_array[i]:,.0f}")
        print(f"  앙상블: {detail['ensemble'][i]:,.0f}")
        print(f"  신뢰도: {detail['confidence'][i]:.2%}")
        print(f"  모델일치도: {detail['agreement'][i]:.2%}")

        validation = predictor.validate_prediction(
            row['추계액'],
            detail['ensemble'][i],
            detail['confidence'][i]
        )
        print(f"  오차: {validation['error']:,.0f} ({validation['error_percent']:.2f}%)")
        print(f"  검증: {'✓ 통과' if validation['is_valid'] else '✗ 실패'} [{validation['severity']}]")
        print(f"  조치: {validation['action']} - {validation['message']}")

    # 모델 저장
    model_dir = "D:/dev/kihoon_/claude_260110/models/ensemble"
    predictor.save_models(model_dir)
    print(f"\n6. 모델 저장: {model_dir}")

    print("\n" + "=" * 70)
    print("데모 완료!")
    print("=" * 70)


if __name__ == "__main__":
    demo_benefit_predictor()
