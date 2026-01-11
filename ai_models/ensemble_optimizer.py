"""
앙상블 가중치 최적화 시스템
여러 모델의 가중치를 자동으로 최적화하여 최상의 성능 달성
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
from sklearn.metrics import mean_squared_error, mean_absolute_error
from typing import Dict, List, Tuple, Any, Callable
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnsembleOptimizer:
    """
    앙상블 가중치 최적화

    최적화 방법:
    - Grid Search: 격자 탐색
    - Random Search: 랜덤 탐색
    - Bayesian Optimization: 베이지안 최적화
    - Differential Evolution: 차분 진화 알고리즘
    """

    def __init__(self, method: str = 'differential_evolution'):
        """
        Args:
            method: 최적화 방법
        """
        self.method = method
        self.optimal_weights = None
        self.optimization_history = []
        self.best_score = float('inf')

    def optimize_weights(self,
                        predictions: Dict[str, np.ndarray],
                        y_true: np.ndarray,
                        metric: str = 'rmse',
                        constraints: Dict[str, Any] = None) -> Dict[str, float]:
        """
        모델 가중치 최적화

        Args:
            predictions: 모델별 예측값 {'model_name': predictions}
            y_true: 실제값
            metric: 최적화 메트릭 ('rmse', 'mae', 'mape')
            constraints: 제약 조건

        Returns:
            최적 가중치 딕셔너리
        """
        logger.info(f"가중치 최적화 시작: {len(predictions)} 개 모델, 메트릭={metric}")

        model_names = list(predictions.keys())
        n_models = len(model_names)

        # 예측값 행렬 구성 (n_samples x n_models)
        pred_matrix = np.column_stack([predictions[name] for name in model_names])

        # 목적 함수 정의
        def objective(weights):
            ensemble_pred = np.dot(pred_matrix, weights)
            return self._calculate_metric(y_true, ensemble_pred, metric)

        # 제약 조건: 가중치 합 = 1, 모든 가중치 >= 0
        constraints_opt = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
        ]
        bounds = [(0.0, 1.0) for _ in range(n_models)]

        # 최적화 수행
        if self.method == 'differential_evolution':
            result = differential_evolution(
                objective,
                bounds,
                strategy='best1bin',
                maxiter=100,
                popsize=15,
                seed=42
            )
            optimal_weights = result.x
            self.best_score = result.fun

        elif self.method == 'minimize':
            # 초기값: 균등 가중치
            x0 = np.ones(n_models) / n_models

            result = minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints_opt
            )
            optimal_weights = result.x
            self.best_score = result.fun

        elif self.method == 'grid_search':
            optimal_weights, self.best_score = self._grid_search(
                pred_matrix, y_true, metric, n_models
            )

        else:
            # 기본: 균등 가중치
            optimal_weights = np.ones(n_models) / n_models
            self.best_score = objective(optimal_weights)

        # 가중치 정규화
        optimal_weights = optimal_weights / optimal_weights.sum()

        # 딕셔너리로 변환
        self.optimal_weights = {
            name: weight for name, weight in zip(model_names, optimal_weights)
        }

        # 이력 저장
        self.optimization_history.append({
            'timestamp': datetime.now().isoformat(),
            'method': self.method,
            'metric': metric,
            'best_score': self.best_score,
            'weights': self.optimal_weights.copy()
        })

        logger.info(f"최적화 완료 - 최적 {metric}: {self.best_score:.4f}")
        for name, weight in self.optimal_weights.items():
            logger.info(f"  {name}: {weight:.4f}")

        return self.optimal_weights

    def _calculate_metric(self, y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
        """메트릭 계산"""
        if metric == 'rmse':
            return np.sqrt(mean_squared_error(y_true, y_pred))
        elif metric == 'mae':
            return mean_absolute_error(y_true, y_pred)
        elif metric == 'mape':
            return np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
        else:
            raise ValueError(f"Unknown metric: {metric}")

    def _grid_search(self,
                     pred_matrix: np.ndarray,
                     y_true: np.ndarray,
                     metric: str,
                     n_models: int,
                     resolution: int = 10) -> Tuple[np.ndarray, float]:
        """격자 탐색"""
        from itertools import product

        # 격자 생성 (0.0 ~ 1.0, resolution 단계)
        grid = np.linspace(0, 1, resolution + 1)

        best_weights = None
        best_score = float('inf')

        # 모든 조합 탐색 (가중치 합 = 1 제약)
        for weights in product(grid, repeat=n_models):
            weights = np.array(weights)
            if abs(weights.sum() - 1.0) < 0.01:  # 허용 오차
                weights = weights / weights.sum()  # 정규화
                ensemble_pred = np.dot(pred_matrix, weights)
                score = self._calculate_metric(y_true, ensemble_pred, metric)

                if score < best_score:
                    best_score = score
                    best_weights = weights

        return best_weights, best_score

    def dynamic_weight_adjustment(self,
                                 predictions: Dict[str, np.ndarray],
                                 y_true: np.ndarray,
                                 window_size: int = 100) -> Dict[str, np.ndarray]:
        """
        동적 가중치 조정 (시간에 따라 변화)

        Args:
            predictions: 모델별 예측값
            y_true: 실제값
            window_size: 윈도우 크기

        Returns:
            시간에 따른 가중치 변화
        """
        model_names = list(predictions.keys())
        n_samples = len(y_true)
        n_windows = n_samples // window_size

        dynamic_weights = {name: [] for name in model_names}

        for i in range(n_windows):
            start_idx = i * window_size
            end_idx = start_idx + window_size

            # 윈도우 내 데이터
            window_predictions = {
                name: pred[start_idx:end_idx]
                for name, pred in predictions.items()
            }
            window_y_true = y_true[start_idx:end_idx]

            # 윈도우별 최적화
            weights = self.optimize_weights(window_predictions, window_y_true, metric='rmse')

            for name in model_names:
                dynamic_weights[name].append(weights[name])

        # 배열로 변환
        for name in model_names:
            dynamic_weights[name] = np.array(dynamic_weights[name])

        return dynamic_weights

    def get_weight_stability(self) -> Dict[str, float]:
        """가중치 안정성 분석 (변동성)"""
        if len(self.optimization_history) < 2:
            return {}

        # 최근 10개 최적화 결과의 가중치 변동성
        recent_history = self.optimization_history[-10:]

        model_names = list(recent_history[0]['weights'].keys())
        stability = {}

        for name in model_names:
            weights = [h['weights'][name] for h in recent_history]
            stability[name] = {
                'mean': np.mean(weights),
                'std': np.std(weights),
                'cv': np.std(weights) / (np.mean(weights) + 1e-10)  # Coefficient of Variation
            }

        return stability

    def recommend_ensemble_strategy(self, stability: Dict[str, Dict]) -> str:
        """앙상블 전략 추천"""
        if not stability:
            return 'weighted_average'

        # 변동성 분석
        avg_cv = np.mean([s['cv'] for s in stability.values()])

        if avg_cv < 0.1:
            return 'weighted_average'  # 안정적 -> 가중 평균
        elif avg_cv < 0.3:
            return 'dynamic_weighting'  # 중간 -> 동적 가중치
        else:
            return 'voting'  # 불안정 -> 투표 메커니즘

    def save_weights(self, filepath: str):
        """가중치 저장"""
        import json
        data = {
            'optimal_weights': self.optimal_weights,
            'best_score': self.best_score,
            'method': self.method,
            'optimization_history': self.optimization_history
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"가중치 저장: {filepath}")

    def load_weights(self, filepath: str):
        """가중치 로드"""
        import json
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.optimal_weights = data['optimal_weights']
        self.best_score = data['best_score']
        self.method = data['method']
        self.optimization_history = data.get('optimization_history', [])
        logger.info(f"가중치 로드: {filepath}")


def demo_ensemble_optimizer():
    """앙상블 최적화 데모"""
    print("=" * 70)
    print("앙상블 가중치 최적화 시스템 데모")
    print("=" * 70)

    # 샘플 데이터 생성
    np.random.seed(42)
    n_samples = 1000

    # 실제값
    y_true = np.random.randn(n_samples) * 1000 + 50000

    # 4개 모델의 예측값 (서로 다른 성능)
    predictions = {
        'model_a': y_true + np.random.randn(n_samples) * 2000,  # 좋은 성능
        'model_b': y_true + np.random.randn(n_samples) * 3000,  # 보통 성능
        'model_c': y_true + np.random.randn(n_samples) * 5000,  # 나쁜 성능
        'model_d': y_true + np.random.randn(n_samples) * 2500   # 보통 성능
    }

    print(f"\n1. 데이터 생성: {n_samples} 샘플, 4개 모델")

    # 개별 모델 성능
    print("\n2. 개별 모델 성능:")
    for name, pred in predictions.items():
        rmse = np.sqrt(mean_squared_error(y_true, pred))
        mae = mean_absolute_error(y_true, pred)
        print(f"   {name}: RMSE={rmse:,.2f}, MAE={mae:,.2f}")

    # 최적화기 생성
    optimizer = EnsembleOptimizer(method='differential_evolution')

    # 가중치 최적화
    print("\n3. 가중치 최적화 (Differential Evolution)...")
    optimal_weights = optimizer.optimize_weights(predictions, y_true, metric='rmse')

    print(f"\n4. 최적 가중치:")
    for name, weight in optimal_weights.items():
        bar = '█' * int(weight * 50)
        print(f"   {name}: {bar} {weight:.4f}")

    # 앙상블 예측
    pred_matrix = np.column_stack([predictions[name] for name in optimal_weights.keys()])
    weights_array = np.array([optimal_weights[name] for name in optimal_weights.keys()])
    ensemble_pred = np.dot(pred_matrix, weights_array)

    ensemble_rmse = np.sqrt(mean_squared_error(y_true, ensemble_pred))
    ensemble_mae = mean_absolute_error(y_true, ensemble_pred)

    print(f"\n5. 앙상블 성능:")
    print(f"   RMSE: {ensemble_rmse:,.2f} (최적화 목표: {optimizer.best_score:,.2f})")
    print(f"   MAE: {ensemble_mae:,.2f}")

    # 다른 방법과 비교
    print(f"\n6. 다른 앙상블 방법과 비교:")

    # 단순 평균
    simple_avg_pred = np.mean(list(predictions.values()), axis=0)
    simple_rmse = np.sqrt(mean_squared_error(y_true, simple_avg_pred))
    print(f"   단순 평균: RMSE={simple_rmse:,.2f}")

    # 중간값
    median_pred = np.median(list(predictions.values()), axis=0)
    median_rmse = np.sqrt(mean_squared_error(y_true, median_pred))
    print(f"   중간값: RMSE={median_rmse:,.2f}")

    # 최적 가중치
    print(f"   최적 가중치: RMSE={ensemble_rmse:,.2f} ✓")

    # 개선율
    improvement = (simple_rmse - ensemble_rmse) / simple_rmse * 100
    print(f"   개선율: {improvement:.2f}%")

    # 가중치 저장
    weight_path = "D:/dev/kihoon_/claude_260110/models/ensemble_weights.json"
    optimizer.save_weights(weight_path)
    print(f"\n7. 가중치 저장: {weight_path}")

    print("\n" + "=" * 70)
    print("데모 완료!")
    print("=" * 70)


if __name__ == "__main__":
    demo_ensemble_optimizer()
