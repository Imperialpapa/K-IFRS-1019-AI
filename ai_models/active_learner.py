"""능동 학습 - 불확실한 샘플 우선 학습"""
import numpy as np
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)

class ActiveLearner:
    def select_samples(self, X, y_proba, n_samples: int = 10, strategy: str = 'uncertainty') -> List[int]:
        """학습할 샘플 선택"""
        if strategy == 'uncertainty':
            # 불확실성 기반 (확률이 0.5에 가까운 것)
            uncertainty = 1 - np.abs(y_proba - 0.5) * 2
            indices = np.argsort(uncertainty)[-n_samples:]
        elif strategy == 'margin':
            # 마진 기반 (예측 확률 차이가 작은 것)
            margin = np.abs(y_proba - 0.5)
            indices = np.argsort(margin)[:n_samples]
        else:
            # 랜덤
            indices = np.random.choice(len(X), n_samples, replace=False)

        logger.info(f"능동 학습 샘플 선택: {n_samples} 건 ({strategy})")
        return indices.tolist()

if __name__ == "__main__":
    learner = ActiveLearner()
    proba = np.array([0.9, 0.1, 0.6, 0.4, 0.8])
    indices = learner.select_samples(None, proba, n_samples=2)
    print(f"선택된 샘플: {indices}")
