"""점진적 학습 - 새 데이터로 모델 업데이트"""
import numpy as np
from sklearn.linear_model import SGDRegressor
import logging

logger = logging.getLogger(__name__)

class IncrementalLearner:
    def __init__(self):
        self.model = SGDRegressor(random_state=42)
        self.is_fitted = False

    def partial_fit(self, X, y):
        """점진적 학습"""
        if not self.is_fitted:
            self.model.fit(X, y)
            self.is_fitted = True
        else:
            self.model.partial_fit(X, y)
        logger.info(f"점진적 학습 완료: {len(X)} 샘플")

    def predict(self, X):
        """예측"""
        return self.model.predict(X)

if __name__ == "__main__":
    learner = IncrementalLearner()
    X1 = np.random.randn(100, 5)
    y1 = np.random.randn(100)
    learner.partial_fit(X1, y1)
    print("점진적 학습 완료")
