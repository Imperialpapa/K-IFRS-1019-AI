"""신뢰도 계산 시스템 - 예측 신뢰도 종합 평가"""
import numpy as np
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)

class ConfidenceCalculator:
    def calculate(self, model_confidences: Dict[str, float],
                  model_agreement: float,
                  historical_accuracy: Dict[str, float] = None) -> Dict[str, float]:
        """종합 신뢰도 계산"""
        # 1. 모델 평균 신뢰도
        avg_confidence = np.mean(list(model_confidences.values()))

        # 2. 모델 간 일치도
        agreement_score = model_agreement

        # 3. 역사적 정확도 (있는 경우)
        historical_score = 1.0
        if historical_accuracy:
            historical_score = np.mean(list(historical_accuracy.values()))

        # 가중 평균
        overall_confidence = (
            avg_confidence * 0.4 +
            agreement_score * 0.4 +
            historical_score * 0.2
        )

        return {
            'overall_confidence': overall_confidence,
            'model_confidence': avg_confidence,
            'agreement': agreement_score,
            'historical': historical_score,
            'level': self._get_confidence_level(overall_confidence)
        }

    def _get_confidence_level(self, confidence: float) -> str:
        """신뢰도 레벨"""
        if confidence >= 0.9:
            return 'very_high'
        elif confidence >= 0.75:
            return 'high'
        elif confidence >= 0.6:
            return 'medium'
        else:
            return 'low'

if __name__ == "__main__":
    calc = ConfidenceCalculator()
    model_confs = {'rf': 0.85, 'gb': 0.90, 'xgb': 0.88, 'lgbm': 0.87}
    agreement = 0.92
    result = calc.calculate(model_confs, agreement)
    print(f"신뢰도: {result['overall_confidence']:.2%} ({result['level']})")
