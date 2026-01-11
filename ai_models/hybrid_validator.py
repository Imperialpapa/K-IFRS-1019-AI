"""하이브리드 검증 시스템 - 모든 AI 모델 통합"""
import sys
import os
sys.path.append(os.path.dirname(__file__))

import numpy as np
import pandas as pd
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class HybridValidator:
    """모든 AI 시스템 통합: 예측 + 분류 + 심각도 + 신뢰도"""

    def __init__(self):
        self.predictors = {}
        self.classifier = None
        self.severity_predictor = None
        self.optimizer = None

    def validate(self, data: pd.DataFrame) -> Dict[str, Any]:
        """종합 검증"""
        results = {
            'predictions': {},
            'ensemble_prediction': None,
            'error_type': None,
            'severity': None,
            'confidence': 0.0,
            'is_error': False,
            'recommendation': ''
        }

        # 1. 예측 (여러 모델)
        for name, predictor in self.predictors.items():
            try:
                X = predictor.prepare_features(data)
                pred = predictor.predict(X)[0]
                results['predictions'][name] = pred
            except:
                results['predictions'][name] = None

        # 2. 앙상블 예측
        if results['predictions']:
            results['ensemble_prediction'] = np.mean([p for p in results['predictions'].values() if p])

        # 3. 오류 분류
        if self.classifier:
            try:
                error_data = self._prepare_error_data(data, results)
                classification = self.classifier.classify_error(error_data)
                results['error_type'] = classification['error_type']
                results['confidence'] = classification['confidence']
            except:
                pass

        # 4. 심각도 예측
        if self.severity_predictor:
            try:
                assessment = self.severity_predictor.assess_severity(error_data)
                results['severity'] = assessment['severity']
                results['recommendation'] = assessment['recommended_action']
            except:
                pass

        # 5. 검증 판정
        if '실제값' in data.columns and results['ensemble_prediction']:
            error_rate = abs(data['실제값'].values[0] - results['ensemble_prediction']) / data['실제값'].values[0] * 100
            results['is_error'] = error_rate > 10.0

        return results

    def _prepare_error_data(self, data: pd.DataFrame, results: Dict) -> Dict:
        """오류 데이터 준비"""
        error_data = data.iloc[0].to_dict()
        error_data['예측값'] = results['ensemble_prediction']
        return error_data

if __name__ == "__main__":
    validator = HybridValidator()
    print("하이브리드 검증 시스템 초기화 완료")
