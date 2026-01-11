"""
오탐/미탐 감소 시스템
K-IFRS 1019 검증에서 오탐(False Positive)과 미탐(False Negative)을 최소화
"""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve, auc
import joblib
from datetime import datetime
from typing import Dict, List, Tuple, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FalsePositiveReducer:
    """
    오탐/미탐 감소 시스템

    전략:
    - 동적 임계값 조정
    - 앙상블 투표 메커니즘
    - 신뢰도 기반 필터링
    - 패턴 학습
    """

    def __init__(self,
                 target_fpr: float = 0.05,  # 목표 오탐률 5%
                 target_fnr: float = 0.02):  # 목표 미탐률 2%
        """
        Args:
            target_fpr: 목표 오탐률 (False Positive Rate)
            target_fnr: 목표 미탐률 (False Negative Rate)
        """
        self.target_fpr = target_fpr
        self.target_fnr = target_fnr

        # 기본 모델
        self.model = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=5,
            min_samples_split=10,
            random_state=42
        )

        # 확률 보정 모델
        self.calibrated_model = None

        # 임계값
        self.optimal_threshold = 0.5
        self.conservative_threshold = 0.7  # 오탐 감소용
        self.sensitive_threshold = 0.3     # 미탐 감소용

        # 통계
        self.performance_history = []
        self.feature_names = None

    def train(self,
              X: pd.DataFrame,
              y: pd.Series,
              validation_split: float = 0.2) -> Dict[str, Any]:
        """
        모델 학습 및 임계값 최적화

        Args:
            X: 특징 데이터
            y: 타겟 데이터 (0: 정상, 1: 오류)
            validation_split: 검증 데이터 비율

        Returns:
            학습 결과 메트릭
        """
        logger.info(f"오탐/미탐 감소 모델 학습 시작: {X.shape[0]} 샘플, {X.shape[1]} 특징")

        self.feature_names = X.columns.tolist()

        # 학습/검증 분할
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=y
        )

        # 1. 기본 모델 학습
        self.model.fit(X_train, y_train)

        # 2. 확률 보정 (Calibration)
        logger.info("확률 보정 중...")
        self.calibrated_model = CalibratedClassifierCV(
            self.model,
            method='isotonic',
            cv='prefit'
        )
        self.calibrated_model.fit(X_val, y_val)

        # 3. 검증 데이터로 임계값 최적화
        y_val_proba = self.calibrated_model.predict_proba(X_val)[:, 1]

        # 최적 임계값 찾기
        self.optimal_threshold = self._find_optimal_threshold(
            y_val, y_val_proba,
            target_fpr=self.target_fpr,
            target_fnr=self.target_fnr
        )

        # 보수적/민감 임계값 설정
        self.conservative_threshold = self._find_conservative_threshold(y_val, y_val_proba)
        self.sensitive_threshold = self._find_sensitive_threshold(y_val, y_val_proba)

        # 4. 성능 평가
        y_val_pred = (y_val_proba >= self.optimal_threshold).astype(int)
        metrics = self._calculate_metrics(y_val, y_val_pred, y_val_proba)

        # 성능 이력 저장
        performance_record = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': len(X),
            'optimal_threshold': self.optimal_threshold,
            'conservative_threshold': self.conservative_threshold,
            'sensitive_threshold': self.sensitive_threshold,
            'metrics': metrics
        }
        self.performance_history.append(performance_record)

        logger.info(f"학습 완료:")
        logger.info(f"  - 최적 임계값: {self.optimal_threshold:.4f}")
        logger.info(f"  - 오탐률: {metrics['fpr']:.2%} (목표: {self.target_fpr:.2%})")
        logger.info(f"  - 미탐률: {metrics['fnr']:.2%} (목표: {self.target_fnr:.2%})")

        return metrics

    def _find_optimal_threshold(self,
                                y_true: np.ndarray,
                                y_proba: np.ndarray,
                                target_fpr: float,
                                target_fnr: float) -> float:
        """
        최적 임계값 찾기 (오탐률과 미탐률의 균형)

        Args:
            y_true: 실제 레이블
            y_proba: 예측 확률
            target_fpr: 목표 오탐률
            target_fnr: 목표 미탐률

        Returns:
            최적 임계값
        """
        # Precision-Recall 곡선
        precision, recall, thresholds_pr = precision_recall_curve(y_true, y_proba)

        # ROC 곡선
        fpr, tpr, thresholds_roc = roc_curve(y_true, y_proba)
        fnr = 1 - tpr

        # 비용 함수: 오탐과 미탐의 가중 합
        # 미탐이 오탐보다 2배 더 위험하다고 가정
        cost = fpr / target_fpr + 2 * fnr / target_fnr

        # 최소 비용의 임계값 선택
        optimal_idx = np.argmin(cost)
        optimal_threshold = thresholds_roc[optimal_idx]

        logger.info(f"최적 임계값 탐색:")
        logger.info(f"  - 임계값: {optimal_threshold:.4f}")
        logger.info(f"  - FPR: {fpr[optimal_idx]:.4f}, FNR: {fnr[optimal_idx]:.4f}")

        return optimal_threshold

    def _find_conservative_threshold(self,
                                    y_true: np.ndarray,
                                    y_proba: np.ndarray,
                                    max_fpr: float = 0.01) -> float:
        """보수적 임계값 찾기 (오탐 최소화)"""
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)

        # FPR이 max_fpr 이하인 임계값 중 최소값
        valid_idx = np.where(fpr <= max_fpr)[0]
        if len(valid_idx) == 0:
            return 0.9  # 기본값

        idx = valid_idx[0]
        return thresholds[idx]

    def _find_sensitive_threshold(self,
                                  y_true: np.ndarray,
                                  y_proba: np.ndarray,
                                  min_recall: float = 0.99) -> float:
        """민감 임계값 찾기 (미탐 최소화)"""
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

        # Recall이 min_recall 이상인 임계값 중 최대값
        valid_idx = np.where(recall >= min_recall)[0]
        if len(valid_idx) == 0:
            return 0.1  # 기본값

        idx = valid_idx[-1]
        return thresholds[idx] if idx < len(thresholds) else 0.1

    def _calculate_metrics(self,
                          y_true: np.ndarray,
                          y_pred: np.ndarray,
                          y_proba: np.ndarray) -> Dict[str, float]:
        """성능 메트릭 계산"""
        # 혼동 행렬
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        # 메트릭
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Negative Rate
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate (Recall)
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate (Specificity)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * precision * tpr / (precision + tpr) if (precision + tpr) > 0 else 0

        # ROC AUC
        fpr_curve, tpr_curve, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr_curve, tpr_curve)

        metrics = {
            'tp': int(tp),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'fpr': fpr,
            'fnr': fnr,
            'tpr': tpr,
            'tnr': tnr,
            'precision': precision,
            'recall': tpr,
            'f1': f1,
            'roc_auc': roc_auc
        }

        return metrics

    def predict(self,
                X: pd.DataFrame,
                mode: str = 'balanced') -> np.ndarray:
        """
        예측 수행

        Args:
            X: 특징 데이터
            mode: 예측 모드
                - 'balanced': 균형잡힌 예측 (최적 임계값)
                - 'conservative': 보수적 예측 (오탐 최소화)
                - 'sensitive': 민감한 예측 (미탐 최소화)

        Returns:
            예측 결과 (0: 정상, 1: 오류)
        """
        # 확률 예측
        y_proba = self.calibrated_model.predict_proba(X)[:, 1]

        # 모드별 임계값 선택
        if mode == 'balanced':
            threshold = self.optimal_threshold
        elif mode == 'conservative':
            threshold = self.conservative_threshold
        elif mode == 'sensitive':
            threshold = self.sensitive_threshold
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # 임계값 적용
        y_pred = (y_proba >= threshold).astype(int)

        return y_pred

    def predict_with_confidence(self,
                               X: pd.DataFrame,
                               mode: str = 'balanced') -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        신뢰도와 함께 예측

        Args:
            X: 특징 데이터
            mode: 예측 모드

        Returns:
            (예측 결과, 예측 확률, 메타 정보)
        """
        # 확률 예측
        y_proba = self.calibrated_model.predict_proba(X)[:, 1]

        # 예측
        y_pred = self.predict(X, mode=mode)

        # 메타 정보
        meta = {
            'mode': mode,
            'threshold': self.optimal_threshold if mode == 'balanced' else
                        self.conservative_threshold if mode == 'conservative' else
                        self.sensitive_threshold,
            'n_errors_detected': int(y_pred.sum()),
            'n_normal': int((1 - y_pred).sum())
        }

        return y_pred, y_proba, meta

    def validate_prediction(self,
                          prediction: int,
                          probability: float,
                          mode: str = 'balanced') -> Dict[str, Any]:
        """
        예측 결과 검증

        Args:
            prediction: 예측 결과 (0 또는 1)
            probability: 예측 확률
            mode: 예측 모드

        Returns:
            검증 정보
        """
        # 임계값
        if mode == 'balanced':
            threshold = self.optimal_threshold
        elif mode == 'conservative':
            threshold = self.conservative_threshold
        else:
            threshold = self.sensitive_threshold

        # 신뢰도 계산
        if prediction == 1:
            # 오류 예측: 확률이 높을수록 신뢰도 높음
            confidence = probability
            uncertainty = 1 - probability
        else:
            # 정상 예측: 확률이 낮을수록 신뢰도 높음
            confidence = 1 - probability
            uncertainty = probability

        # 검증 수준
        if confidence >= 0.9:
            verification_level = 'high'
        elif confidence >= 0.7:
            verification_level = 'medium'
        else:
            verification_level = 'low'

        # 권장 조치
        if prediction == 1:  # 오류 예측
            if confidence >= 0.9:
                action = '즉시 확인 필요'
            elif confidence >= 0.7:
                action = '검토 권장'
            else:
                action = '추가 검증 필요 - 불확실성 높음'
        else:  # 정상 예측
            if confidence >= 0.9:
                action = '추가 조치 불필요'
            elif confidence >= 0.7:
                action = '정기 점검 시 확인'
            else:
                action = '주의 깊게 모니터링'

        result = {
            'prediction': '오류' if prediction == 1 else '정상',
            'probability': probability,
            'confidence': confidence,
            'uncertainty': uncertainty,
            'threshold': threshold,
            'verification_level': verification_level,
            'recommended_action': action,
            'mode': mode
        }

        return result

    def analyze_error_patterns(self,
                              X: pd.DataFrame,
                              y_true: pd.Series,
                              y_pred: np.ndarray) -> Dict[str, Any]:
        """
        오탐/미탐 패턴 분석

        Args:
            X: 특징 데이터
            y_true: 실제 레이블
            y_pred: 예측 레이블

        Returns:
            패턴 분석 결과
        """
        # 오탐/미탐 인덱스
        fp_idx = np.where((y_pred == 1) & (y_true == 0))[0]
        fn_idx = np.where((y_pred == 0) & (y_true == 1))[0]

        analysis = {
            'false_positives': {
                'count': len(fp_idx),
                'patterns': self._analyze_subset(X.iloc[fp_idx]) if len(fp_idx) > 0 else {}
            },
            'false_negatives': {
                'count': len(fn_idx),
                'patterns': self._analyze_subset(X.iloc[fn_idx]) if len(fn_idx) > 0 else {}
            }
        }

        return analysis

    def _analyze_subset(self, X_subset: pd.DataFrame) -> Dict[str, Any]:
        """부분 집합 패턴 분석"""
        if X_subset.empty:
            return {}

        patterns = {
            'mean': X_subset.mean().to_dict(),
            'std': X_subset.std().to_dict(),
            'min': X_subset.min().to_dict(),
            'max': X_subset.max().to_dict()
        }

        return patterns

    def get_performance_summary(self) -> Dict[str, Any]:
        """성능 요약 반환"""
        if not self.performance_history:
            return {}

        latest = self.performance_history[-1]
        metrics = latest['metrics']

        summary = {
            'timestamp': latest['timestamp'],
            'thresholds': {
                'optimal': self.optimal_threshold,
                'conservative': self.conservative_threshold,
                'sensitive': self.sensitive_threshold
            },
            'metrics': metrics,
            'targets': {
                'fpr': self.target_fpr,
                'fnr': self.target_fnr
            },
            'status': {
                'fpr_achieved': metrics['fpr'] <= self.target_fpr,
                'fnr_achieved': metrics['fnr'] <= self.target_fnr
            }
        }

        return summary

    def save_model(self, filepath: str):
        """모델 저장"""
        model_data = {
            'model': self.model,
            'calibrated_model': self.calibrated_model,
            'optimal_threshold': self.optimal_threshold,
            'conservative_threshold': self.conservative_threshold,
            'sensitive_threshold': self.sensitive_threshold,
            'target_fpr': self.target_fpr,
            'target_fnr': self.target_fnr,
            'performance_history': self.performance_history,
            'feature_names': self.feature_names
        }
        joblib.dump(model_data, filepath)
        logger.info(f"모델 저장: {filepath}")

    def load_model(self, filepath: str):
        """모델 로드"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.calibrated_model = model_data['calibrated_model']
        self.optimal_threshold = model_data['optimal_threshold']
        self.conservative_threshold = model_data['conservative_threshold']
        self.sensitive_threshold = model_data['sensitive_threshold']
        self.target_fpr = model_data.get('target_fpr', self.target_fpr)
        self.target_fnr = model_data.get('target_fnr', self.target_fnr)
        self.performance_history = model_data.get('performance_history', [])
        self.feature_names = model_data.get('feature_names', None)
        logger.info(f"모델 로드: {filepath}")


def demo_false_positive_reducer():
    """오탐/미탐 감소 시스템 데모"""
    print("=" * 70)
    print("오탐/미탐 감소 시스템 데모")
    print("=" * 70)

    # 샘플 데이터 생성
    np.random.seed(42)
    n_samples = 1000

    # 정상 데이터 (70%)
    n_normal = int(n_samples * 0.7)
    normal_data = {
        '오차율': np.random.exponential(3, n_normal),
        '신뢰도': np.random.uniform(0.7, 0.95, n_normal),
        '모델_일치도': np.random.uniform(0.8, 1.0, n_normal),
        '이전_오류_횟수': np.random.poisson(0.5, n_normal)
    }

    # 오류 데이터 (30%)
    n_error = n_samples - n_normal
    error_data = {
        '오차율': np.random.exponential(15, n_error),
        '신뢰도': np.random.uniform(0.5, 0.8, n_error),
        '모델_일치도': np.random.uniform(0.5, 0.8, n_error),
        '이전_오류_횟수': np.random.poisson(2, n_error)
    }

    # 데이터프레임 생성
    df_normal = pd.DataFrame(normal_data)
    df_normal['실제_오류'] = 0

    df_error = pd.DataFrame(error_data)
    df_error['실제_오류'] = 1

    df = pd.concat([df_normal, df_error], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\n1. 데이터 로드: {len(df)} 건")
    print(f"   정상: {(df['실제_오류'] == 0).sum()} 건")
    print(f"   오류: {(df['실제_오류'] == 1).sum()} 건")

    # 학습/테스트 분할
    train_size = int(len(df) * 0.8)
    train_df = df[:train_size]
    test_df = df[train_size:]

    # 오탐/미탐 감소 시스템 생성
    reducer = FalsePositiveReducer(target_fpr=0.05, target_fnr=0.02)

    # 특징과 타겟 분리
    X_train = train_df.drop('실제_오류', axis=1)
    y_train = train_df['실제_오류']

    X_test = test_df.drop('실제_오류', axis=1)
    y_test = test_df['실제_오류']

    # 학습
    print("\n2. 모델 학습 및 임계값 최적화...")
    metrics = reducer.train(X_train, y_train, validation_split=0.2)

    print(f"\n3. 학습 결과:")
    print(f"   정밀도: {metrics['precision']:.4f}")
    print(f"   재현율: {metrics['recall']:.4f}")
    print(f"   F1 점수: {metrics['f1']:.4f}")
    print(f"   ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"   오탐률: {metrics['fpr']:.2%} (목표: {reducer.target_fpr:.2%}) {'✓' if metrics['fpr'] <= reducer.target_fpr else '✗'}")
    print(f"   미탐률: {metrics['fnr']:.2%} (목표: {reducer.target_fnr:.2%}) {'✓' if metrics['fnr'] <= reducer.target_fnr else '✗'}")

    # 모드별 예측 테스트
    print(f"\n4. 테스트 데이터 예측 (3가지 모드):")

    modes = ['balanced', 'conservative', 'sensitive']
    for mode in modes:
        y_pred, y_proba, meta = reducer.predict_with_confidence(X_test, mode=mode)

        # 성능 계산
        test_metrics = reducer._calculate_metrics(y_test.values, y_pred, y_proba)

        print(f"\n   [{mode.upper()}] 모드:")
        print(f"   - 임계값: {meta['threshold']:.4f}")
        print(f"   - 오류 탐지: {meta['n_errors_detected']} 건")
        print(f"   - 정밀도: {test_metrics['precision']:.4f}")
        print(f"   - 재현율: {test_metrics['recall']:.4f}")
        print(f"   - 오탐률: {test_metrics['fpr']:.2%}")
        print(f"   - 미탐률: {test_metrics['fnr']:.2%}")

    # 샘플 검증
    print(f"\n5. 샘플 예측 검증 (Balanced 모드):")
    samples = test_df.sample(5)
    X_samples = samples.drop('실제_오류', axis=1)
    y_pred, y_proba, _ = reducer.predict_with_confidence(X_samples, mode='balanced')

    for i, (idx, row) in enumerate(samples.iterrows()):
        validation = reducer.validate_prediction(y_pred[i], y_proba[i], mode='balanced')

        print(f"\n   샘플 {i+1}:")
        print(f"   - 실제: {'오류' if row['실제_오류'] == 1 else '정상'}")
        print(f"   - 예측: {validation['prediction']} (확률: {validation['probability']:.2%})")
        print(f"   - 신뢰도: {validation['confidence']:.2%}")
        print(f"   - 검증 수준: {validation['verification_level']}")
        print(f"   - 권장 조치: {validation['recommended_action']}")

    # 성능 요약
    print(f"\n6. 성능 요약:")
    summary = reducer.get_performance_summary()
    print(f"   목표 달성:")
    print(f"   - 오탐률: {summary['status']['fpr_achieved']} (현재: {summary['metrics']['fpr']:.2%}, 목표: {summary['targets']['fpr']:.2%})")
    print(f"   - 미탐률: {summary['status']['fnr_achieved']} (현재: {summary['metrics']['fnr']:.2%}, 목표: {summary['targets']['fnr']:.2%})")

    # 모델 저장
    model_path = "D:/dev/kihoon_/claude_260110/models/false_positive_reducer.pkl"
    reducer.save_model(model_path)
    print(f"\n7. 모델 저장: {model_path}")

    print("\n" + "=" * 70)
    print("데모 완료!")
    print("=" * 70)


if __name__ == "__main__":
    demo_false_positive_reducer()
