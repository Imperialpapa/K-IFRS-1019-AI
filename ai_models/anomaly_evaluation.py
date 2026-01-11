"""
이상 탐지 모델 평가 및 튜닝
모델 성능 측정 및 최적화

체크포인트: 2.5
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)
import matplotlib.pyplot as plt
import json


class AnomalyModelEvaluator:
    """이상 탐지 모델 평가기"""

    def __init__(self):
        self.evaluation_history = []

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "Unknown"
    ) -> Dict:
        """
        모델 성능 평가

        Parameters:
        -----------
        y_true : array
            실제 레이블 (1 = 이상, 0 = 정상)
        y_pred : array
            예측 레이블 (1 = 이상, 0 = 정상)
        model_name : str
            모델 이름

        Returns:
        --------
        metrics : dict
            평가 지표들
        """
        print("=" * 60)
        print(f"{model_name} 모델 평가")
        print("=" * 60)

        # 예측값 변환 (-1, 1) -> (1, 0)
        if set(y_pred) == {-1, 1}:
            y_pred = (y_pred == -1).astype(int)

        # 기본 지표
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        # Confusion Matrix
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        # 오탐률/미탐률
        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
        false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0

        metrics = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'false_positive_rate': false_positive_rate,
            'false_negative_rate': false_negative_rate,
            'total_samples': len(y_true),
            'anomaly_rate': y_true.sum() / len(y_true)
        }

        # 출력
        print(f"\n📊 평가 결과:")
        print(f"  - 정확도 (Accuracy): {accuracy*100:.2f}%")
        print(f"  - 정밀도 (Precision): {precision*100:.2f}%")
        print(f"  - 재현율 (Recall): {recall*100:.2f}%")
        print(f"  - F1 점수: {f1*100:.2f}%")
        print(f"\n🎯 혼동 행렬:")
        print(f"  - 참 양성 (TP): {tp}건")
        print(f"  - 참 음성 (TN): {tn}건")
        print(f"  - 거짓 양성 (FP, 오탐): {fp}건")
        print(f"  - 거짓 음성 (FN, 미탐): {fn}건")
        print(f"\n⚠️  오류율:")
        print(f"  - 오탐률 (FPR): {false_positive_rate*100:.2f}%")
        print(f"  - 미탐률 (FNR): {false_negative_rate*100:.2f}%")

        # 이력 저장
        self.evaluation_history.append(metrics)

        return metrics

    def compare_models(self, evaluations: list) -> pd.DataFrame:
        """여러 모델 비교"""
        print("\n" + "=" * 60)
        print("모델 비교")
        print("=" * 60)

        comparison_df = pd.DataFrame([
            {
                '모델': eval['model_name'],
                '정확도': f"{eval['accuracy']*100:.1f}%",
                '정밀도': f"{eval['precision']*100:.1f}%",
                '재현율': f"{eval['recall']*100:.1f}%",
                'F1': f"{eval['f1_score']*100:.1f}%",
                '오탐': eval['false_positives'],
                '미탐': eval['false_negatives'],
                '오탐률': f"{eval['false_positive_rate']*100:.1f}%",
                '미탐률': f"{eval['false_negative_rate']*100:.1f}%"
            }
            for eval in evaluations
        ])

        print(comparison_df.to_string(index=False))

        return comparison_df

    def save_evaluation(self, path: str = "models/evaluation_results.json"):
        """평가 결과 저장"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.evaluation_history, f, indent=2, ensure_ascii=False)

        print(f"\n✅ 평가 결과 저장: {path}")


class ModelTuner:
    """모델 하이퍼파라미터 튜닝"""

    def __init__(self):
        self.best_params = None
        self.best_score = 0

    def tune_isolation_forest(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        contamination_range: list = None
    ) -> Dict:
        """
        Isolation Forest 하이퍼파라미터 튜닝

        Parameters:
        -----------
        X_train : DataFrame
            학습 데이터
        y_train : array
            실제 레이블
        contamination_range : list
            테스트할 contamination 값들

        Returns:
        --------
        best_params : dict
            최적 파라미터
        """
        from anomaly_isolation_forest import IsolationForestDetector

        if contamination_range is None:
            contamination_range = [0.01, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2]

        print("=" * 60)
        print("Isolation Forest 하이퍼파라미터 튜닝")
        print("=" * 60)

        results = []

        for contamination in contamination_range:
            print(f"\n테스트 중: contamination={contamination}")

            # 모델 학습
            detector = IsolationForestDetector(contamination=contamination)
            detector.fit(X_train)

            # 예측
            predictions = detector.predict(X_train)
            y_pred = (predictions == -1).astype(int)

            # 평가
            f1 = f1_score(y_train, y_pred, zero_division=0)
            precision = precision_score(y_train, y_pred, zero_division=0)
            recall = recall_score(y_train, y_pred, zero_division=0)

            results.append({
                'contamination': contamination,
                'f1_score': f1,
                'precision': precision,
                'recall': recall
            })

            print(f"  F1: {f1:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}")

            # 최고 성능 추적
            if f1 > self.best_score:
                self.best_score = f1
                self.best_params = {'contamination': contamination}

        # 결과 출력
        print("\n" + "=" * 60)
        print("튜닝 결과")
        print("=" * 60)

        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))

        print(f"\n✅ 최적 파라미터: {self.best_params}")
        print(f"✅ 최고 F1 점수: {self.best_score:.3f}")

        return self.best_params

    def tune_lof(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        n_neighbors_range: list = None
    ) -> Dict:
        """LOF 하이퍼파라미터 튜닝"""
        from anomaly_lof import LOFDetector

        if n_neighbors_range is None:
            n_neighbors_range = [5, 10, 15, 20, 25, 30]

        print("=" * 60)
        print("LOF 하이퍼파라미터 튜닝")
        print("=" * 60)

        results = []

        for n_neighbors in n_neighbors_range:
            print(f"\n테스트 중: n_neighbors={n_neighbors}")

            detector = LOFDetector(
                n_neighbors=n_neighbors,
                contamination=0.1,
                novelty=False
            )
            detector.fit(X_train)

            result = detector.detect_anomalies(X_train)
            y_pred = result['is_anomaly'].astype(int)

            f1 = f1_score(y_train, y_pred, zero_division=0)
            precision = precision_score(y_train, y_pred, zero_division=0)
            recall = recall_score(y_train, y_pred, zero_division=0)

            results.append({
                'n_neighbors': n_neighbors,
                'f1_score': f1,
                'precision': precision,
                'recall': recall
            })

            print(f"  F1: {f1:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}")

            if f1 > self.best_score:
                self.best_score = f1
                self.best_params = {'n_neighbors': n_neighbors}

        results_df = pd.DataFrame(results)
        print("\n" + "=" * 60)
        print("튜닝 결과")
        print("=" * 60)
        print(results_df.to_string(index=False))

        print(f"\n✅ 최적 파라미터: {self.best_params}")
        print(f"✅ 최고 F1 점수: {self.best_score:.3f}")

        return self.best_params


# 테스트
if __name__ == "__main__":
    print("=" * 60)
    print("이상 탐지 모델 평가 테스트")
    print("=" * 60)

    # 샘플 데이터
    np.random.seed(42)

    # 실제 레이블 (90개 정상, 10개 이상)
    y_true = np.array([0]*90 + [1]*10)

    # 모델 1 예측 (정확도 80%)
    y_pred1 = np.array([0]*88 + [1]*2 + [1]*8 + [0]*2)

    # 모델 2 예측 (정확도 90%)
    y_pred2 = np.array([0]*90 + [1]*9 + [0]*1)

    # 평가
    evaluator = AnomalyModelEvaluator()

    eval1 = evaluator.evaluate(y_true, y_pred1, "Model 1")
    eval2 = evaluator.evaluate(y_true, y_pred2, "Model 2")

    # 비교
    comparison = evaluator.compare_models([eval1, eval2])

    # 저장
    evaluator.save_evaluation("models/test_evaluation.json")

    print("\n" + "=" * 60)
    print("✅ 체크포인트 2.5 완료: 모델 평가 및 튜닝")
    print("=" * 60)
