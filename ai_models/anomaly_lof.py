"""
Local Outlier Factor (LOF) 기반 이상 탐지
지역적 밀도 차이를 이용한 이상치 탐지

체크포인트: 2.2
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
import joblib
import os
from typing import List, Dict


class LOFDetector:
    """Local Outlier Factor 이상 탐지기"""

    def __init__(
        self,
        n_neighbors: int = 20,
        contamination: float = 0.1,
        novelty: bool = False
    ):
        """
        Parameters:
        -----------
        n_neighbors : int
            이웃 개수 (클수록 전역적, 작을수록 지역적)
        contamination : float
            예상 이상치 비율
        novelty : bool
            True = 학습 후 새 데이터 예측 가능
            False = 학습 데이터 자체만 평가
        """
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.novelty = novelty

        self.model = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=contamination,
            novelty=novelty,
            algorithm='auto',
            leaf_size=30,
            metric='minkowski',
            p=2,  # 유클리드 거리
            n_jobs=-1
        )

        self.scaler = StandardScaler()
        self.feature_names = []
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, feature_names: List[str] = None):
        """모델 학습"""
        if feature_names:
            self.feature_names = feature_names
        else:
            self.feature_names = X.columns.tolist()

        print(f"LOF 학습 시작...")
        print(f"  - 데이터 크기: {X.shape}")
        print(f"  - 이웃 개수: {self.n_neighbors}")
        print(f"  - 예상 이상치 비율: {self.contamination*100}%")

        # 스케일링
        X_scaled = self.scaler.fit_transform(X)

        # 모델 학습
        if self.novelty:
            # novelty=True: 학습만 수행
            self.model.fit(X_scaled)
        else:
            # novelty=False: 학습과 동시에 예측
            self.model.fit_predict(X_scaled)

        self.is_fitted = True
        print(f"[OK] 학습 완료!")

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        이상치 예측

        Returns:
        --------
        predictions : ndarray
            1 = 정상, -1 = 이상치
        """
        if not self.is_fitted:
            raise ValueError("모델이 학습되지 않았습니다.")

        if not self.novelty:
            raise ValueError(
                "novelty=False 모드에서는 학습 데이터만 평가 가능합니다. "
                "새 데이터 예측이 필요하면 novelty=True로 설정하세요."
            )

        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)

        return predictions

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        """
        LOF 점수 계산 (1보다 클수록 이상)

        Returns:
        --------
        scores : ndarray
            음수 LOF 점수 (낮을수록 이상)
        """
        if not self.is_fitted:
            raise ValueError("모델이 학습되지 않았습니다.")

        X_scaled = self.scaler.transform(X)

        if self.novelty:
            scores = self.model.score_samples(X_scaled)
        else:
            # novelty=False: 학습 데이터의 음수 LOF 점수
            scores = self.model.negative_outlier_factor_

        return scores

    def detect_anomalies(
        self,
        X: pd.DataFrame = None,
        return_scores: bool = False
    ) -> Dict:
        """
        이상치 탐지

        Parameters:
        -----------
        X : DataFrame
            테스트 데이터 (novelty=True인 경우)
            None이면 학습 데이터 평가 (novelty=False)

        Returns:
        --------
        result : dict
        """
        if self.novelty and X is None:
            raise ValueError("novelty=True 모드에서는 X를 제공해야 합니다.")

        if self.novelty:
            predictions = self.predict(X)
        else:
            # novelty=False: 학습 데이터의 예측 결과 사용
            predictions = self.model.fit_predict(
                self.scaler.transform(X) if X is not None
                else self.scaler.fit_transform(X)
            )

        anomaly_mask = predictions == -1
        anomaly_indices = np.where(anomaly_mask)[0].tolist()

        result = {
            'is_anomaly': anomaly_mask,
            'anomaly_indices': anomaly_indices,
            'n_anomalies': len(anomaly_indices),
            'anomaly_rate': len(anomaly_indices) / len(predictions)
        }

        if return_scores:
            if X is not None:
                result['lof_scores'] = self.predict_scores(X)
            else:
                result['lof_scores'] = self.model.negative_outlier_factor_

        return result

    def get_anomaly_details(
        self,
        X: pd.DataFrame,
        df_original: pd.DataFrame = None,
        top_n: int = 10
    ) -> pd.DataFrame:
        """이상치 상세 정보"""
        result = self.detect_anomalies(X, return_scores=True)

        if result['n_anomalies'] == 0:
            return pd.DataFrame()

        anomaly_indices = result['anomaly_indices']
        lof_scores = result['lof_scores'][anomaly_indices]

        anomalies_df = X.iloc[anomaly_indices].copy()
        anomalies_df['lof_score'] = lof_scores
        anomalies_df['anomaly_rank'] = range(1, len(anomalies_df) + 1)

        if df_original is not None:
            if '사원번호' in df_original.columns:
                anomalies_df['사원번호'] = df_original.iloc[anomaly_indices]['사원번호'].values

        # LOF 점수 순 정렬 (낮을수록 이상)
        anomalies_df = anomalies_df.sort_values('lof_score')

        return anomalies_df.head(top_n)

    def save(self, path: str = "models/lof.pkl"):
        """모델 저장"""
        if not self.is_fitted:
            raise ValueError("학습된 모델이 없습니다.")

        os.makedirs(os.path.dirname(path), exist_ok=True)

        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'n_neighbors': self.n_neighbors,
            'contamination': self.contamination,
            'novelty': self.novelty,
            'is_fitted': self.is_fitted
        }

        joblib.dump(model_data, path)
        print(f"[OK] LOF 모델 저장: {path}")

    def load(self, path: str = "models/lof.pkl"):
        """모델 로드"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"파일이 없습니다: {path}")

        model_data = joblib.load(path)

        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.n_neighbors = model_data['n_neighbors']
        self.contamination = model_data['contamination']
        self.novelty = model_data['novelty']
        self.is_fitted = model_data['is_fitted']

        print(f"[OK] LOF 모델 로드: {path}")


# 테스트
if __name__ == "__main__":
    print("=" * 60)
    print("Local Outlier Factor 이상 탐지 테스트")
    print("=" * 60)

    # 샘플 데이터 생성
    np.random.seed(42)

    # 정상 데이터 (밀집된 클러스터)
    normal_data1 = np.random.normal([50000000, 40, 10], [5000000, 5, 2], (45, 3))
    normal_data2 = np.random.normal([60000000, 35, 15], [5000000, 5, 3], (45, 3))

    # 이상 데이터 (멀리 떨어진 점들)
    anomaly_data = np.array([
        [150000000, 40, 10],  # 급여 이상
        [20000000, 65, 5],    # 나이 이상
        [80000000, 25, 1],    # 근속 이상
        [100000000, 55, 25],  # 모든 값 이상
        [30000000, 70, 2]     # 나이 + 근속 이상
    ])

    X_train = pd.DataFrame(
        np.vstack([normal_data1, normal_data2, anomaly_data]),
        columns=['급여', '나이', '근속년수']
    )

    print(f"\n데이터 생성:")
    print(f"  - 정상: 90개")
    print(f"  - 이상: 5개")
    print(f"  - 전체: {len(X_train)}개")

    # 모델 학습 (novelty=False)
    detector = LOFDetector(
        n_neighbors=20,
        contamination=0.05,  # 5%
        novelty=False
    )
    detector.fit(X_train)

    # 이상치 탐지
    result = detector.detect_anomalies(X_train, return_scores=True)

    print(f"\n탐지 결과:")
    print(f"  - 탐지된 이상치: {result['n_anomalies']}개")
    print(f"  - 이상치 비율: {result['anomaly_rate']*100:.1f}%")

    # 상위 5개 이상치
    print(f"\n상위 5개 이상치:")
    anomalies_detail = detector.get_anomaly_details(X_train, top_n=5)
    print(anomalies_detail)

    # 모델 저장
    detector.save("models/test_lof.pkl")

    print("\n" + "=" * 60)
    print("[OK] 체크포인트 2.2 완료: Local Outlier Factor")
    print("=" * 60)
