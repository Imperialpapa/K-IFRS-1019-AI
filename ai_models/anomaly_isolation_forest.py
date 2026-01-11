"""
Isolation Forest 기반 이상 탐지
급여 및 추계액 데이터에서 이상치를 자동으로 탐지

체크포인트: 2.1
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os
from typing import List, Dict, Tuple


class IsolationForestDetector:
    """Isolation Forest 이상 탐지기"""

    def __init__(
        self,
        contamination: float = 0.1,  # 예상 이상치 비율 10%
        random_state: int = 42
    ):
        """
        Parameters:
        -----------
        contamination : float
            예상 이상치 비율 (0.1 = 10%)
        random_state : int
            재현 가능성을 위한 시드
        """
        self.contamination = contamination
        self.random_state = random_state

        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
            max_samples='auto',
            max_features=1.0,
            bootstrap=False,
            n_jobs=-1,  # 모든 CPU 코어 사용
            verbose=0
        )

        self.scaler = StandardScaler()
        self.feature_names = []
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, feature_names: List[str] = None):
        """
        학습 데이터로 모델 훈련

        Parameters:
        -----------
        X : DataFrame
            학습 데이터 (정상 데이터 위주)
        feature_names : list
            특성 이름들
        """
        if feature_names:
            self.feature_names = feature_names
        else:
            self.feature_names = X.columns.tolist()

        print(f"Isolation Forest 학습 시작...")
        print(f"  - 데이터 크기: {X.shape}")
        print(f"  - 특성 개수: {len(self.feature_names)}")
        print(f"  - 예상 이상치 비율: {self.contamination*100}%")

        # 스케일링
        X_scaled = self.scaler.fit_transform(X)

        # 모델 학습
        self.model.fit(X_scaled)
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
            raise ValueError("모델이 학습되지 않았습니다. fit()을 먼저 호출하세요.")

        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)

        return predictions

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        """
        이상 점수 계산 (낮을수록 이상)

        Returns:
        --------
        scores : ndarray
            이상 점수 (음수일수록 이상)
        """
        if not self.is_fitted:
            raise ValueError("모델이 학습되지 않았습니다.")

        X_scaled = self.scaler.transform(X)
        scores = self.model.score_samples(X_scaled)

        return scores

    def detect_anomalies(
        self,
        X: pd.DataFrame,
        return_scores: bool = False
    ) -> Dict:
        """
        이상치 탐지 및 상세 정보 반환

        Returns:
        --------
        result : dict
            {
                'is_anomaly': bool array,
                'anomaly_indices': list,
                'anomaly_scores': array (optional),
                'n_anomalies': int,
                'anomaly_rate': float
            }
        """
        predictions = self.predict(X)
        anomaly_mask = predictions == -1
        anomaly_indices = np.where(anomaly_mask)[0].tolist()

        result = {
            'is_anomaly': anomaly_mask,
            'anomaly_indices': anomaly_indices,
            'n_anomalies': len(anomaly_indices),
            'anomaly_rate': len(anomaly_indices) / len(X)
        }

        if return_scores:
            result['anomaly_scores'] = self.predict_scores(X)

        return result

    def get_anomaly_details(
        self,
        X: pd.DataFrame,
        df_original: pd.DataFrame = None,
        top_n: int = 10
    ) -> pd.DataFrame:
        """
        이상치 상세 정보 (점수 순으로 정렬)

        Parameters:
        -----------
        X : DataFrame
            특성 데이터
        df_original : DataFrame
            원본 데이터 (사원번호 등 포함)
        top_n : int
            상위 N개 이상치만 반환

        Returns:
        --------
        anomalies_df : DataFrame
            이상치 상세 정보
        """
        result = self.detect_anomalies(X, return_scores=True)

        if result['n_anomalies'] == 0:
            return pd.DataFrame()

        # 이상치 데이터프레임 생성
        anomaly_indices = result['anomaly_indices']
        anomaly_scores = result['anomaly_scores'][anomaly_indices]

        anomalies_df = X.iloc[anomaly_indices].copy()
        anomalies_df['anomaly_score'] = anomaly_scores
        anomalies_df['anomaly_rank'] = range(1, len(anomalies_df) + 1)

        # 원본 데이터 정보 추가
        if df_original is not None:
            if '사원번호' in df_original.columns:
                anomalies_df['사원번호'] = df_original.iloc[anomaly_indices]['사원번호'].values

        # 점수 순으로 정렬 (낮을수록 이상)
        anomalies_df = anomalies_df.sort_values('anomaly_score')

        return anomalies_df.head(top_n)

    def save(self, path: str = "models/isolation_forest.pkl"):
        """모델 저장"""
        if not self.is_fitted:
            raise ValueError("학습된 모델이 없습니다.")

        os.makedirs(os.path.dirname(path), exist_ok=True)

        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'contamination': self.contamination,
            'is_fitted': self.is_fitted
        }

        joblib.dump(model_data, path)
        print(f"[OK] Isolation Forest 모델 저장: {path}")

    def load(self, path: str = "models/isolation_forest.pkl"):
        """모델 로드"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"파일이 없습니다: {path}")

        model_data = joblib.load(path)

        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.contamination = model_data['contamination']
        self.is_fitted = model_data['is_fitted']

        print(f"[OK] Isolation Forest 모델 로드: {path}")


# 테스트 및 예제
if __name__ == "__main__":
    print("=" * 60)
    print("Isolation Forest 이상 탐지 테스트")
    print("=" * 60)

    # 샘플 데이터 생성 (정상 + 이상)
    np.random.seed(42)

    # 정상 데이터 (90개)
    normal_salary = np.random.normal(50000000, 10000000, 90)
    normal_age = np.random.normal(40, 10, 90)
    normal_tenure = np.random.normal(10, 5, 90)

    # 이상 데이터 (10개) - 급여가 비정상적으로 높거나 낮음
    anomaly_salary = np.concatenate([
        np.random.normal(150000000, 10000000, 5),  # 너무 높음
        np.random.normal(10000000, 2000000, 5)     # 너무 낮음
    ])
    anomaly_age = np.random.normal(40, 10, 10)
    anomaly_tenure = np.random.normal(10, 5, 10)

    # 결합
    X_train = pd.DataFrame({
        '급여': np.concatenate([normal_salary, anomaly_salary]),
        '나이': np.concatenate([normal_age, anomaly_age]),
        '근속년수': np.concatenate([normal_tenure, anomaly_tenure])
    })

    # 실제 레이블 (테스트용)
    true_labels = np.array([0]*90 + [1]*10)

    print(f"\n데이터 생성:")
    print(f"  - 정상: 90개")
    print(f"  - 이상: 10개")
    print(f"  - 전체: {len(X_train)}개")

    # 모델 학습
    detector = IsolationForestDetector(contamination=0.1)
    detector.fit(X_train)

    # 이상치 탐지
    result = detector.detect_anomalies(X_train, return_scores=True)

    print(f"\n탐지 결과:")
    print(f"  - 탐지된 이상치: {result['n_anomalies']}개")
    print(f"  - 이상치 비율: {result['anomaly_rate']*100:.1f}%")

    # 성능 평가
    predicted_labels = (result['is_anomaly']).astype(int)
    accuracy = (predicted_labels == true_labels).mean()
    print(f"  - 정확도: {accuracy*100:.1f}%")

    # 상위 5개 이상치 출력
    print(f"\n상위 5개 이상치:")
    anomalies_detail = detector.get_anomaly_details(X_train, top_n=5)
    print(anomalies_detail)

    # 모델 저장
    detector.save("models/test_isolation_forest.pkl")

    # 로드 테스트
    detector2 = IsolationForestDetector()
    detector2.load("models/test_isolation_forest.pkl")
    print(f"\n[OK] 모델 로드 성공")

    print("\n" + "=" * 60)
    print("[OK] 체크포인트 2.1 완료: Isolation Forest")
    print("=" * 60)
