"""
퇴직급여 추계액 이상치 탐지기
추계액 계산의 정확성을 AI로 검증

체크포인트: 2.4
"""

import numpy as np
import pandas as pd
from typing import List, Dict
from datetime import datetime
from anomaly_isolation_forest import IsolationForestDetector
from anomaly_lof import LOFDetector


class BenefitAnomalyDetector:
    """퇴직급여 추계액 이상치 탐지 (앙상블)"""

    def __init__(
        self,
        contamination: float = 0.05,
        ensemble_method: str = 'weighted',
        if_weight: float = 0.5
    ):
        """
        Parameters:
        -----------
        contamination : float
            예상 이상치 비율
        ensemble_method : str
            앙상블 방법
            - 'weighted': 가중 평균 (권장)
            - 'voting': 두 모델이 모두 이상이라고 판단 (보수적)
            - 'union': 둘 중 하나라도 이상이면 이상 (민감)
        if_weight : float
            Isolation Forest 가중치 (0~1), LOF는 1-if_weight
        """
        self.contamination = contamination
        self.ensemble_method = ensemble_method
        self.if_weight = if_weight
        self.lof_weight = 1 - if_weight

        self.isolation_forest = IsolationForestDetector(
            contamination=contamination
        )
        self.lof = LOFDetector(
            n_neighbors=15,
            contamination=contamination,
            novelty=False
        )

        self.is_fitted = False

    def fit(self, df: pd.DataFrame, auto_contamination: bool = False):
        """모델 학습"""
        print("=" * 60)
        print("추계액 이상치 탐지 모델 학습")
        print("=" * 60)

        features = self._extract_benefit_features(df)

        print(f"\n추출된 특성:")
        print(f"  - {features.columns.tolist()}")
        print(f"  - 데이터 크기: {features.shape}")

        # 동적 contamination 조정
        if auto_contamination:
            estimated_contamination = self._estimate_contamination(features)
            print(f"\n📊 추정된 이상치 비율: {estimated_contamination*100:.2f}%")
            print(f"   기존 설정값: {self.contamination*100:.2f}%")

            if abs(estimated_contamination - self.contamination) > 0.02:
                print(f"   → Contamination을 {estimated_contamination*100:.2f}%로 조정합니다.")
                self.contamination = estimated_contamination
                self.isolation_forest.contamination = estimated_contamination
                self.isolation_forest.model.contamination = estimated_contamination
                self.lof.contamination = estimated_contamination
                self.lof.model.contamination = estimated_contamination

        print(f"\n[1/2] Isolation Forest 학습 (contamination={self.contamination*100:.1f}%)...")
        self.isolation_forest.fit(features)

        print(f"\n[2/2] LOF 학습 (contamination={self.contamination*100:.1f}%)...")
        self.lof.fit(features)

        self.is_fitted = True

        print(f"\n[OK] 추계액 이상치 탐지 모델 학습 완료!")
        return self

    def _find_column(self, df: pd.DataFrame, candidates: List[str]) -> str:
        """
        우선순위 리스트에서 컬럼 찾기

        Parameters:
        -----------
        df : DataFrame
            데이터프레임
        candidates : List[str]
            후보 컬럼명 리스트 (우선순위 순서)

        Returns:
        --------
        col : str or None
            찾은 컬럼명, 없으면 None
        """
        # 정확히 일치하는 컬럼 찾기
        for candidate in candidates:
            if candidate in df.columns:
                return candidate

        # 부분 일치하는 컬럼 찾기
        for candidate in candidates:
            matching_cols = [col for col in df.columns if candidate in str(col)]
            if matching_cols:
                # 여러 매칭이 있으면 첫 번째 사용하고 경고
                if len(matching_cols) > 1:
                    print(f"  ⚠️  '{candidate}' 관련 컬럼이 여러 개 있습니다: {matching_cols}")
                    print(f"     첫 번째 컬럼 '{matching_cols[0]}'을 사용합니다.")
                return matching_cols[0]

        return None

    def _estimate_contamination(self, features: pd.DataFrame) -> float:
        """
        IQR 기반 이상치 비율 추정

        Parameters:
        -----------
        features : DataFrame
            특성 데이터

        Returns:
        --------
        contamination : float
            추정된 이상치 비율 (0.01~0.2 범위로 제한)
        """
        outlier_ratios = []

        for col in features.columns:
            # IQR 계산
            Q1 = features[col].quantile(0.25)
            Q3 = features[col].quantile(0.75)
            IQR = Q3 - Q1

            # 이상치 범위
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            # 이상치 비율
            outliers = (features[col] < lower_bound) | (features[col] > upper_bound)
            outlier_ratio = outliers.sum() / len(features)
            outlier_ratios.append(outlier_ratio)

        # 평균 이상치 비율
        avg_outlier_ratio = np.mean(outlier_ratios)

        # 0.01~0.2 범위로 제한
        contamination = np.clip(avg_outlier_ratio, 0.01, 0.2)

        return contamination

    def _extract_benefit_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """추계액 관련 특성 추출"""
        features = pd.DataFrame()

        # 당년도 추계액 찾기
        current_benefit_col = self._find_column(
            df, ['당년도퇴직금추계액', '당년도추계액', '당년도\n퇴직금추계액']
        )

        # 차년도 추계액 찾기
        next_benefit_col = self._find_column(
            df, ['차년도퇴직금추계액', '차년도추계액', '차년도\n퇴직금추계액']
        )

        # 급여 찾기 (추계액 제외)
        salary_candidates = ['기준급여', '급여', '월급여', '연봉']
        salary_col = None
        for candidate in salary_candidates:
            col = self._find_column(df, [candidate])
            if col and '추계' not in str(col):
                salary_col = col
                break

        # 기본 특성
        if current_benefit_col:
            features['당년도추계액'] = df[current_benefit_col]
            features['당년도추계액_로그'] = np.log1p(df[current_benefit_col])

        if next_benefit_col:
            features['차년도추계액'] = df[next_benefit_col]
            features['차년도추계액_로그'] = np.log1p(df[next_benefit_col])

        # 파생 특성
        if current_benefit_col and next_benefit_col:
            # 증가율
            features['추계액_증가율'] = \
                (df[next_benefit_col] - df[current_benefit_col]) / \
                (df[current_benefit_col] + 1)

            # 증가액
            features['추계액_증가액'] = \
                df[next_benefit_col] - df[current_benefit_col]

        if current_benefit_col and salary_col:
            # 추계액/급여 비율
            features['추계액_급여_비율'] = \
                df[current_benefit_col] / (df[salary_col] + 1)

        # 근속년수
        if '근속년수' in df.columns:
            features['근속년수'] = df['근속년수']
        elif '입사일자' in df.columns:
            current_year = datetime.now().year
            hire_years = df['입사일자'].astype(str).str[:4].astype(float)
            features['근속년수'] = current_year - hire_years

        # 예상 추계액 계산 (이론값)
        if salary_col and '근속년수' in features.columns:
            # 간단한 퇴직금 계산: 급여 × 근속년수 × 30/365
            features['예상추계액'] = \
                df[salary_col] * features['근속년수'] * (30/365)

            if current_benefit_col:
                # 실제값과 예상값 차이
                features['추계액_예상차이'] = \
                    abs(df[current_benefit_col] - features['예상추계액'])

                features['추계액_예상비율'] = \
                    df[current_benefit_col] / (features['예상추계액'] + 1)

        # 통계적 특성
        if current_benefit_col:
            median_benefit = df[current_benefit_col].median()
            features['추계액_중앙값차이'] = \
                abs(df[current_benefit_col] - median_benefit)

        # NaN 처리: 기본 특성은 중앙값, 파생 특성은 0
        for col in features.columns:
            if features[col].isna().any():
                if col in ['당년도추계액', '차년도추계액', '근속년수', '예상추계액']:
                    # 기본 특성: 중앙값으로 채우기
                    features[col] = features[col].fillna(features[col].median())
                else:
                    # 파생 특성 (비율, 로그, 차이 등): 0으로 채우기
                    features[col] = features[col].fillna(0)

        # 무한대 값 처리
        features = features.replace([np.inf, -np.inf], 0)

        return features

    def detect(self, df: pd.DataFrame, threshold: float = 0.5) -> Dict:
        """이상치 탐지"""
        if not self.is_fitted:
            raise ValueError("모델이 학습되지 않았습니다.")

        features = self._extract_benefit_features(df)

        # 두 모델로 예측
        if_result = self.isolation_forest.detect_anomalies(features, return_scores=True)
        lof_result = self.lof.detect_anomalies(features, return_scores=True)

        # 앙상블
        if self.ensemble_method == 'weighted':
            # 가중 평균 방식 (권장)
            if_scores_norm = self._normalize_scores(if_result['anomaly_scores'])
            lof_scores_norm = self._normalize_scores(lof_result['anomaly_scores'])

            weighted_scores = (if_scores_norm * self.if_weight +
                             lof_scores_norm * self.lof_weight)
            ensemble_anomaly = weighted_scores < -threshold

        elif self.ensemble_method == 'voting':
            # 투표 방식: 두 모델이 모두 이상이라고 판단 (보수적)
            ensemble_anomaly = if_result['is_anomaly'] & lof_result['is_anomaly']

        elif self.ensemble_method == 'union':
            # 합집합 방식: 둘 중 하나라도 이상이면 (민감)
            ensemble_anomaly = if_result['is_anomaly'] | lof_result['is_anomaly']

        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")

        anomaly_indices = np.where(ensemble_anomaly)[0].tolist()

        result = {
            'is_anomaly': ensemble_anomaly,
            'anomaly_indices': anomaly_indices,
            'n_anomalies': len(anomaly_indices),
            'anomaly_rate': len(anomaly_indices) / len(df),
            'if_scores': if_result['anomaly_scores'],
            'lof_scores': lof_result['anomaly_scores']
        }

        return result

    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """
        점수 정규화 [-1, 1]

        Parameters:
        -----------
        scores : ndarray
            원본 이상 점수

        Returns:
        --------
        normalized : ndarray
            정규화된 점수 (-1: 가장 이상, 1: 가장 정상)
        """
        scores_min = scores.min()
        scores_max = scores.max()

        if scores_max == scores_min:
            # 모든 점수가 동일한 경우: 모든 데이터가 비슷한 이상도를 가짐
            # 중립값 0으로 반환 (이상도 판단 불가)
            return np.zeros_like(scores)

        # Min-Max 정규화를 [-1, 1] 범위로 스케일링
        normalized = 2 * (scores - scores_min) / (scores_max - scores_min) - 1
        return normalized

    def get_anomaly_report(
        self,
        df: pd.DataFrame,
        top_n: int = 10
    ) -> pd.DataFrame:
        """이상치 상세 보고서"""
        result = self.detect(df)

        if result['n_anomalies'] == 0:
            print("이상치가 발견되지 않았습니다.")
            return pd.DataFrame()

        anomaly_indices = result['anomaly_indices']
        report_data = []

        # 컬럼 찾기
        current_benefit_col = None
        next_benefit_col = None
        salary_col = None

        for col in df.columns:
            col_str = str(col)
            if '당년도' in col_str and '추계액' in col_str:
                current_benefit_col = col
            if '차년도' in col_str and '추계액' in col_str:
                next_benefit_col = col
            if '급여' in col_str and '추계' not in col_str:
                salary_col = col

        for idx in anomaly_indices:
            row = {
                'index': idx,
                'IF_점수': result['if_scores'][idx],
                'LOF_점수': result['lof_scores'][idx],
            }

            if '사원번호' in df.columns:
                row['사원번호'] = df.iloc[idx]['사원번호']

            if current_benefit_col:
                row['당년도추계액'] = df.iloc[idx][current_benefit_col]

            if next_benefit_col:
                row['차년도추계액'] = df.iloc[idx][next_benefit_col]

                # 증가율
                if current_benefit_col:
                    current = df.iloc[idx][current_benefit_col]
                    next_val = df.iloc[idx][next_benefit_col]
                    if current > 0:
                        row['증가율'] = (next_val - current) / current * 100

            if salary_col:
                row['기준급여'] = df.iloc[idx][salary_col]

            report_data.append(row)

        report_df = pd.DataFrame(report_data)

        # 이상도 계산
        report_df['이상도'] = -(report_df['IF_점수'] + report_df['LOF_점수']) / 2
        report_df = report_df.sort_values('이상도', ascending=False)

        return report_df.head(top_n)

    def save(self, path_prefix: str = "models/benefit_anomaly"):
        """모델 저장"""
        self.isolation_forest.save(f"{path_prefix}_if.pkl")
        self.lof.save(f"{path_prefix}_lof.pkl")
        print(f"[OK] 추계액 이상치 탐지 모델 저장 완료")

    def load(self, path_prefix: str = "models/benefit_anomaly"):
        """모델 로드"""
        self.isolation_forest.load(f"{path_prefix}_if.pkl")
        self.lof.load(f"{path_prefix}_lof.pkl")
        self.is_fitted = True
        print(f"[OK] 추계액 이상치 탐지 모델 로드 완료")


# 테스트
if __name__ == "__main__":
    print("=" * 60)
    print("추계액 이상치 탐지 테스트")
    print("=" * 60)

    np.random.seed(42)

    # 정상 데이터
    n_normal = 95
    salary = np.random.normal(50000000, 10000000, n_normal)
    tenure = np.random.uniform(1, 30, n_normal)

    # 이론적 추계액
    expected_benefit = salary * tenure * (30/365)

    # 정상 데이터 (±10% 오차)
    normal_benefit = expected_benefit * np.random.uniform(0.9, 1.1, n_normal)
    normal_next = normal_benefit * np.random.uniform(1.0, 1.1, n_normal)

    normal_data = pd.DataFrame({
        '사원번호': range(1, n_normal + 1),
        '기준급여': salary,
        '입사일자': 2022 - tenure,
        '당년도\n퇴직금추계액': normal_benefit,
        '차년도\n퇴직금추계액': normal_next
    })

    # 이상 데이터 (계산 오류)
    anomaly_data = pd.DataFrame({
        '사원번호': range(96, 101),
        '기준급여': [50000000, 60000000, 55000000, 48000000, 52000000],
        '입사일자': [20100101, 20050101, 20150101, 20080101, 20120101],
        '당년도\n퇴직금추계액': [
            100000000,  # 너무 높음
            5000000,    # 너무 낮음
            80000000,   # 너무 높음
            60000000,   # 너무 높음
            3000000     # 너무 낮음
        ],
        '차년도\n퇴직금추계액': [
            50000000,   # 감소 (이상)
            5500000,    # 정상
            85000000,   # 정상
            70000000,   # 정상
            2500000     # 감소 (이상)
        ]
    })

    df_train = pd.concat([normal_data, anomaly_data], ignore_index=True)

    print(f"\n학습 데이터:")
    print(f"  - 정상: 95건")
    print(f"  - 이상: 5건")

    # 모델 학습
    detector = BenefitAnomalyDetector(contamination=0.05)
    detector.fit(df_train)

    # 이상치 탐지
    result = detector.detect(df_train)

    print(f"\n탐지 결과:")
    print(f"  - 탐지된 이상치: {result['n_anomalies']}건")
    print(f"  - 이상치 비율: {result['anomaly_rate']*100:.1f}%")

    # 상세 보고서
    print(f"\n상위 5개 이상치:")
    report = detector.get_anomaly_report(df_train, top_n=5)
    print(report)

    detector.save("models/test_benefit_anomaly")

    print("\n" + "=" * 60)
    print("[OK] 체크포인트 2.4 완료: 추계액 이상치 탐지")
    print("=" * 60)
