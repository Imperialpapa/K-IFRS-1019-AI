"""
급여 이상치 탐지기
K-IFRS 1019 검증에 특화된 급여 데이터 이상치 탐지

체크포인트: 2.3
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from datetime import datetime
from anomaly_isolation_forest import IsolationForestDetector
from anomaly_lof import LOFDetector


class SalaryAnomalyDetector:
    """급여 데이터 이상치 탐지 (앙상블)"""

    def __init__(
        self,
        contamination: float = 0.05,
        ensemble_method: str = 'weighted',  # 'weighted', 'voting', 'average'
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
            - 'average': 두 모델 점수의 평균 (균형)
        if_weight : float
            Isolation Forest 가중치 (0~1), LOF는 1-if_weight
        """
        self.contamination = contamination
        self.ensemble_method = ensemble_method
        self.if_weight = if_weight
        self.lof_weight = 1 - if_weight

        # 두 개의 이상 탐지 모델
        self.isolation_forest = IsolationForestDetector(
            contamination=contamination
        )
        self.lof = LOFDetector(
            n_neighbors=20,
            contamination=contamination,
            novelty=False
        )

        self.is_fitted = False

    def fit(self, df: pd.DataFrame, auto_contamination: bool = False):
        """
        학습 데이터로 모델 훈련

        Parameters:
        -----------
        df : DataFrame
            급여 관련 컬럼을 포함한 데이터프레임
            필수 컬럼: 기준급여, 나이, 근속년수
        auto_contamination : bool
            True이면 데이터 기반 contamination 자동 추정
        """
        print("=" * 60)
        print("급여 이상치 탐지 모델 학습")
        print("=" * 60)

        # 특성 추출
        features = self._extract_salary_features(df)

        print(f"\n추출된 특성:")
        print(f"  - {features.columns.tolist()}")
        print(f"  - 데이터 크기: {features.shape}")

        # 동적 contamination 조정
        if auto_contamination:
            estimated_contamination = self._estimate_contamination(features)
            print(f"\n[AUTO] 추정된 이상치 비율: {estimated_contamination*100:.2f}%")
            print(f"   기존 설정값: {self.contamination*100:.2f}%")

            if abs(estimated_contamination - self.contamination) > 0.02:
                print(f"   >> Contamination을 {estimated_contamination*100:.2f}%로 조정합니다.")
                self.contamination = estimated_contamination
                self.isolation_forest.contamination = estimated_contamination
                self.isolation_forest.model.contamination = estimated_contamination
                self.lof.contamination = estimated_contamination
                self.lof.model.contamination = estimated_contamination

        # 두 모델 학습
        print(f"\n[1/2] Isolation Forest 학습 (contamination={self.contamination*100:.1f}%)...")
        self.isolation_forest.fit(features)

        print(f"\n[2/2] LOF 학습 (contamination={self.contamination*100:.1f}%)...")
        self.lof.fit(features)

        self.is_fitted = True

        print(f"\n[OK] 급여 이상치 탐지 모델 학습 완료!")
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
                    print(f"  [!] '{candidate}' 관련 컬럼이 여러 개 있습니다: {matching_cols}")
                    print(f"      첫 번째 컬럼 '{matching_cols[0]}'을 사용합니다.")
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

    def _extract_salary_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """급여 관련 특성 추출"""
        features = pd.DataFrame()

        # 급여 컬럼 찾기 (우선순위 리스트 사용)
        salary_col = self._find_column(df, ['기준급여', '급여', '월급여', '연봉'])
        if salary_col:
            features['급여'] = df[salary_col]
            features['급여_로그'] = np.log1p(df[salary_col])

        # 나이
        if '나이' in df.columns:
            features['나이'] = df['나이']
        else:
            # 생년월일에서 계산 (현재 연도 기준)
            if '생년월일' in df.columns:
                current_year = datetime.now().year
                birth_years = df['생년월일'].astype(str).str[:4].astype(float)
                features['나이'] = current_year - birth_years

        # 근속년수
        if '근속년수' in df.columns:
            features['근속년수'] = df['근속년수']
        else:
            # 입사일에서 계산 (현재 연도 기준)
            if '입사일자' in df.columns:
                current_year = datetime.now().year
                hire_years = df['입사일자'].astype(str).str[:4].astype(float)
                features['근속년수'] = current_year - hire_years

        # 파생 특성
        if '급여' in features.columns and '나이' in features.columns:
            features['급여_나이_비율'] = features['급여'] / features['나이']

        if '급여' in features.columns and '근속년수' in features.columns:
            features['급여_근속_비율'] = features['급여'] / (features['근속년수'] + 1)

        # 통계적 특성
        if '급여' in features.columns:
            median_salary = features['급여'].median()
            features['급여_중앙값차이'] = abs(features['급여'] - median_salary)

        # NaN 처리: 기본 특성은 중앙값, 파생 특성은 0
        for col in features.columns:
            if features[col].isna().any():
                if col in ['급여', '나이', '근속년수']:
                    # 기본 특성: 중앙값으로 채우기
                    features[col] = features[col].fillna(features[col].median())
                else:
                    # 파생 특성 (비율, 로그, 차이 등): 0으로 채우기
                    features[col] = features[col].fillna(0)

        # 무한대 값 처리
        features = features.replace([np.inf, -np.inf], 0)

        return features

    def detect(
        self,
        df: pd.DataFrame,
        threshold: float = 0.5,
        include_reasons: bool = True
    ) -> Dict:
        """
        이상치 탐지

        Parameters:
        -----------
        df : DataFrame
            검증할 데이터
        threshold : float
            앙상블 임계값 (0.5 = 두 모델 중 1개 이상)
        include_reasons : bool
            세부 사유 포함 여부

        Returns:
        --------
        result : dict
            탐지 결과 및 상세 정보
            include_reasons=True인 경우 'reasons' 키 포함
        """
        if not self.is_fitted:
            raise ValueError("모델이 학습되지 않았습니다. fit()을 먼저 호출하세요.")

        features = self._extract_salary_features(df)

        # 두 모델로 예측
        if_result = self.isolation_forest.detect_anomalies(features, return_scores=True)
        lof_result = self.lof.detect_anomalies(features, return_scores=True)

        # 앙상블
        if self.ensemble_method == 'weighted':
            # 가중 평균 방식 (권장): 점수를 정규화하고 가중 평균
            if_scores_norm = self._normalize_scores(if_result['anomaly_scores'])
            lof_scores_norm = self._normalize_scores(lof_result.get('anomaly_scores', lof_result.get('lof_scores')))

            weighted_scores = (if_scores_norm * self.if_weight +
                             lof_scores_norm * self.lof_weight)
            ensemble_anomaly = weighted_scores < -threshold

        elif self.ensemble_method == 'voting':
            # 투표 방식: 두 모델이 모두 이상이라고 판단 (보수적)
            ensemble_anomaly = if_result['is_anomaly'] & lof_result['is_anomaly']

        elif self.ensemble_method == 'average':
            # 평균 방식: 점수의 단순 평균
            if_scores_norm = self._normalize_scores(if_result['anomaly_scores'])
            lof_scores_norm = self._normalize_scores(lof_result.get('anomaly_scores', lof_result.get('lof_scores')))

            avg_scores = (if_scores_norm + lof_scores_norm) / 2
            ensemble_anomaly = avg_scores < -threshold

        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")

        anomaly_indices = np.where(ensemble_anomaly)[0].tolist()

        result = {
            'is_anomaly': ensemble_anomaly,
            'anomaly_indices': anomaly_indices,
            'n_anomalies': len(anomaly_indices),
            'anomaly_rate': len(anomaly_indices) / len(df),

            # 개별 모델 결과
            'isolation_forest_anomalies': if_result['n_anomalies'],
            'lof_anomalies': lof_result['n_anomalies'],

            # 점수
            'if_scores': if_result['anomaly_scores'],
            'lof_scores': lof_result.get('anomaly_scores', lof_result.get('lof_scores'))
        }

        # 세부 사유 생성
        if include_reasons and len(anomaly_indices) > 0:
            result['reasons'] = self._generate_anomaly_reasons(df, features, anomaly_indices)

        return result

    def _generate_anomaly_reasons(
        self,
        df: pd.DataFrame,
        features: pd.DataFrame,
        anomaly_indices: List[int]
    ) -> Dict[int, List[str]]:
        """
        이상치에 대한 세부 사유 생성

        Parameters:
        -----------
        df : DataFrame
            원본 데이터
        features : DataFrame
            추출된 특성
        anomaly_indices : List[int]
            이상치 인덱스 리스트

        Returns:
        --------
        reasons : Dict[int, List[str]]
            {인덱스: [사유1, 사유2, ...]}
        """
        reasons = {}

        # 전체 통계 계산
        salary_col = self._find_column(df, ['기준급여', '급여', '월급여', '연봉'])

        stats = {}
        if salary_col:
            stats['salary_mean'] = df[salary_col].mean()
            stats['salary_median'] = df[salary_col].median()
            stats['salary_q1'] = df[salary_col].quantile(0.25)
            stats['salary_q3'] = df[salary_col].quantile(0.75)

        if '급여' in features.columns:
            stats['salary_age_ratio_mean'] = features['급여_나이_비율'].mean() if '급여_나이_비율' in features.columns else None
            stats['salary_tenure_ratio_mean'] = features['급여_근속_비율'].mean() if '급여_근속_비율' in features.columns else None

        # 각 이상치에 대해 사유 생성
        for idx in anomaly_indices:
            reason_list = []

            # 급여 관련 사유
            if salary_col and pd.notna(df.iloc[idx][salary_col]):
                salary = df.iloc[idx][salary_col]
                salary_mean = stats.get('salary_mean')
                salary_median = stats.get('salary_median')
                salary_q1 = stats.get('salary_q1')
                salary_q3 = stats.get('salary_q3')

                if salary_mean and salary_median:
                    # 평균 대비
                    ratio_to_mean = salary / salary_mean
                    if ratio_to_mean > 2.0:
                        reason_list.append(
                            f"급여가 {salary:,.0f}원으로 평균({salary_mean:,.0f}원)의 {ratio_to_mean:.1f}배로 매우 높습니다"
                        )
                    elif ratio_to_mean < 0.5:
                        reason_list.append(
                            f"급여가 {salary:,.0f}원으로 평균({salary_mean:,.0f}원)의 {ratio_to_mean:.1f}배로 매우 낮습니다"
                        )

                    # 백분위수
                    percentile = (df[salary_col] < salary).sum() / len(df) * 100
                    if percentile >= 95:
                        reason_list.append(f"급여가 상위 {100-percentile:.1f}%에 속합니다")
                    elif percentile <= 5:
                        reason_list.append(f"급여가 하위 {percentile:.1f}%에 속합니다")

                    # IQR 기준
                    if salary_q1 and salary_q3:
                        IQR = salary_q3 - salary_q1
                        lower_bound = salary_q1 - 1.5 * IQR
                        upper_bound = salary_q3 + 1.5 * IQR

                        if salary > upper_bound:
                            reason_list.append(
                                f"IQR 기준 정상 범위({lower_bound:,.0f}~{upper_bound:,.0f}원)를 {(salary-upper_bound)/upper_bound*100:.0f}% 초과합니다"
                            )
                        elif salary < lower_bound:
                            reason_list.append(
                                f"IQR 기준 정상 범위({lower_bound:,.0f}~{upper_bound:,.0f}원)보다 {(lower_bound-salary)/lower_bound*100:.0f}% 낮습니다"
                            )

            # 나이 관련 사유
            if '나이' in features.columns and pd.notna(features.iloc[idx]['나이']):
                age = features.iloc[idx]['나이']
                age_mean = features['나이'].mean()
                age_percentile = (features['나이'] < age).sum() / len(features) * 100

                if abs(age - age_mean) > 15:
                    if age > age_mean:
                        reason_list.append(f"나이가 {age:.0f}세로 평균({age_mean:.0f}세)보다 {age-age_mean:.0f}세 많습니다")
                    else:
                        reason_list.append(f"나이가 {age:.0f}세로 평균({age_mean:.0f}세)보다 {age_mean-age:.0f}세 적습니다")

            # 근속년수 관련 사유
            if '근속년수' in features.columns and pd.notna(features.iloc[idx]['근속년수']):
                tenure = features.iloc[idx]['근속년수']
                tenure_mean = features['근속년수'].mean()

                if abs(tenure - tenure_mean) > 10:
                    if tenure > tenure_mean:
                        reason_list.append(f"근속년수가 {tenure:.0f}년으로 평균({tenure_mean:.0f}년)보다 {tenure-tenure_mean:.0f}년 많습니다")
                    else:
                        reason_list.append(f"근속년수가 {tenure:.0f}년으로 평균({tenure_mean:.0f}년)보다 {tenure_mean-tenure:.0f}년 적습니다")

            # 급여/나이 비율
            if '급여_나이_비율' in features.columns and pd.notna(features.iloc[idx]['급여_나이_비율']):
                ratio = features.iloc[idx]['급여_나이_비율']
                ratio_mean = stats.get('salary_age_ratio_mean')

                if ratio_mean and ratio / ratio_mean > 2.0:
                    reason_list.append(
                        f"나이 대비 급여가 평균의 {ratio/ratio_mean:.1f}배로 높습니다 (연령에 비해 급여가 과도함)"
                    )
                elif ratio_mean and ratio / ratio_mean < 0.5:
                    reason_list.append(
                        f"나이 대비 급여가 평균의 {ratio/ratio_mean:.1f}배로 낮습니다 (연령에 비해 급여가 부족함)"
                    )

            # 급여/근속년수 비율
            if '급여_근속_비율' in features.columns and pd.notna(features.iloc[idx]['급여_근속_비율']):
                ratio = features.iloc[idx]['급여_근속_비율']
                ratio_mean = stats.get('salary_tenure_ratio_mean')

                if ratio_mean and ratio / ratio_mean > 2.0:
                    reason_list.append(
                        f"근속년수 대비 급여가 평균의 {ratio/ratio_mean:.1f}배로 높습니다 (재직기간에 비해 급여가 과도함)"
                    )
                elif ratio_mean and ratio / ratio_mean < 0.5:
                    reason_list.append(
                        f"근속년수 대비 급여가 평균의 {ratio/ratio_mean:.1f}배로 낮습니다 (재직기간에 비해 급여가 부족함)"
                    )

            # 사유가 없으면 일반 메시지
            if not reason_list:
                reason_list.append("다른 데이터들과 통계적으로 구별되는 패턴입니다 (드문 조합이거나 특이 케이스)")

            reasons[idx] = reason_list

        return reasons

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
        """
        이상치 상세 보고서

        Returns:
        --------
        report_df : DataFrame
            이상치 상세 정보 (사원번호, 급여, 이상 점수 등)
        """
        result = self.detect(df)

        if result['n_anomalies'] == 0:
            print("이상치가 발견되지 않았습니다.")
            return pd.DataFrame()

        anomaly_indices = result['anomaly_indices']

        # 보고서 생성
        report_data = []

        for idx in anomaly_indices:
            row = {
                'index': idx,
                'IF_점수': result['if_scores'][idx],
                'LOF_점수': result['lof_scores'][idx],
            }

            # 원본 데이터 추가
            if '사원번호' in df.columns:
                row['사원번호'] = df.iloc[idx]['사원번호']

            if '기준급여' in df.columns:
                row['기준급여'] = df.iloc[idx]['기준급여']
            else:
                for col in df.columns:
                    if '급여' in str(col):
                        row['기준급여'] = df.iloc[idx][col]
                        break

            if '나이' in df.columns:
                row['나이'] = df.iloc[idx]['나이']

            if '근속년수' in df.columns:
                row['근속년수'] = df.iloc[idx]['근속년수']

            report_data.append(row)

        report_df = pd.DataFrame(report_data)

        # 이상 심각도 계산 (두 점수의 평균)
        report_df['이상도'] = -(report_df['IF_점수'] + report_df['LOF_점수']) / 2
        report_df = report_df.sort_values('이상도', ascending=False)

        return report_df.head(top_n)

    def save(self, path_prefix: str = "models/salary_anomaly"):
        """모델 저장"""
        if not self.is_fitted:
            raise ValueError("학습된 모델이 없습니다.")

        self.isolation_forest.save(f"{path_prefix}_if.pkl")
        self.lof.save(f"{path_prefix}_lof.pkl")

        print(f"[OK] 급여 이상치 탐지 모델 저장 완료")

    def load(self, path_prefix: str = "models/salary_anomaly"):
        """모델 로드"""
        self.isolation_forest.load(f"{path_prefix}_if.pkl")
        self.lof.load(f"{path_prefix}_lof.pkl")
        self.is_fitted = True

        print(f"[OK] 급여 이상치 탐지 모델 로드 완료")


# 테스트
if __name__ == "__main__":
    print("=" * 60)
    print("급여 이상치 탐지 테스트")
    print("=" * 60)

    # 샘플 데이터 생성
    np.random.seed(42)

    # 정상 급여 데이터
    normal_data = pd.DataFrame({
        '사원번호': range(1, 96),
        '기준급여': np.random.normal(50000000, 10000000, 95),
        '생년월일': np.random.randint(19700101, 19950101, 95),
        '입사일자': np.random.randint(20050101, 20200101, 95)
    })

    # 이상 급여 데이터
    anomaly_data = pd.DataFrame({
        '사원번호': range(96, 101),
        '기준급여': [150000000, 200000000, 5000000, 180000000, 3000000],
        '생년월일': [19800101, 19750101, 19900101, 19820101, 19880101],
        '입사일자': [20100101, 20080101, 20150101, 20120101, 20180101]
    })

    # 결합
    df_train = pd.concat([normal_data, anomaly_data], ignore_index=True)

    print(f"\n학습 데이터:")
    print(f"  - 정상: 95명")
    print(f"  - 이상: 5명")
    print(f"  - 전체: {len(df_train)}명")

    # 모델 학습
    detector = SalaryAnomalyDetector(contamination=0.05)
    detector.fit(df_train)

    # 이상치 탐지
    result = detector.detect(df_train)

    print(f"\n탐지 결과:")
    print(f"  - IF 탐지: {result['isolation_forest_anomalies']}건")
    print(f"  - LOF 탐지: {result['lof_anomalies']}건")
    print(f"  - 앙상블 탐지: {result['n_anomalies']}건")
    print(f"  - 이상치 비율: {result['anomaly_rate']*100:.1f}%")

    # 상세 보고서
    print(f"\n상위 5개 이상치:")
    report = detector.get_anomaly_report(df_train, top_n=5)
    print(report)

    # 모델 저장
    detector.save("models/test_salary_anomaly")

    print("\n" + "=" * 60)
    print("[OK] 체크포인트 2.3 완료: 급여 이상치 탐지")
    print("=" * 60)
