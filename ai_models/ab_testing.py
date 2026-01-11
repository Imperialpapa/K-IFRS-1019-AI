"""
K-IFRS 1019 앙상블 검증 시스템 - A/B 테스트 시스템
Phase 7.2: 모델 버전 A/B 테스트 및 점진적 롤아웃

주요 기능:
1. 다중 모델 버전 동시 운영
2. 트래픽 분할 및 라우팅
3. 성능 비교 및 통계적 유의성 검증
4. 점진적 롤아웃 (Canary 배포)
5. 자동 승자 선택 및 전환
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import sqlite3
from pathlib import Path
import hashlib
from scipy import stats
import random


@dataclass
class Variant:
    """A/B 테스트 변형 (모델 버전)"""
    name: str
    model_path: str
    traffic_percentage: float
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    # 성능 메트릭
    samples: int = 0
    accuracy_sum: float = 0.0
    false_positive_sum: float = 0.0
    false_negative_sum: float = 0.0
    processing_time_sum: float = 0.0

    def record_result(self,
                     accuracy: float,
                     false_positive: bool,
                     false_negative: bool,
                     processing_time: float):
        """결과 기록"""
        self.samples += 1
        self.accuracy_sum += accuracy
        self.false_positive_sum += (1 if false_positive else 0)
        self.false_negative_sum += (1 if false_negative else 0)
        self.processing_time_sum += processing_time

    @property
    def avg_accuracy(self) -> float:
        """평균 정확도"""
        return self.accuracy_sum / self.samples if self.samples > 0 else 0.0

    @property
    def false_positive_rate(self) -> float:
        """오탐률"""
        return self.false_positive_sum / self.samples if self.samples > 0 else 0.0

    @property
    def false_negative_rate(self) -> float:
        """미탐률"""
        return self.false_negative_sum / self.samples if self.samples > 0 else 0.0

    @property
    def avg_processing_time(self) -> float:
        """평균 처리 시간"""
        return self.processing_time_sum / self.samples if self.samples > 0 else 0.0


@dataclass
class ABTest:
    """A/B 테스트 실험"""
    test_id: str
    name: str
    description: str
    variants: List[Variant]
    start_time: datetime
    end_time: Optional[datetime] = None
    status: str = "running"  # running, completed, stopped
    min_samples: int = 100  # 최소 샘플 수
    confidence_level: float = 0.95  # 신뢰 수준
    winner: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ABTestManager:
    """A/B 테스트 관리자"""

    def __init__(self, db_path: str = "ai_models/ab_testing.db"):
        """
        A/B 테스트 관리자 초기화

        Args:
            db_path: 데이터베이스 경로
        """
        self.db_path = db_path
        self._init_database()
        self.active_tests: Dict[str, ABTest] = {}
        self._load_active_tests()

    def _init_database(self):
        """데이터베이스 초기화"""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # A/B 테스트 테이블
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ab_tests (
                test_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT,
                start_time TEXT NOT NULL,
                end_time TEXT,
                status TEXT NOT NULL,
                min_samples INTEGER,
                confidence_level REAL,
                winner TEXT,
                metadata TEXT
            )
        """)

        # 변형 테이블
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS variants (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                test_id TEXT NOT NULL,
                variant_name TEXT NOT NULL,
                model_path TEXT NOT NULL,
                traffic_percentage REAL NOT NULL,
                description TEXT,
                metadata TEXT,
                FOREIGN KEY (test_id) REFERENCES ab_tests(test_id)
            )
        """)

        # 테스트 결과 테이블
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS test_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                test_id TEXT NOT NULL,
                variant_name TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                record_id TEXT,
                accuracy REAL,
                false_positive INTEGER,
                false_negative INTEGER,
                processing_time REAL,
                user_id TEXT,
                metadata TEXT,
                FOREIGN KEY (test_id) REFERENCES ab_tests(test_id)
            )
        """)

        # 통계 분석 테이블
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS statistical_analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                test_id TEXT NOT NULL,
                analysis_time TEXT NOT NULL,
                variant_a TEXT NOT NULL,
                variant_b TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                p_value REAL,
                statistically_significant INTEGER,
                effect_size REAL,
                confidence_interval_low REAL,
                confidence_interval_high REAL,
                FOREIGN KEY (test_id) REFERENCES ab_tests(test_id)
            )
        """)

        conn.commit()
        conn.close()

    def create_test(self,
                   name: str,
                   variants: List[Dict[str, Any]],
                   description: str = "",
                   min_samples: int = 100,
                   confidence_level: float = 0.95,
                   metadata: Dict = None) -> str:
        """
        새 A/B 테스트 생성

        Args:
            name: 테스트 이름
            variants: 변형 정보 리스트
            description: 테스트 설명
            min_samples: 최소 샘플 수
            confidence_level: 신뢰 수준
            metadata: 추가 메타데이터

        Returns:
            test_id: 생성된 테스트 ID
        """
        # 트래픽 비율 정규화
        total_traffic = sum(v['traffic_percentage'] for v in variants)
        for v in variants:
            v['traffic_percentage'] = v['traffic_percentage'] / total_traffic

        # 테스트 ID 생성
        test_id = hashlib.md5(
            f"{name}_{datetime.now().isoformat()}".encode()
        ).hexdigest()[:12]

        # 변형 객체 생성
        variant_objects = [
            Variant(
                name=v['name'],
                model_path=v['model_path'],
                traffic_percentage=v['traffic_percentage'],
                description=v.get('description', ''),
                metadata=v.get('metadata', {})
            )
            for v in variants
        ]

        # ABTest 객체 생성
        ab_test = ABTest(
            test_id=test_id,
            name=name,
            description=description,
            variants=variant_objects,
            start_time=datetime.now(),
            min_samples=min_samples,
            confidence_level=confidence_level,
            metadata=metadata or {}
        )

        # 데이터베이스에 저장
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO ab_tests (
                test_id, name, description, start_time, status,
                min_samples, confidence_level, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            test_id,
            name,
            description,
            ab_test.start_time.isoformat(),
            ab_test.status,
            min_samples,
            confidence_level,
            json.dumps(metadata) if metadata else None
        ))

        # 변형 저장
        for variant in variant_objects:
            cursor.execute("""
                INSERT INTO variants (
                    test_id, variant_name, model_path, traffic_percentage,
                    description, metadata
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                test_id,
                variant.name,
                variant.model_path,
                variant.traffic_percentage,
                variant.description,
                json.dumps(variant.metadata)
            ))

        conn.commit()
        conn.close()

        # 활성 테스트에 추가
        self.active_tests[test_id] = ab_test

        return test_id

    def assign_variant(self, test_id: str, user_id: str = None) -> Variant:
        """
        사용자에게 변형 할당

        Args:
            test_id: 테스트 ID
            user_id: 사용자 ID (없으면 랜덤)

        Returns:
            Variant: 할당된 변형
        """
        if test_id not in self.active_tests:
            raise ValueError(f"Test {test_id} not found or not active")

        ab_test = self.active_tests[test_id]

        if user_id:
            # 일관된 해싱을 사용하여 동일 사용자에게 동일한 변형 할당
            hash_value = int(
                hashlib.md5(f"{test_id}_{user_id}".encode()).hexdigest(), 16
            )
            random_value = (hash_value % 10000) / 10000.0
        else:
            # 랜덤 할당
            random_value = random.random()

        # 트래픽 비율에 따라 변형 선택
        cumulative = 0.0
        for variant in ab_test.variants:
            cumulative += variant.traffic_percentage
            if random_value <= cumulative:
                return variant

        # 폴백: 마지막 변형 반환
        return ab_test.variants[-1]

    def record_result(self,
                     test_id: str,
                     variant_name: str,
                     accuracy: float,
                     false_positive: bool,
                     false_negative: bool,
                     processing_time: float,
                     record_id: str = None,
                     user_id: str = None,
                     metadata: Dict = None):
        """
        테스트 결과 기록

        Args:
            test_id: 테스트 ID
            variant_name: 변형 이름
            accuracy: 정확도
            false_positive: 오탐 여부
            false_negative: 미탐 여부
            processing_time: 처리 시간
            record_id: 레코드 ID
            user_id: 사용자 ID
            metadata: 추가 메타데이터
        """
        if test_id not in self.active_tests:
            return

        ab_test = self.active_tests[test_id]

        # 변형 찾기
        variant = next((v for v in ab_test.variants if v.name == variant_name), None)
        if not variant:
            return

        # 메모리에 결과 기록
        variant.record_result(accuracy, false_positive, false_negative, processing_time)

        # 데이터베이스에 저장
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO test_results (
                test_id, variant_name, timestamp, record_id,
                accuracy, false_positive, false_negative,
                processing_time, user_id, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            test_id,
            variant_name,
            datetime.now().isoformat(),
            record_id,
            accuracy,
            1 if false_positive else 0,
            1 if false_negative else 0,
            processing_time,
            user_id,
            json.dumps(metadata) if metadata else None
        ))

        conn.commit()
        conn.close()

    def analyze_test(self, test_id: str) -> Dict[str, Any]:
        """
        테스트 분석 (통계적 유의성 검증)

        Args:
            test_id: 테스트 ID

        Returns:
            Dict: 분석 결과
        """
        if test_id not in self.active_tests:
            raise ValueError(f"Test {test_id} not found")

        ab_test = self.active_tests[test_id]

        # 충분한 샘플이 있는지 확인
        if any(v.samples < ab_test.min_samples for v in ab_test.variants):
            return {
                'status': 'insufficient_data',
                'message': f'최소 {ab_test.min_samples}개의 샘플이 필요합니다.',
                'variants': [
                    {
                        'name': v.name,
                        'samples': v.samples,
                        'avg_accuracy': v.avg_accuracy
                    }
                    for v in ab_test.variants
                ]
            }

        # 데이터베이스에서 상세 데이터 조회
        conn = sqlite3.connect(self.db_path)

        results = {}
        for variant in ab_test.variants:
            query = """
                SELECT accuracy, false_positive, false_negative, processing_time
                FROM test_results
                WHERE test_id = ? AND variant_name = ?
            """
            df = pd.read_sql_query(query, conn, params=(test_id, variant.name))
            results[variant.name] = df

        conn.close()

        # 통계적 유의성 검증
        analysis_results = {
            'test_id': test_id,
            'status': 'analyzed',
            'variants': [],
            'comparisons': []
        }

        # 각 변형의 통계
        for variant in ab_test.variants:
            df = results[variant.name]

            analysis_results['variants'].append({
                'name': variant.name,
                'samples': len(df),
                'accuracy': {
                    'mean': df['accuracy'].mean(),
                    'std': df['accuracy'].std(),
                    'ci_low': df['accuracy'].mean() - 1.96 * df['accuracy'].std() / np.sqrt(len(df)),
                    'ci_high': df['accuracy'].mean() + 1.96 * df['accuracy'].std() / np.sqrt(len(df))
                },
                'false_positive_rate': df['false_positive'].mean(),
                'false_negative_rate': df['false_negative'].mean(),
                'avg_processing_time': df['processing_time'].mean()
            })

        # 쌍별 비교 (t-검정)
        variants_list = list(results.keys())
        for i in range(len(variants_list)):
            for j in range(i + 1, len(variants_list)):
                variant_a = variants_list[i]
                variant_b = variants_list[j]

                df_a = results[variant_a]
                df_b = results[variant_b]

                # 정확도 비교
                t_stat, p_value = stats.ttest_ind(
                    df_a['accuracy'],
                    df_b['accuracy']
                )

                # 효과 크기 (Cohen's d)
                pooled_std = np.sqrt(
                    (df_a['accuracy'].var() + df_b['accuracy'].var()) / 2
                )
                effect_size = (df_a['accuracy'].mean() - df_b['accuracy'].mean()) / pooled_std

                comparison = {
                    'variant_a': variant_a,
                    'variant_b': variant_b,
                    'metric': 'accuracy',
                    'p_value': p_value,
                    'statistically_significant': p_value < (1 - ab_test.confidence_level),
                    'effect_size': effect_size,
                    'winner': variant_a if df_a['accuracy'].mean() > df_b['accuracy'].mean() else variant_b
                }

                analysis_results['comparisons'].append(comparison)

                # 데이터베이스에 저장
                self._save_analysis(test_id, comparison)

        # 전체 승자 결정
        variant_scores = {}
        for variant_info in analysis_results['variants']:
            # 종합 점수 계산 (정확도 기반, 오탐/미탐률 페널티)
            score = (
                variant_info['accuracy']['mean'] * 100
                - variant_info['false_positive_rate'] * 50
                - variant_info['false_negative_rate'] * 100
            )
            variant_scores[variant_info['name']] = score

        winner = max(variant_scores, key=variant_scores.get)
        analysis_results['overall_winner'] = {
            'variant': winner,
            'score': variant_scores[winner],
            'scores': variant_scores
        }

        return analysis_results

    def _save_analysis(self, test_id: str, comparison: Dict):
        """분석 결과를 데이터베이스에 저장"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO statistical_analysis (
                test_id, analysis_time, variant_a, variant_b,
                metric_name, p_value, statistically_significant, effect_size
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            test_id,
            datetime.now().isoformat(),
            comparison['variant_a'],
            comparison['variant_b'],
            comparison['metric'],
            comparison['p_value'],
            1 if comparison['statistically_significant'] else 0,
            comparison['effect_size']
        ))

        conn.commit()
        conn.close()

    def stop_test(self, test_id: str, winner: str = None):
        """
        테스트 종료

        Args:
            test_id: 테스트 ID
            winner: 승자 변형 (자동 결정하려면 None)
        """
        if test_id not in self.active_tests:
            raise ValueError(f"Test {test_id} not found")

        ab_test = self.active_tests[test_id]

        # 승자 결정
        if not winner:
            analysis = self.analyze_test(test_id)
            if analysis['status'] == 'analyzed':
                winner = analysis['overall_winner']['variant']

        ab_test.status = 'completed'
        ab_test.end_time = datetime.now()
        ab_test.winner = winner

        # 데이터베이스 업데이트
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            UPDATE ab_tests
            SET status = ?, end_time = ?, winner = ?
            WHERE test_id = ?
        """, (ab_test.status, ab_test.end_time.isoformat(), winner, test_id))

        conn.commit()
        conn.close()

        # 활성 테스트에서 제거
        del self.active_tests[test_id]

    def gradual_rollout(self,
                       test_id: str,
                       winning_variant: str,
                       steps: List[float] = None) -> List[Dict[str, float]]:
        """
        점진적 롤아웃 계획 생성 (Canary 배포)

        Args:
            test_id: 테스트 ID
            winning_variant: 승리한 변형
            steps: 롤아웃 단계별 트래픽 비율 (예: [0.1, 0.25, 0.5, 1.0])

        Returns:
            List[Dict]: 단계별 트래픽 분배 계획
        """
        if steps is None:
            steps = [0.1, 0.25, 0.5, 0.75, 1.0]

        if test_id not in self.active_tests:
            raise ValueError(f"Test {test_id} not found")

        ab_test = self.active_tests[test_id]

        rollout_plan = []

        for step_pct in steps:
            allocation = {}

            for variant in ab_test.variants:
                if variant.name == winning_variant:
                    # 승리 변형에 점진적으로 트래픽 증가
                    allocation[variant.name] = step_pct
                else:
                    # 기존 변형은 점진적으로 트래픽 감소
                    remaining = 1.0 - step_pct
                    # 기존 비율에 따라 분배
                    other_variants = [v for v in ab_test.variants if v.name != winning_variant]
                    total_other = sum(v.traffic_percentage for v in other_variants)

                    if total_other > 0:
                        allocation[variant.name] = remaining * (variant.traffic_percentage / total_other)
                    else:
                        allocation[variant.name] = 0.0

            rollout_plan.append({
                'step': len(rollout_plan) + 1,
                'winning_variant_traffic': step_pct,
                'allocation': allocation
            })

        return rollout_plan

    def _load_active_tests(self):
        """활성 테스트 로드"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT * FROM ab_tests
            WHERE status = 'running'
        """)

        tests = cursor.fetchall()

        for test_row in tests:
            test_id = test_row[0]

            # 변형 로드
            cursor.execute("""
                SELECT * FROM variants
                WHERE test_id = ?
            """, (test_id,))

            variants_data = cursor.fetchall()
            variants = []

            for v_row in variants_data:
                variant = Variant(
                    name=v_row[2],
                    model_path=v_row[3],
                    traffic_percentage=v_row[4],
                    description=v_row[5] or "",
                    metadata=json.loads(v_row[6]) if v_row[6] else {}
                )

                # 통계 로드
                cursor.execute("""
                    SELECT COUNT(*),
                           AVG(accuracy),
                           SUM(false_positive),
                           SUM(false_negative),
                           SUM(processing_time)
                    FROM test_results
                    WHERE test_id = ? AND variant_name = ?
                """, (test_id, variant.name))

                stats_row = cursor.fetchone()
                if stats_row[0] > 0:
                    variant.samples = stats_row[0]
                    variant.accuracy_sum = stats_row[1] * stats_row[0]
                    variant.false_positive_sum = stats_row[2]
                    variant.false_negative_sum = stats_row[3]
                    variant.processing_time_sum = stats_row[4]

                variants.append(variant)

            # ABTest 객체 생성
            ab_test = ABTest(
                test_id=test_id,
                name=test_row[1],
                description=test_row[2] or "",
                variants=variants,
                start_time=datetime.fromisoformat(test_row[3]),
                end_time=datetime.fromisoformat(test_row[4]) if test_row[4] else None,
                status=test_row[5],
                min_samples=test_row[6],
                confidence_level=test_row[7],
                winner=test_row[8],
                metadata=json.loads(test_row[9]) if test_row[9] else {}
            )

            self.active_tests[test_id] = ab_test

        conn.close()

    def get_test_summary(self, test_id: str) -> Dict[str, Any]:
        """테스트 요약 정보"""
        if test_id not in self.active_tests:
            raise ValueError(f"Test {test_id} not found")

        ab_test = self.active_tests[test_id]

        return {
            'test_id': test_id,
            'name': ab_test.name,
            'description': ab_test.description,
            'status': ab_test.status,
            'start_time': ab_test.start_time.isoformat(),
            'end_time': ab_test.end_time.isoformat() if ab_test.end_time else None,
            'variants': [
                {
                    'name': v.name,
                    'traffic_percentage': v.traffic_percentage,
                    'samples': v.samples,
                    'avg_accuracy': v.avg_accuracy,
                    'false_positive_rate': v.false_positive_rate,
                    'false_negative_rate': v.false_negative_rate,
                    'avg_processing_time': v.avg_processing_time
                }
                for v in ab_test.variants
            ],
            'winner': ab_test.winner
        }


# 사용 예시
if __name__ == "__main__":
    # A/B 테스트 관리자 생성
    manager = ABTestManager()

    # 새 테스트 생성
    test_id = manager.create_test(
        name="Ensemble Model v2.0 vs v1.5",
        description="새로운 앙상블 가중치 최적화 알고리즘 테스트",
        variants=[
            {
                'name': 'control',
                'model_path': 'models/ensemble_v1.5.pkl',
                'traffic_percentage': 0.5,
                'description': '기존 버전'
            },
            {
                'name': 'treatment',
                'model_path': 'models/ensemble_v2.0.pkl',
                'traffic_percentage': 0.5,
                'description': '새 버전'
            }
        ],
        min_samples=200,
        confidence_level=0.95
    )

    print(f"테스트 생성됨: {test_id}")

    # 사용자에게 변형 할당
    variant = manager.assign_variant(test_id, user_id="user123")
    print(f"할당된 변형: {variant.name}")

    # 결과 기록 (시뮬레이션)
    for i in range(250):
        user_id = f"user{i}"
        variant = manager.assign_variant(test_id, user_id=user_id)

        # 시뮬레이션: treatment가 약간 더 나은 성능
        if variant.name == 'treatment':
            accuracy = np.random.normal(0.96, 0.02)
            fp = np.random.random() < 0.04
            fn = np.random.random() < 0.015
        else:
            accuracy = np.random.normal(0.94, 0.02)
            fp = np.random.random() < 0.06
            fn = np.random.random() < 0.025

        processing_time = np.random.normal(2.5, 0.5)

        manager.record_result(
            test_id,
            variant.name,
            accuracy,
            fp,
            fn,
            processing_time,
            record_id=f"record{i}",
            user_id=user_id
        )

    # 분석
    analysis = manager.analyze_test(test_id)
    print("\n=== 분석 결과 ===")
    print(json.dumps(analysis, indent=2, default=str))

    # 점진적 롤아웃 계획
    if analysis['status'] == 'analyzed':
        rollout_plan = manager.gradual_rollout(
            test_id,
            analysis['overall_winner']['variant']
        )
        print("\n=== 롤아웃 계획 ===")
        for step in rollout_plan:
            print(f"Step {step['step']}: {json.dumps(step['allocation'], indent=2)}")

    # 테스트 종료
    manager.stop_test(test_id)
    print(f"\n테스트 종료. 승자: {manager.get_test_summary(test_id)['winner']}")
