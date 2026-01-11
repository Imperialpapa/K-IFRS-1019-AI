"""
반복 오류 패턴 추적 시스템
동일 데이터가 반복적으로 오탐되는지 추적하고 관리하는 시스템
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Set, Tuple
from datetime import datetime
import json
import os


class AnomalyHistoryTracker:
    """
    이상 탐지 히스토리 추적기

    기능:
    - 탐지 결과 히스토리 저장
    - 반복 오탐 식별
    - 화이트리스트 관리
    - 신뢰도 조정
    """

    def __init__(self, history_file: str = "anomaly_history.json"):
        """
        Parameters:
        -----------
        history_file : str
            히스토리 저장 파일 경로
        """
        self.history_file = history_file
        self.history = self._load_history()
        self.whitelist = set()

    def _load_history(self) -> Dict:
        """히스토리 파일 로드"""
        if os.path.exists(self.history_file):
            with open(self.history_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def _save_history(self):
        """히스토리 파일 저장"""
        os.makedirs(os.path.dirname(self.history_file) or '.', exist_ok=True)
        with open(self.history_file, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)

    def record_detection(
        self,
        record_id: str,
        is_anomaly: bool,
        anomaly_score: float,
        detector_type: str = 'unknown'
    ):
        """
        탐지 결과 기록

        Parameters:
        -----------
        record_id : str
            레코드 식별자 (예: 사원번호)
        is_anomaly : bool
            이상 여부
        anomaly_score : float
            이상 점수
        detector_type : str
            탐지기 타입 (salary, benefit 등)
        """
        if record_id not in self.history:
            self.history[record_id] = {
                'detections': [],
                'false_positive_count': 0,
                'confirmed_anomaly_count': 0,
                'whitelist': False
            }

        detection = {
            'timestamp': datetime.now().isoformat(),
            'is_anomaly': is_anomaly,
            'anomaly_score': float(anomaly_score),
            'detector_type': detector_type
        }

        self.history[record_id]['detections'].append(detection)
        self._save_history()

    def mark_as_false_positive(self, record_id: str):
        """
        오탐으로 표시

        Parameters:
        -----------
        record_id : str
            레코드 식별자
        """
        if record_id in self.history:
            self.history[record_id]['false_positive_count'] += 1

            # 3회 이상 오탐되면 화이트리스트 추가 제안
            if self.history[record_id]['false_positive_count'] >= 3:
                print(f"[!]  레코드 '{record_id}'가 {self.history[record_id]['false_positive_count']}회 오탐되었습니다.")
                print(f"   화이트리스트에 추가를 고려하세요: tracker.add_to_whitelist('{record_id}')")

            self._save_history()

    def mark_as_confirmed_anomaly(self, record_id: str):
        """
        실제 이상으로 확인

        Parameters:
        -----------
        record_id : str
            레코드 식별자
        """
        if record_id in self.history:
            self.history[record_id]['confirmed_anomaly_count'] += 1
            self._save_history()

    def add_to_whitelist(self, record_id: str):
        """
        화이트리스트에 추가

        Parameters:
        -----------
        record_id : str
            레코드 식별자
        """
        if record_id in self.history:
            self.history[record_id]['whitelist'] = True
        self.whitelist.add(record_id)
        self._save_history()
        print(f"[OK] 레코드 '{record_id}'를 화이트리스트에 추가했습니다.")

    def remove_from_whitelist(self, record_id: str):
        """
        화이트리스트에서 제거

        Parameters:
        -----------
        record_id : str
            레코드 식별자
        """
        if record_id in self.history:
            self.history[record_id]['whitelist'] = False
        self.whitelist.discard(record_id)
        self._save_history()
        print(f"[OK] 레코드 '{record_id}'를 화이트리스트에서 제거했습니다.")

    def is_whitelisted(self, record_id: str) -> bool:
        """
        화이트리스트 여부 확인

        Parameters:
        -----------
        record_id : str
            레코드 식별자

        Returns:
        --------
        is_whitelisted : bool
            화이트리스트 여부
        """
        return record_id in self.whitelist or \
               (record_id in self.history and self.history[record_id].get('whitelist', False))

    def get_repeated_false_positives(self, min_count: int = 2) -> List[Tuple[str, int]]:
        """
        반복 오탐 레코드 조회

        Parameters:
        -----------
        min_count : int
            최소 오탐 횟수

        Returns:
        --------
        repeated_fps : List[Tuple[str, int]]
            (레코드ID, 오탐횟수) 리스트
        """
        repeated_fps = []

        for record_id, data in self.history.items():
            fp_count = data['false_positive_count']
            if fp_count >= min_count:
                repeated_fps.append((record_id, fp_count))

        # 오탐 횟수 내림차순 정렬
        repeated_fps.sort(key=lambda x: x[1], reverse=True)

        return repeated_fps

    def get_detection_history(self, record_id: str) -> List[Dict]:
        """
        특정 레코드의 탐지 히스토리 조회

        Parameters:
        -----------
        record_id : str
            레코드 식별자

        Returns:
        --------
        history : List[Dict]
            탐지 히스토리
        """
        if record_id in self.history:
            return self.history[record_id]['detections']
        return []

    def adjust_confidence(
        self,
        record_id: str,
        base_confidence: float
    ) -> float:
        """
        히스토리 기반 신뢰도 조정

        Parameters:
        -----------
        record_id : str
            레코드 식별자
        base_confidence : float
            기본 신뢰도 (0~1)

        Returns:
        --------
        adjusted_confidence : float
            조정된 신뢰도 (0~1)
        """
        if record_id not in self.history:
            return base_confidence

        data = self.history[record_id]
        fp_count = data['false_positive_count']
        confirmed_count = data['confirmed_anomaly_count']

        # 화이트리스트면 신뢰도 0
        if data.get('whitelist', False):
            return 0.0

        # 오탐이 많으면 신뢰도 감소
        if fp_count > 0:
            penalty = min(fp_count * 0.2, 0.8)  # 최대 80% 감소
            adjusted = base_confidence * (1 - penalty)
        else:
            adjusted = base_confidence

        # 실제 이상 확인이 많으면 신뢰도 증가
        if confirmed_count > 0:
            bonus = min(confirmed_count * 0.1, 0.3)  # 최대 30% 증가
            adjusted = min(adjusted + bonus, 1.0)

        return adjusted

    def filter_anomalies(
        self,
        anomaly_indices: List[int],
        record_ids: List[str]
    ) -> Tuple[List[int], List[int]]:
        """
        화이트리스트 기반 이상치 필터링

        Parameters:
        -----------
        anomaly_indices : List[int]
            이상치 인덱스 리스트
        record_ids : List[str]
            레코드 ID 리스트

        Returns:
        --------
        filtered_indices : List[int]
            필터링된 이상치 인덱스
        whitelisted_indices : List[int]
            화이트리스트로 제외된 인덱스
        """
        filtered = []
        whitelisted = []

        for idx in anomaly_indices:
            record_id = record_ids[idx]
            if self.is_whitelisted(record_id):
                whitelisted.append(idx)
            else:
                filtered.append(idx)

        return filtered, whitelisted

    def get_statistics(self) -> Dict:
        """
        히스토리 통계 조회

        Returns:
        --------
        stats : Dict
            통계 정보
        """
        total_records = len(self.history)
        total_detections = sum(len(data['detections']) for data in self.history.values())
        total_fps = sum(data['false_positive_count'] for data in self.history.values())
        total_confirmed = sum(data['confirmed_anomaly_count'] for data in self.history.values())
        whitelist_count = len([d for d in self.history.values() if d.get('whitelist', False)])

        stats = {
            'total_records': total_records,
            'total_detections': total_detections,
            'total_false_positives': total_fps,
            'total_confirmed_anomalies': total_confirmed,
            'whitelist_count': whitelist_count,
            'avg_detections_per_record': total_detections / total_records if total_records > 0 else 0
        }

        return stats

    def print_report(self):
        """히스토리 리포트 출력"""
        stats = self.get_statistics()

        print("=" * 60)
        print("이상 탐지 히스토리 리포트")
        print("=" * 60)
        print(f"\n전체 레코드 수: {stats['total_records']}")
        print(f"전체 탐지 횟수: {stats['total_detections']}")
        print(f"오탐 횟수: {stats['total_false_positives']}")
        print(f"확인된 이상: {stats['total_confirmed_anomalies']}")
        print(f"화이트리스트: {stats['whitelist_count']}")
        print(f"레코드당 평균 탐지 횟수: {stats['avg_detections_per_record']:.2f}")

        # 반복 오탐 레코드
        repeated_fps = self.get_repeated_false_positives(min_count=2)
        if repeated_fps:
            print(f"\n[*] 반복 오탐 레코드 (Top 10):")
            for record_id, count in repeated_fps[:10]:
                print(f"  - {record_id}: {count}회")

        print("=" * 60)


# 사용 예시
if __name__ == "__main__":
    print("=" * 60)
    print("반복 오류 패턴 추적 시스템 테스트")
    print("=" * 60)

    # 트래커 생성
    tracker = AnomalyHistoryTracker(history_file="test_history.json")

    # 샘플 데이터
    employees = ['E001', 'E002', 'E003', 'E004', 'E005']

    # 시뮬레이션: E002가 반복적으로 오탐
    print("\n1. 탐지 결과 기록...")
    for _ in range(3):
        tracker.record_detection('E001', True, -0.8, 'salary')
        tracker.mark_as_confirmed_anomaly('E001')

        tracker.record_detection('E002', True, -0.5, 'salary')
        tracker.mark_as_false_positive('E002')  # 오탐

        tracker.record_detection('E003', False, 0.2, 'salary')

    # 통계
    print("\n2. 히스토리 통계:")
    tracker.print_report()

    # 신뢰도 조정
    print("\n3. 신뢰도 조정 테스트:")
    for emp_id in ['E001', 'E002', 'E003']:
        base_conf = 0.8
        adjusted_conf = tracker.adjust_confidence(emp_id, base_conf)
        print(f"  {emp_id}: {base_conf:.2f} → {adjusted_conf:.2f}")

    # 화이트리스트 추가
    print("\n4. 화이트리스트 관리:")
    tracker.add_to_whitelist('E002')

    # 필터링
    print("\n5. 이상치 필터링:")
    anomaly_indices = [0, 1, 2]  # E001, E002, E003
    record_ids = ['E001', 'E002', 'E003']
    filtered, whitelisted = tracker.filter_anomalies(anomaly_indices, record_ids)
    print(f"  필터링된 이상치: {[record_ids[i] for i in filtered]}")
    print(f"  화이트리스트 제외: {[record_ids[i] for i in whitelisted]}")

    print("\n" + "=" * 60)
    print("[OK] 테스트 완료")
    print("=" * 60)
