"""
검증 이력 데이터베이스 스키마
모든 검증 결과를 저장하고 AI 학습에 사용
"""

from dataclasses import dataclass, asdict
from datetime import datetime
from typing import List, Dict, Any, Optional
import json
import os


@dataclass
class CompanyInfo:
    """회사 정보"""
    name: str = ""
    industry: str = ""  # 제조업, IT서비스, 금융업 등
    size: str = ""  # 대기업, 중견기업, 중소기업
    employee_count: int = 0


@dataclass
class DataStatistics:
    """데이터 통계"""
    total_employees: int
    total_retirees: int
    avg_salary: float
    avg_age: float
    avg_tenure_years: float
    total_benefit_current: float
    total_benefit_next: float


@dataclass
class ErrorRecord:
    """오류 기록"""
    error_type: str
    severity: str
    sheet_name: str
    column: str
    affected_count: int
    employee_ids: List[str]
    message: str

    # AI 예측 결과 (나중에 추가)
    ai_predicted_severity: Optional[str] = None
    ai_confidence: Optional[float] = None


@dataclass
class ExpertFeedback:
    """전문가 피드백"""
    reviewer_name: str
    review_date: datetime

    # 오류별 피드백
    error_feedbacks: List[Dict[str, Any]]

    # 전체 평가
    overall_assessment: str  # "accurate", "over_sensitive", "missed_errors"
    false_positives: List[str]  # 오탐된 오류 ID들
    false_negatives: List[Dict[str, Any]]  # 미탐된 오류들

    # 개선 제안
    suggestions: List[str]


@dataclass
class ValidationRecord:
    """단일 검증 기록"""

    # 기본 정보
    record_id: str
    validation_date: datetime
    file_name: str
    file_path: str

    # 회사 정보
    company_info: CompanyInfo

    # 데이터 통계
    statistics: DataStatistics

    # 검증 결과
    overall_score: float
    status: str  # PASS, CONDITIONAL, FAIL
    errors: List[ErrorRecord]
    warnings: List[ErrorRecord]

    # AI 모델 사용 여부
    ai_enabled: bool = False
    ai_model_version: Optional[str] = None

    # 전문가 피드백 (나중에 추가)
    expert_feedback: Optional[ExpertFeedback] = None

    # 실제 결과 (ground truth)
    actual_has_errors: Optional[bool] = None
    actual_severity: Optional[str] = None

    def to_dict(self):
        """딕셔너리로 변환"""
        data = asdict(self)
        # datetime을 문자열로 변환
        data['validation_date'] = self.validation_date.isoformat()
        if self.expert_feedback and self.expert_feedback.review_date:
            data['expert_feedback']['review_date'] = \
                self.expert_feedback.review_date.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]):
        """딕셔너리에서 생성"""
        # datetime 문자열을 datetime 객체로 변환
        data['validation_date'] = datetime.fromisoformat(data['validation_date'])

        # 중첩된 dataclass 변환
        data['company_info'] = CompanyInfo(**data['company_info'])
        data['statistics'] = DataStatistics(**data['statistics'])
        data['errors'] = [ErrorRecord(**e) for e in data['errors']]
        data['warnings'] = [ErrorRecord(**w) for w in data['warnings']]

        if data.get('expert_feedback'):
            fb = data['expert_feedback']
            fb['review_date'] = datetime.fromisoformat(fb['review_date'])
            data['expert_feedback'] = ExpertFeedback(**fb)

        return cls(**data)


class ValidationHistoryDB:
    """검증 이력 데이터베이스"""

    def __init__(self, db_path: str = "validation_history.json"):
        self.db_path = db_path
        self.records: List[ValidationRecord] = []
        self.load()

    def load(self):
        """파일에서 로드"""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.records = [
                        ValidationRecord.from_dict(r) for r in data
                    ]
                print(f"검증 이력 {len(self.records)}건 로드 완료")
            except Exception as e:
                print(f"로드 실패: {e}")
                self.records = []
        else:
            print("검증 이력 파일이 없습니다. 새로 시작합니다.")
            self.records = []

    def save(self):
        """파일에 저장"""
        try:
            data = [r.to_dict() for r in self.records]
            with open(self.db_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
            print(f"검증 이력 {len(self.records)}건 저장 완료")
        except Exception as e:
            print(f"저장 실패: {e}")

    def add_record(self, record: ValidationRecord):
        """새 검증 기록 추가"""
        self.records.append(record)
        self.save()
        print(f"새 검증 기록 추가: {record.record_id}")

    def update_with_feedback(self, record_id: str, feedback: ExpertFeedback):
        """전문가 피드백 업데이트"""
        for record in self.records:
            if record.record_id == record_id:
                record.expert_feedback = feedback
                self.save()
                print(f"피드백 업데이트: {record_id}")
                return True
        print(f"기록을 찾을 수 없습니다: {record_id}")
        return False

    def get_recent_records(self, n: int = 100) -> List[ValidationRecord]:
        """최근 N개 기록 가져오기"""
        return sorted(
            self.records,
            key=lambda r: r.validation_date,
            reverse=True
        )[:n]

    def get_by_industry(self, industry: str) -> List[ValidationRecord]:
        """업종별 기록 가져오기"""
        return [
            r for r in self.records
            if r.company_info.industry == industry
        ]

    def get_training_data(self) -> List[ValidationRecord]:
        """학습용 데이터 (피드백이 있는 것만)"""
        return [
            r for r in self.records
            if r.expert_feedback is not None
        ]

    def get_statistics(self) -> Dict[str, Any]:
        """DB 통계"""
        total = len(self.records)
        with_feedback = len(self.get_training_data())

        industries = {}
        for record in self.records:
            ind = record.company_info.industry
            industries[ind] = industries.get(ind, 0) + 1

        return {
            'total_records': total,
            'with_expert_feedback': with_feedback,
            'feedback_ratio': with_feedback / total if total > 0 else 0,
            'industries': industries,
            'date_range': {
                'earliest': min(r.validation_date for r in self.records) if self.records else None,
                'latest': max(r.validation_date for r in self.records) if self.records else None
            }
        }


# 사용 예제
if __name__ == "__main__":
    # DB 초기화
    db = ValidationHistoryDB("validation_history.json")

    # 통계 출력
    stats = db.get_statistics()
    print("\n=== 검증 이력 DB 통계 ===")
    print(f"총 기록: {stats['total_records']}건")
    print(f"전문가 피드백: {stats['with_expert_feedback']}건")
    print(f"피드백 비율: {stats['feedback_ratio']*100:.1f}%")
    print(f"업종 분포: {stats['industries']}")
