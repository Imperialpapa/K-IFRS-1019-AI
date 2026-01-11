"""
전문가 피드백 학습 시스템
K-IFRS 1019 검증 시스템이 전문가의 피드백을 학습하여 성능 개선
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import joblib
from datetime import datetime
from typing import Dict, List, Tuple, Any
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExpertFeedbackLearner:
    """
    전문가 피드백 학습 시스템

    기능:
    - 전문가 피드백 수집 및 저장
    - 피드백 기반 모델 재학습
    - 점진적 학습 (Incremental Learning)
    - 피드백 품질 평가
    """

    FEEDBACK_TYPES = {
        'correct': '정확한 예측',
        'incorrect': '잘못된 예측',
        'false_positive': '오탐 (실제로는 정상)',
        'false_negative': '미탐 (실제로는 오류)',
        'severity_wrong': '심각도 판단 오류',
        'type_wrong': '오류 타입 판단 오류'
    }

    def __init__(self, db_path: str = None):
        """
        Args:
            db_path: 피드백 데이터베이스 경로
        """
        self.db_path = db_path or "data/expert_feedback.json"
        self.feedback_history = []
        self.model = None
        self.training_stats = {
            'total_feedbacks': 0,
            'by_type': {},
            'by_expert': {},
            'accuracy_improvement': []
        }

        # 피드백 로드
        self._load_feedback_history()

    def collect_feedback(self,
                        validation_id: str,
                        prediction: Dict[str, Any],
                        expert_judgment: Dict[str, Any],
                        expert_name: str,
                        comments: str = "") -> Dict[str, Any]:
        """
        전문가 피드백 수집

        Args:
            validation_id: 검증 ID
            prediction: AI 예측 결과
            expert_judgment: 전문가 판단
            expert_name: 전문가 이름
            comments: 추가 코멘트

        Returns:
            피드백 레코드
        """
        # 피드백 타입 결정
        feedback_type = self._determine_feedback_type(prediction, expert_judgment)

        # 피드백 레코드 생성
        feedback = {
            'feedback_id': f"FB_{datetime.now().strftime('%Y%m%d%H%M%S')}_{validation_id}",
            'validation_id': validation_id,
            'timestamp': datetime.now().isoformat(),
            'expert_name': expert_name,
            'feedback_type': feedback_type,
            'prediction': prediction,
            'expert_judgment': expert_judgment,
            'comments': comments,
            'agreement': self._calculate_agreement(prediction, expert_judgment)
        }

        # 피드백 저장
        self.feedback_history.append(feedback)
        self.training_stats['total_feedbacks'] += 1

        # 타입별 통계
        if feedback_type not in self.training_stats['by_type']:
            self.training_stats['by_type'][feedback_type] = 0
        self.training_stats['by_type'][feedback_type] += 1

        # 전문가별 통계
        if expert_name not in self.training_stats['by_expert']:
            self.training_stats['by_expert'][expert_name] = 0
        self.training_stats['by_expert'][expert_name] += 1

        # 저장
        self._save_feedback_history()

        logger.info(f"피드백 수집 완료: {feedback['feedback_id']} (타입: {feedback_type})")

        return feedback

    def _determine_feedback_type(self,
                                 prediction: Dict[str, Any],
                                 expert_judgment: Dict[str, Any]) -> str:
        """피드백 타입 결정"""
        # AI가 오류라고 판단, 전문가도 오류
        if prediction.get('is_error', True) and expert_judgment.get('is_error', True):
            # 심각도 일치 여부
            if prediction.get('severity') != expert_judgment.get('severity'):
                return 'severity_wrong'
            # 오류 타입 일치 여부
            elif prediction.get('error_type') != expert_judgment.get('error_type'):
                return 'type_wrong'
            else:
                return 'correct'

        # AI가 오류라고 판단, 전문가는 정상
        elif prediction.get('is_error', True) and not expert_judgment.get('is_error', False):
            return 'false_positive'

        # AI가 정상이라고 판단, 전문가는 오류
        elif not prediction.get('is_error', False) and expert_judgment.get('is_error', True):
            return 'false_negative'

        # AI가 정상이라고 판단, 전문가도 정상
        else:
            return 'correct'

    def _calculate_agreement(self,
                            prediction: Dict[str, Any],
                            expert_judgment: Dict[str, Any]) -> float:
        """AI와 전문가 간 일치도 계산 (0-1)"""
        agreement_score = 0.0
        weight_sum = 0.0

        # 1. 오류 여부 일치 (가중치: 40%)
        if prediction.get('is_error') == expert_judgment.get('is_error'):
            agreement_score += 0.4
        weight_sum += 0.4

        # 2. 심각도 일치 (가중치: 30%)
        if 'severity' in prediction and 'severity' in expert_judgment:
            if prediction['severity'] == expert_judgment['severity']:
                agreement_score += 0.3
            weight_sum += 0.3

        # 3. 오류 타입 일치 (가중치: 30%)
        if 'error_type' in prediction and 'error_type' in expert_judgment:
            if prediction['error_type'] == expert_judgment['error_type']:
                agreement_score += 0.3
            weight_sum += 0.3

        return agreement_score / weight_sum if weight_sum > 0 else 0.0

    def learn_from_feedback(self,
                           min_feedbacks: int = 50,
                           retrain: bool = True) -> Dict[str, Any]:
        """
        피드백으로부터 학습

        Args:
            min_feedbacks: 최소 피드백 수
            retrain: 모델 재학습 여부

        Returns:
            학습 결과
        """
        if len(self.feedback_history) < min_feedbacks:
            logger.warning(f"피드백 부족: {len(self.feedback_history)}/{min_feedbacks}")
            return {'status': 'insufficient_data', 'n_feedbacks': len(self.feedback_history)}

        logger.info(f"피드백 학습 시작: {len(self.feedback_history)} 건")

        # 피드백 데이터 준비
        df = self._prepare_feedback_data()

        if df.empty:
            logger.warning("학습 가능한 데이터 없음")
            return {'status': 'no_data'}

        # 특징과 타겟 준비
        X, y = self._prepare_training_data(df)

        if len(X) == 0:
            logger.warning("특징 데이터 없음")
            return {'status': 'no_features'}

        # 모델 학습
        if retrain or self.model is None:
            logger.info("모델 재학습...")
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=4,
                random_state=42
            )
            self.model.fit(X, y)

        # 성능 평가
        y_pred = self.model.predict(X)
        accuracy = accuracy_score(y, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y, y_pred, average='weighted', zero_division=0)

        # 개선도 추적
        self.training_stats['accuracy_improvement'].append({
            'timestamp': datetime.now().isoformat(),
            'n_feedbacks': len(self.feedback_history),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        })

        result = {
            'status': 'success',
            'n_feedbacks': len(self.feedback_history),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'improvement': self._calculate_improvement()
        }

        logger.info(f"학습 완료 - 정확도: {accuracy:.4f}, F1: {f1:.4f}")

        return result

    def _prepare_feedback_data(self) -> pd.DataFrame:
        """피드백 데이터를 데이터프레임으로 변환"""
        records = []

        for feedback in self.feedback_history:
            record = {
                'feedback_id': feedback['feedback_id'],
                'feedback_type': feedback['feedback_type'],
                'agreement': feedback['agreement'],
                'expert': feedback['expert_name'],
                'timestamp': feedback['timestamp']
            }

            # 예측 정보
            pred = feedback['prediction']
            record['pred_is_error'] = pred.get('is_error', False)
            record['pred_severity'] = pred.get('severity', 'unknown')
            record['pred_error_type'] = pred.get('error_type', 'unknown')
            record['pred_confidence'] = pred.get('confidence', 0.0)

            # 전문가 판단
            expert = feedback['expert_judgment']
            record['expert_is_error'] = expert.get('is_error', False)
            record['expert_severity'] = expert.get('severity', 'unknown')
            record['expert_error_type'] = expert.get('error_type', 'unknown')

            records.append(record)

        return pd.DataFrame(records) if records else pd.DataFrame()

    def _prepare_training_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """학습 데이터 준비"""
        # 특징 준비
        features = []

        # 1. 예측 신뢰도
        if 'pred_confidence' in df.columns:
            features.append(df['pred_confidence'].values.reshape(-1, 1))

        # 2. 일치도
        if 'agreement' in df.columns:
            features.append(df['agreement'].values.reshape(-1, 1))

        # 3. 범주형 변수 인코딩
        for col in ['pred_severity', 'pred_error_type']:
            if col in df.columns:
                dummies = pd.get_dummies(df[col], prefix=col)
                features.append(dummies.values)

        if not features:
            return np.array([]), np.array([])

        X = np.hstack(features)

        # 타겟: 전문가 판단이 오류인지 여부
        y = df['expert_is_error'].astype(int).values

        return X, y

    def _calculate_improvement(self) -> Dict[str, float]:
        """성능 개선도 계산"""
        if len(self.training_stats['accuracy_improvement']) < 2:
            return {'accuracy_delta': 0.0, 'f1_delta': 0.0}

        history = self.training_stats['accuracy_improvement']
        first = history[0]
        last = history[-1]

        return {
            'accuracy_delta': last['accuracy'] - first['accuracy'],
            'f1_delta': last['f1'] - first['f1'],
            'training_iterations': len(history)
        }

    def get_feedback_statistics(self) -> Dict[str, Any]:
        """피드백 통계 반환"""
        if not self.feedback_history:
            return {'total': 0}

        df = self._prepare_feedback_data()

        stats = {
            'total_feedbacks': len(self.feedback_history),
            'by_type': df['feedback_type'].value_counts().to_dict() if not df.empty else {},
            'by_expert': df['expert'].value_counts().to_dict() if not df.empty else {},
            'average_agreement': df['agreement'].mean() if not df.empty and 'agreement' in df.columns else 0.0,
            'false_positive_rate': (df['feedback_type'] == 'false_positive').sum() / len(df) if not df.empty else 0.0,
            'false_negative_rate': (df['feedback_type'] == 'false_negative').sum() / len(df) if not df.empty else 0.0,
            'accuracy_trend': self.training_stats['accuracy_improvement']
        }

        return stats

    def identify_problem_areas(self) -> Dict[str, List[Dict]]:
        """문제 영역 식별"""
        if not self.feedback_history:
            return {}

        df = self._prepare_feedback_data()

        problem_areas = {
            'high_disagreement': [],
            'frequent_false_positives': [],
            'frequent_false_negatives': [],
            'severity_errors': [],
            'type_errors': []
        }

        # 낮은 일치도
        if not df.empty and 'agreement' in df.columns:
            low_agreement = df[df['agreement'] < 0.5]
            problem_areas['high_disagreement'] = low_agreement.to_dict('records')

        # 오탐
        if not df.empty:
            false_positives = df[df['feedback_type'] == 'false_positive']
            problem_areas['frequent_false_positives'] = false_positives.to_dict('records')

            # 미탐
            false_negatives = df[df['feedback_type'] == 'false_negative']
            problem_areas['frequent_false_negatives'] = false_negatives.to_dict('records')

            # 심각도 오류
            severity_errors = df[df['feedback_type'] == 'severity_wrong']
            problem_areas['severity_errors'] = severity_errors.to_dict('records')

            # 타입 오류
            type_errors = df[df['feedback_type'] == 'type_wrong']
            problem_areas['type_errors'] = type_errors.to_dict('records')

        return problem_areas

    def generate_improvement_recommendations(self) -> List[Dict[str, str]]:
        """개선 권장사항 생성"""
        stats = self.get_feedback_statistics()
        problem_areas = self.identify_problem_areas()

        recommendations = []

        # 1. 오탐률이 높은 경우
        if stats.get('false_positive_rate', 0) > 0.2:
            recommendations.append({
                'priority': 'high',
                'issue': '높은 오탐률',
                'description': f"오탐률 {stats['false_positive_rate']*100:.1f}% - 정상 데이터를 오류로 판단",
                'action': '검증 임계값 상향 조정 또는 특징 재검토 필요'
            })

        # 2. 미탐률이 높은 경우
        if stats.get('false_negative_rate', 0) > 0.1:
            recommendations.append({
                'priority': 'critical',
                'issue': '높은 미탐률',
                'description': f"미탐률 {stats['false_negative_rate']*100:.1f}% - 실제 오류를 놓침",
                'action': '민감도 향상 필요, 추가 학습 데이터 수집'
            })

        # 3. 낮은 일치도
        if stats.get('average_agreement', 1.0) < 0.7:
            recommendations.append({
                'priority': 'medium',
                'issue': '낮은 AI-전문가 일치도',
                'description': f"평균 일치도 {stats['average_agreement']*100:.1f}%",
                'action': '모델 재학습 또는 전문가 피드백 추가 수집'
            })

        # 4. 심각도 판단 오류
        if len(problem_areas.get('severity_errors', [])) > 10:
            recommendations.append({
                'priority': 'medium',
                'issue': '심각도 판단 오류',
                'description': f"{len(problem_areas['severity_errors'])}건의 심각도 오판",
                'action': '심각도 예측 모델 재조정 필요'
            })

        # 5. 피드백 부족
        if stats.get('total_feedbacks', 0) < 100:
            recommendations.append({
                'priority': 'low',
                'issue': '피드백 데이터 부족',
                'description': f"현재 {stats['total_feedbacks']}건 (권장: 100건 이상)",
                'action': '더 많은 전문가 피드백 수집 필요'
            })

        return recommendations

    def _save_feedback_history(self):
        """피드백 이력 저장"""
        import os
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        data = {
            'feedback_history': self.feedback_history,
            'training_stats': self.training_stats
        }

        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _load_feedback_history(self):
        """피드백 이력 로드"""
        import os
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.feedback_history = data.get('feedback_history', [])
                    self.training_stats = data.get('training_stats', self.training_stats)
                    logger.info(f"피드백 이력 로드: {len(self.feedback_history)} 건")
            except Exception as e:
                logger.error(f"피드백 로드 실패: {e}")

    def save_model(self, filepath: str):
        """학습 모델 저장"""
        if self.model is None:
            logger.warning("저장할 모델이 없습니다")
            return

        model_data = {
            'model': self.model,
            'training_stats': self.training_stats
        }
        joblib.dump(model_data, filepath)
        logger.info(f"모델 저장: {filepath}")

    def load_model(self, filepath: str):
        """학습 모델 로드"""
        import os
        if os.path.exists(filepath):
            model_data = joblib.load(filepath)
            self.model = model_data['model']
            self.training_stats = model_data.get('training_stats', self.training_stats)
            logger.info(f"모델 로드: {filepath}")


def demo_expert_feedback_learner():
    """전문가 피드백 학습 시스템 데모"""
    print("=" * 70)
    print("전문가 피드백 학습 시스템 데모")
    print("=" * 70)

    # 학습 시스템 생성
    learner = ExpertFeedbackLearner()

    # 시뮬레이션: 100건의 피드백 수집
    print("\n1. 피드백 수집 시뮬레이션 (100건)...")

    np.random.seed(42)
    experts = ['김철수 회계사', '이영희 보험계리사', '박민수 내부감사']

    for i in range(100):
        validation_id = f"VAL_{i:04d}"

        # AI 예측 (80% 정확도 가정)
        is_correct = np.random.random() < 0.8

        if is_correct:
            # 정확한 예측
            prediction = {
                'is_error': True,
                'severity': np.random.choice(['low', 'medium', 'high', 'critical']),
                'error_type': np.random.choice(['data_entry', 'calculation', 'assumption']),
                'confidence': np.random.uniform(0.7, 0.95)
            }
            expert_judgment = prediction.copy()
        else:
            # 잘못된 예측
            error_types = ['false_positive', 'false_negative', 'severity_wrong', 'type_wrong']
            error_type = np.random.choice(error_types)

            prediction = {
                'is_error': True,
                'severity': 'high',
                'error_type': 'calculation',
                'confidence': np.random.uniform(0.5, 0.8)
            }

            if error_type == 'false_positive':
                expert_judgment = {'is_error': False}
            elif error_type == 'false_negative':
                prediction['is_error'] = False
                expert_judgment = {'is_error': True, 'severity': 'high', 'error_type': 'calculation'}
            elif error_type == 'severity_wrong':
                expert_judgment = prediction.copy()
                expert_judgment['severity'] = 'critical'
            else:  # type_wrong
                expert_judgment = prediction.copy()
                expert_judgment['error_type'] = 'assumption'

        # 피드백 수집
        expert = np.random.choice(experts)
        learner.collect_feedback(validation_id, prediction, expert_judgment, expert)

    print(f"수집 완료: {len(learner.feedback_history)} 건")

    # 통계
    print("\n2. 피드백 통계:")
    stats = learner.get_feedback_statistics()
    print(f"   총 피드백: {stats['total_feedbacks']}")
    print(f"   평균 일치도: {stats['average_agreement']:.2%}")
    print(f"   오탐률: {stats['false_positive_rate']:.2%}")
    print(f"   미탐률: {stats['false_negative_rate']:.2%}")

    print("\n   타입별 분포:")
    for feedback_type, count in sorted(stats['by_type'].items(), key=lambda x: x[1], reverse=True):
        pct = count / stats['total_feedbacks'] * 100
        print(f"      {feedback_type:20s}: {count:3d} ({pct:5.1f}%)")

    print("\n   전문가별 기여도:")
    for expert, count in sorted(stats['by_expert'].items(), key=lambda x: x[1], reverse=True):
        pct = count / stats['total_feedbacks'] * 100
        print(f"      {expert:20s}: {count:3d} ({pct:5.1f}%)")

    # 학습
    print("\n3. 피드백으로부터 학습...")
    result = learner.learn_from_feedback(min_feedbacks=50, retrain=True)

    if result['status'] == 'success':
        print(f"   학습 성공!")
        print(f"   정확도: {result['accuracy']:.4f}")
        print(f"   정밀도: {result['precision']:.4f}")
        print(f"   재현율: {result['recall']:.4f}")
        print(f"   F1 점수: {result['f1']:.4f}")

    # 문제 영역 식별
    print("\n4. 문제 영역 식별:")
    problem_areas = learner.identify_problem_areas()
    for area, issues in problem_areas.items():
        if issues:
            print(f"   {area}: {len(issues)}건")

    # 개선 권장사항
    print("\n5. 개선 권장사항:")
    recommendations = learner.generate_improvement_recommendations()
    for i, rec in enumerate(recommendations, 1):
        print(f"\n   [{rec['priority'].upper()}] {rec['issue']}")
        print(f"   - 설명: {rec['description']}")
        print(f"   - 조치: {rec['action']}")

    # 모델 저장
    model_path = "models/feedback_learner.pkl"
    learner.save_model(model_path)
    print(f"\n6. 모델 저장: {model_path}")

    print("\n" + "=" * 70)
    print("데모 완료!")
    print("=" * 70)


if __name__ == "__main__":
    demo_expert_feedback_learner()
