"""재학습 스케줄러 - 주기적 모델 재학습"""
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class RetrainingScheduler:
    def __init__(self, interval_days: int = 30):
        self.interval_days = interval_days
        self.last_training = None
        self.training_history = []

    def should_retrain(self, performance_drop: float = None, data_growth: int = None) -> bool:
        """재학습 필요 여부 판단"""
        # 1. 시간 기반
        if self.last_training:
            days_since = (datetime.now() - self.last_training).days
            if days_since >= self.interval_days:
                logger.info(f"재학습 필요: {days_since}일 경과")
                return True

        # 2. 성능 저하
        if performance_drop and performance_drop > 0.1:
            logger.info(f"재학습 필요: 성능 {performance_drop:.1%} 저하")
            return True

        # 3. 데이터 증가
        if data_growth and data_growth > 1000:
            logger.info(f"재학습 필요: 데이터 {data_growth} 건 증가")
            return True

        return False

    def record_training(self, metrics: dict):
        """학습 기록"""
        self.last_training = datetime.now()
        record = {'timestamp': self.last_training.isoformat(), 'metrics': metrics}
        self.training_history.append(record)
        logger.info(f"재학습 기록: {len(self.training_history)} 회")

if __name__ == "__main__":
    scheduler = RetrainingScheduler(interval_days=7)
    scheduler.record_training({'accuracy': 0.95})
    should = scheduler.should_retrain(performance_drop=0.15)
    print(f"재학습 필요: {should}")
