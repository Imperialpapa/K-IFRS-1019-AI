"""데이터 수집 자동화"""
import pandas as pd
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class DataCollector:
    def __init__(self, db_path: str = None):
        self.db_path = db_path or "D:/dev/kihoon_/claude_260110/data/collected_data.csv"
        self.collected_data = []

    def collect(self, data: dict, source: str = 'manual'):
        """데이터 수집"""
        record = {
            'timestamp': datetime.now().isoformat(),
            'source': source,
            **data
        }
        self.collected_data.append(record)
        logger.info(f"데이터 수집: {len(self.collected_data)} 건")

    def save(self):
        """수집 데이터 저장"""
        df = pd.DataFrame(self.collected_data)
        df.to_csv(self.db_path, index=False, encoding='utf-8-sig')
        logger.info(f"데이터 저장: {self.db_path}")

    def load(self):
        """수집 데이터 로드"""
        try:
            df = pd.read_csv(self.db_path, encoding='utf-8-sig')
            self.collected_data = df.to_dict('records')
            logger.info(f"데이터 로드: {len(self.collected_data)} 건")
        except:
            logger.warning("로드할 데이터 없음")

if __name__ == "__main__":
    collector = DataCollector()
    collector.collect({'나이': 35, '급여': 5000}, 'system')
    collector.save()
    print("데이터 수집 완료")
