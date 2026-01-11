"""
K-IFRS 1019 앙상블 검증 시스템 - 모델 버전 관리
Phase 7.3: 모델 버전 관리 및 레지스트리

주요 기능:
1. 모델 버전 관리 및 메타데이터 추적
2. 모델 레지스트리 (저장소)
3. 버전 태깅 및 릴리스 관리
4. 롤백 기능
5. 모델 아티팩트 저장 및 로드
6. 성능 비교 및 이력 추적
"""

import joblib
import json
import shutil
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
import sqlite3
import pandas as pd
from enum import Enum


class ModelStatus(Enum):
    """모델 상태"""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"
    DEPRECATED = "deprecated"


@dataclass
class ModelMetadata:
    """모델 메타데이터"""
    model_id: str
    name: str
    version: str
    description: str
    created_at: datetime
    created_by: str
    model_type: str  # 예: "RandomForest", "XGBoost", "Ensemble"
    framework: str  # 예: "scikit-learn", "xgboost"

    # 성능 메트릭
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    false_positive_rate: Optional[float] = None
    false_negative_rate: Optional[float] = None

    # 학습 정보
    training_data_hash: Optional[str] = None
    training_samples: Optional[int] = None
    training_duration_seconds: Optional[float] = None
    hyperparameters: Dict[str, Any] = field(default_factory=dict)

    # 상태 및 태그
    status: ModelStatus = ModelStatus.DEVELOPMENT
    tags: List[str] = field(default_factory=list)

    # 파일 정보
    file_path: Optional[str] = None
    file_size_mb: Optional[float] = None
    checksum: Optional[str] = None

    # 배포 정보
    deployed_at: Optional[datetime] = None
    deployment_config: Dict[str, Any] = field(default_factory=dict)

    # 추가 메타데이터
    parent_model_id: Optional[str] = None  # 부모 모델 (재학습 시)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    """모델 레지스트리 - 중앙 집중식 모델 관리"""

    def __init__(self,
                 registry_path: str = "ai_models/model_registry",
                 db_path: str = "ai_models/model_registry.db"):
        """
        모델 레지스트리 초기화

        Args:
            registry_path: 모델 파일 저장 경로
            db_path: 메타데이터 데이터베이스 경로
        """
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)

        self.db_path = db_path
        self._init_database()

    def _init_database(self):
        """데이터베이스 초기화"""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 모델 메타데이터 테이블
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS models (
                model_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                version TEXT NOT NULL,
                description TEXT,
                created_at TEXT NOT NULL,
                created_by TEXT NOT NULL,
                model_type TEXT NOT NULL,
                framework TEXT NOT NULL,

                accuracy REAL,
                precision_score REAL,
                recall_score REAL,
                f1_score REAL,
                false_positive_rate REAL,
                false_negative_rate REAL,

                training_data_hash TEXT,
                training_samples INTEGER,
                training_duration_seconds REAL,
                hyperparameters TEXT,

                status TEXT NOT NULL,
                tags TEXT,

                file_path TEXT,
                file_size_mb REAL,
                checksum TEXT,

                deployed_at TEXT,
                deployment_config TEXT,

                parent_model_id TEXT,
                metadata TEXT,

                UNIQUE(name, version)
            )
        """)

        # 모델 버전 이력
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS version_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                event_time TEXT NOT NULL,
                previous_status TEXT,
                new_status TEXT,
                changed_by TEXT,
                notes TEXT,
                FOREIGN KEY (model_id) REFERENCES models(model_id)
            )
        """)

        # 모델 비교 이력
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS comparison_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                comparison_time TEXT NOT NULL,
                model_a_id TEXT NOT NULL,
                model_b_id TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                model_a_value REAL,
                model_b_value REAL,
                winner TEXT,
                notes TEXT
            )
        """)

        # 배포 이력
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS deployment_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL,
                deployment_time TEXT NOT NULL,
                environment TEXT NOT NULL,
                deployed_by TEXT,
                configuration TEXT,
                status TEXT,
                notes TEXT,
                FOREIGN KEY (model_id) REFERENCES models(model_id)
            )
        """)

        conn.commit()
        conn.close()

    def register_model(self,
                      model,
                      name: str,
                      version: str,
                      description: str,
                      created_by: str,
                      model_type: str,
                      framework: str,
                      metrics: Dict[str, float] = None,
                      training_info: Dict[str, Any] = None,
                      hyperparameters: Dict[str, Any] = None,
                      tags: List[str] = None,
                      parent_model_id: str = None,
                      metadata: Dict[str, Any] = None) -> str:
        """
        새 모델 등록

        Args:
            model: 모델 객체
            name: 모델 이름
            version: 버전
            description: 설명
            created_by: 생성자
            model_type: 모델 타입
            framework: 프레임워크
            metrics: 성능 메트릭
            training_info: 학습 정보
            hyperparameters: 하이퍼파라미터
            tags: 태그 리스트
            parent_model_id: 부모 모델 ID
            metadata: 추가 메타데이터

        Returns:
            model_id: 생성된 모델 ID
        """
        # 모델 ID 생성
        model_id = self._generate_model_id(name, version)

        # 모델 파일 저장
        model_dir = self.registry_path / name / version
        model_dir.mkdir(parents=True, exist_ok=True)

        model_file_path = model_dir / "model.pkl"
        joblib.dump(model, model_file_path)

        # 파일 정보
        file_size_mb = model_file_path.stat().st_size / (1024 * 1024)
        checksum = self._calculate_checksum(model_file_path)

        # 메타데이터 생성
        model_metadata = ModelMetadata(
            model_id=model_id,
            name=name,
            version=version,
            description=description,
            created_at=datetime.now(),
            created_by=created_by,
            model_type=model_type,
            framework=framework,
            accuracy=metrics.get('accuracy') if metrics else None,
            precision=metrics.get('precision') if metrics else None,
            recall=metrics.get('recall') if metrics else None,
            f1_score=metrics.get('f1_score') if metrics else None,
            false_positive_rate=metrics.get('false_positive_rate') if metrics else None,
            false_negative_rate=metrics.get('false_negative_rate') if metrics else None,
            training_data_hash=training_info.get('data_hash') if training_info else None,
            training_samples=training_info.get('samples') if training_info else None,
            training_duration_seconds=training_info.get('duration') if training_info else None,
            hyperparameters=hyperparameters or {},
            status=ModelStatus.DEVELOPMENT,
            tags=tags or [],
            file_path=str(model_file_path),
            file_size_mb=file_size_mb,
            checksum=checksum,
            parent_model_id=parent_model_id,
            metadata=metadata or {}
        )

        # 데이터베이스에 저장
        self._save_metadata(model_metadata)

        # 메타데이터 JSON 파일로도 저장
        metadata_file = model_dir / "metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(asdict(model_metadata), f, indent=2, default=str)

        # 이력 기록
        self._log_event(model_id, 'registered', 'Model registered')

        return model_id

    def _generate_model_id(self, name: str, version: str) -> str:
        """모델 ID 생성"""
        return hashlib.md5(f"{name}_{version}_{datetime.now().isoformat()}".encode()).hexdigest()[:16]

    def _calculate_checksum(self, file_path: Path) -> str:
        """파일 체크섬 계산"""
        hasher = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _save_metadata(self, metadata: ModelMetadata):
        """메타데이터를 데이터베이스에 저장"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT OR REPLACE INTO models (
                model_id, name, version, description, created_at, created_by,
                model_type, framework, accuracy, precision_score, recall_score,
                f1_score, false_positive_rate, false_negative_rate,
                training_data_hash, training_samples, training_duration_seconds,
                hyperparameters, status, tags, file_path, file_size_mb, checksum,
                deployed_at, deployment_config, parent_model_id, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            metadata.model_id,
            metadata.name,
            metadata.version,
            metadata.description,
            metadata.created_at.isoformat(),
            metadata.created_by,
            metadata.model_type,
            metadata.framework,
            metadata.accuracy,
            metadata.precision,
            metadata.recall,
            metadata.f1_score,
            metadata.false_positive_rate,
            metadata.false_negative_rate,
            metadata.training_data_hash,
            metadata.training_samples,
            metadata.training_duration_seconds,
            json.dumps(metadata.hyperparameters),
            metadata.status.value,
            json.dumps(metadata.tags),
            metadata.file_path,
            metadata.file_size_mb,
            metadata.checksum,
            metadata.deployed_at.isoformat() if metadata.deployed_at else None,
            json.dumps(metadata.deployment_config),
            metadata.parent_model_id,
            json.dumps(metadata.metadata)
        ))

        conn.commit()
        conn.close()

    def load_model(self, model_id: str = None, name: str = None, version: str = None):
        """
        모델 로드

        Args:
            model_id: 모델 ID (우선순위 높음)
            name: 모델 이름
            version: 버전

        Returns:
            Tuple[model, ModelMetadata]: 모델과 메타데이터
        """
        metadata = self.get_metadata(model_id=model_id, name=name, version=version)

        if not metadata:
            raise ValueError(f"Model not found: {model_id or f'{name}:{version}'}")

        model = joblib.load(metadata.file_path)
        return model, metadata

    def get_metadata(self,
                    model_id: str = None,
                    name: str = None,
                    version: str = None) -> Optional[ModelMetadata]:
        """모델 메타데이터 조회"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        if model_id:
            cursor.execute("SELECT * FROM models WHERE model_id = ?", (model_id,))
        elif name and version:
            cursor.execute("SELECT * FROM models WHERE name = ? AND version = ?", (name, version))
        else:
            raise ValueError("Either model_id or (name, version) must be provided")

        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return self._row_to_metadata(row)

    def _row_to_metadata(self, row) -> ModelMetadata:
        """데이터베이스 행을 ModelMetadata로 변환"""
        return ModelMetadata(
            model_id=row[0],
            name=row[1],
            version=row[2],
            description=row[3],
            created_at=datetime.fromisoformat(row[4]),
            created_by=row[5],
            model_type=row[6],
            framework=row[7],
            accuracy=row[8],
            precision=row[9],
            recall=row[10],
            f1_score=row[11],
            false_positive_rate=row[12],
            false_negative_rate=row[13],
            training_data_hash=row[14],
            training_samples=row[15],
            training_duration_seconds=row[16],
            hyperparameters=json.loads(row[17]) if row[17] else {},
            status=ModelStatus(row[18]),
            tags=json.loads(row[19]) if row[19] else [],
            file_path=row[20],
            file_size_mb=row[21],
            checksum=row[22],
            deployed_at=datetime.fromisoformat(row[23]) if row[23] else None,
            deployment_config=json.loads(row[24]) if row[24] else {},
            parent_model_id=row[25],
            metadata=json.loads(row[26]) if row[26] else {}
        )

    def update_status(self, model_id: str, new_status: ModelStatus, changed_by: str, notes: str = ""):
        """모델 상태 업데이트"""
        metadata = self.get_metadata(model_id=model_id)
        if not metadata:
            raise ValueError(f"Model not found: {model_id}")

        previous_status = metadata.status

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            UPDATE models
            SET status = ?
            WHERE model_id = ?
        """, (new_status.value, model_id))

        conn.commit()
        conn.close()

        # 이력 기록
        self._log_event(
            model_id,
            'status_changed',
            notes,
            previous_status=previous_status.value,
            new_status=new_status.value,
            changed_by=changed_by
        )

    def promote_to_production(self, model_id: str, deployed_by: str, config: Dict = None):
        """모델을 프로덕션으로 승격"""
        metadata = self.get_metadata(model_id=model_id)
        if not metadata:
            raise ValueError(f"Model not found: {model_id}")

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        deployed_at = datetime.now()

        cursor.execute("""
            UPDATE models
            SET status = ?, deployed_at = ?, deployment_config = ?
            WHERE model_id = ?
        """, (
            ModelStatus.PRODUCTION.value,
            deployed_at.isoformat(),
            json.dumps(config or {}),
            model_id
        ))

        # 배포 이력 기록
        cursor.execute("""
            INSERT INTO deployment_history (
                model_id, deployment_time, environment, deployed_by,
                configuration, status, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            model_id,
            deployed_at.isoformat(),
            'production',
            deployed_by,
            json.dumps(config or {}),
            'active',
            'Promoted to production'
        ))

        conn.commit()
        conn.close()

        # 이력 기록
        self._log_event(
            model_id,
            'promoted',
            f'Promoted to production by {deployed_by}',
            new_status=ModelStatus.PRODUCTION.value,
            changed_by=deployed_by
        )

    def rollback(self, current_model_id: str, target_model_id: str, rolled_back_by: str):
        """
        모델 롤백

        Args:
            current_model_id: 현재 프로덕션 모델 ID
            target_model_id: 롤백할 모델 ID
            rolled_back_by: 롤백 실행자
        """
        # 현재 모델을 아카이브
        self.update_status(current_model_id, ModelStatus.ARCHIVED, rolled_back_by, "Rolled back")

        # 타겟 모델을 프로덕션으로
        self.promote_to_production(target_model_id, rolled_back_by, {'rollback': True})

        # 이력 기록
        self._log_event(
            target_model_id,
            'rollback',
            f'Rolled back from {current_model_id}',
            changed_by=rolled_back_by
        )

    def compare_models(self,
                      model_a_id: str,
                      model_b_id: str,
                      notes: str = "") -> Dict[str, Any]:
        """
        두 모델 비교

        Args:
            model_a_id: 모델 A ID
            model_b_id: 모델 B ID
            notes: 비교 노트

        Returns:
            Dict: 비교 결과
        """
        metadata_a = self.get_metadata(model_id=model_a_id)
        metadata_b = self.get_metadata(model_id=model_b_id)

        if not metadata_a or not metadata_b:
            raise ValueError("One or both models not found")

        metrics = ['accuracy', 'precision', 'recall', 'f1_score',
                  'false_positive_rate', 'false_negative_rate']

        comparison = {
            'model_a': {
                'id': model_a_id,
                'name': metadata_a.name,
                'version': metadata_a.version
            },
            'model_b': {
                'id': model_b_id,
                'name': metadata_b.name,
                'version': metadata_b.version
            },
            'metrics': {}
        }

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        for metric in metrics:
            value_a = getattr(metadata_a, metric)
            value_b = getattr(metadata_b, metric)

            if value_a is not None and value_b is not None:
                # 오탐률/미탐률은 낮을수록 좋음
                if 'rate' in metric:
                    winner = 'model_a' if value_a < value_b else 'model_b'
                    diff = value_b - value_a
                else:
                    winner = 'model_a' if value_a > value_b else 'model_b'
                    diff = value_a - value_b

                comparison['metrics'][metric] = {
                    'model_a': value_a,
                    'model_b': value_b,
                    'difference': diff,
                    'winner': winner
                }

                # 데이터베이스에 기록
                cursor.execute("""
                    INSERT INTO comparison_history (
                        comparison_time, model_a_id, model_b_id, metric_name,
                        model_a_value, model_b_value, winner, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    datetime.now().isoformat(),
                    model_a_id,
                    model_b_id,
                    metric,
                    value_a,
                    value_b,
                    winner,
                    notes
                ))

        conn.commit()
        conn.close()

        return comparison

    def list_models(self,
                   status: ModelStatus = None,
                   tags: List[str] = None,
                   limit: int = 100) -> List[ModelMetadata]:
        """모델 목록 조회"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = "SELECT * FROM models"
        params = []

        conditions = []
        if status:
            conditions.append("status = ?")
            params.append(status.value)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        models = [self._row_to_metadata(row) for row in rows]

        # 태그 필터링
        if tags:
            models = [m for m in models if any(tag in m.tags for tag in tags)]

        return models

    def get_production_model(self, name: str) -> Optional[ModelMetadata]:
        """프로덕션 모델 조회"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT * FROM models
            WHERE name = ? AND status = ?
            ORDER BY deployed_at DESC
            LIMIT 1
        """, (name, ModelStatus.PRODUCTION.value))

        row = cursor.fetchone()
        conn.close()

        if row:
            return self._row_to_metadata(row)
        return None

    def _log_event(self,
                  model_id: str,
                  event_type: str,
                  notes: str,
                  previous_status: str = None,
                  new_status: str = None,
                  changed_by: str = None):
        """이벤트 로그 기록"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO version_history (
                model_id, event_type, event_time, previous_status,
                new_status, changed_by, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            model_id,
            event_type,
            datetime.now().isoformat(),
            previous_status,
            new_status,
            changed_by,
            notes
        ))

        conn.commit()
        conn.close()

    def get_version_history(self, model_id: str) -> pd.DataFrame:
        """모델 버전 이력 조회"""
        conn = sqlite3.connect(self.db_path)

        query = """
            SELECT * FROM version_history
            WHERE model_id = ?
            ORDER BY event_time DESC
        """

        df = pd.read_sql_query(query, conn, params=(model_id,))
        conn.close()

        return df

    def delete_model(self, model_id: str, deleted_by: str):
        """모델 삭제 (물리적 삭제)"""
        metadata = self.get_metadata(model_id=model_id)
        if not metadata:
            raise ValueError(f"Model not found: {model_id}")

        # 상태 확인
        if metadata.status == ModelStatus.PRODUCTION:
            raise ValueError("Cannot delete a production model. Please demote it first.")

        # 파일 삭제
        model_dir = Path(metadata.file_path).parent
        if model_dir.exists():
            shutil.rmtree(model_dir)

        # 데이터베이스에서 삭제
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("DELETE FROM models WHERE model_id = ?", (model_id,))

        conn.commit()
        conn.close()

        # 이력 기록 (다른 테이블에는 남김)
        self._log_event(
            model_id,
            'deleted',
            f'Deleted by {deleted_by}',
            changed_by=deleted_by
        )


# 사용 예시
if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np

    # 레지스트리 생성
    registry = ModelRegistry()

    # 샘플 모델 학습
    X_train = np.random.rand(100, 10)
    y_train = np.random.randint(0, 2, 100)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 모델 등록
    model_id = registry.register_model(
        model=model,
        name="salary_validator",
        version="1.0.0",
        description="급여 검증 모델 - 초기 버전",
        created_by="data_scientist_1",
        model_type="RandomForest",
        framework="scikit-learn",
        metrics={
            'accuracy': 0.94,
            'precision': 0.92,
            'recall': 0.93,
            'f1_score': 0.925,
            'false_positive_rate': 0.06,
            'false_negative_rate': 0.025
        },
        training_info={
            'samples': 1000,
            'duration': 45.2,
            'data_hash': 'abc123'
        },
        hyperparameters={
            'n_estimators': 100,
            'max_depth': None,
            'random_state': 42
        },
        tags=['salary', 'validation', 'v1']
    )

    print(f"모델 등록됨: {model_id}")

    # 모델 로드
    loaded_model, metadata = registry.load_model(model_id=model_id)
    print(f"모델 로드됨: {metadata.name} v{metadata.version}")

    # 프로덕션 승격
    registry.promote_to_production(model_id, deployed_by="engineer_1")
    print("모델이 프로덕션에 배포되었습니다.")

    # 모델 목록 조회
    models = registry.list_models(status=ModelStatus.PRODUCTION)
    print(f"\n프로덕션 모델 수: {len(models)}")

    # 버전 이력 조회
    history = registry.get_version_history(model_id)
    print(f"\n버전 이력:\n{history}")
