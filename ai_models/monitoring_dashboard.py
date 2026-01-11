"""
K-IFRS 1019 앙상블 검증 시스템 - 성능 모니터링 대시보드
Phase 7.1: 실시간 모델 성능 모니터링 및 시각화

주요 기능:
1. 모델 성능 지표 실시간 추적 (정확도, 정밀도, 재현율, F1)
2. 오탐/미탐 비율 모니터링
3. 처리 시간 및 리소스 사용량 추적
4. 경고 및 알림 시스템
5. 성능 추세 분석 및 시각화
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import json
import sqlite3
from pathlib import Path
import time
from typing import Dict, List, Tuple, Any
import psutil


class PerformanceMonitor:
    """실시간 성능 모니터링 시스템"""

    def __init__(self, db_path: str = "ai_models/monitoring.db"):
        """
        성능 모니터 초기화

        Args:
            db_path: 모니터링 데이터베이스 경로
        """
        self.db_path = db_path
        self._init_database()

        # 성능 임계값 설정
        self.thresholds = {
            'accuracy': 0.95,  # 최소 정확도
            'false_positive_rate': 0.05,  # 최대 오탐률
            'false_negative_rate': 0.02,  # 최대 미탐률
            'processing_time': 5.0,  # 최대 처리 시간 (초)
            'memory_usage': 80.0,  # 최대 메모리 사용률 (%)
            'cpu_usage': 90.0  # 최대 CPU 사용률 (%)
        }

    def _init_database(self):
        """모니터링 데이터베이스 초기화"""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 성능 메트릭 테이블
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS performance_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model_name TEXT NOT NULL,
                accuracy REAL,
                precision_score REAL,
                recall_score REAL,
                f1_score REAL,
                false_positive_rate REAL,
                false_negative_rate REAL,
                processing_time REAL,
                records_processed INTEGER,
                error_count INTEGER,
                metadata TEXT
            )
        """)

        # 리소스 사용량 테이블
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS resource_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                cpu_percent REAL,
                memory_percent REAL,
                memory_mb REAL,
                disk_usage_percent REAL
            )
        """)

        # 알림 테이블
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                metric_name TEXT,
                metric_value REAL,
                threshold_value REAL,
                resolved INTEGER DEFAULT 0
            )
        """)

        conn.commit()
        conn.close()

    def log_performance(self,
                       model_name: str,
                       metrics: Dict[str, float],
                       processing_time: float,
                       records_processed: int,
                       error_count: int = 0,
                       metadata: Dict = None):
        """
        성능 메트릭 기록

        Args:
            model_name: 모델 이름
            metrics: 성능 지표 딕셔너리
            processing_time: 처리 시간
            records_processed: 처리된 레코드 수
            error_count: 오류 수
            metadata: 추가 메타데이터
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        timestamp = datetime.now().isoformat()

        cursor.execute("""
            INSERT INTO performance_metrics (
                timestamp, model_name, accuracy, precision_score, recall_score,
                f1_score, false_positive_rate, false_negative_rate,
                processing_time, records_processed, error_count, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp,
            model_name,
            metrics.get('accuracy'),
            metrics.get('precision'),
            metrics.get('recall'),
            metrics.get('f1_score'),
            metrics.get('false_positive_rate'),
            metrics.get('false_negative_rate'),
            processing_time,
            records_processed,
            error_count,
            json.dumps(metadata) if metadata else None
        ))

        conn.commit()
        conn.close()

        # 임계값 체크 및 알림 생성
        self._check_thresholds(model_name, metrics, processing_time)

    def log_resource_usage(self):
        """현재 리소스 사용량 기록"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        timestamp = datetime.now().isoformat()
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')

        cursor.execute("""
            INSERT INTO resource_usage (
                timestamp, cpu_percent, memory_percent, memory_mb, disk_usage_percent
            ) VALUES (?, ?, ?, ?, ?)
        """, (
            timestamp,
            cpu_percent,
            memory.percent,
            memory.used / (1024 * 1024),  # MB
            disk.percent
        ))

        conn.commit()
        conn.close()

        # 리소스 사용량 임계값 체크
        if cpu_percent > self.thresholds['cpu_usage']:
            self._create_alert(
                'resource',
                'warning',
                f'CPU 사용률이 임계값을 초과했습니다: {cpu_percent:.1f}%',
                'cpu_usage',
                cpu_percent,
                self.thresholds['cpu_usage']
            )

        if memory.percent > self.thresholds['memory_usage']:
            self._create_alert(
                'resource',
                'warning',
                f'메모리 사용률이 임계값을 초과했습니다: {memory.percent:.1f}%',
                'memory_usage',
                memory.percent,
                self.thresholds['memory_usage']
            )

    def _check_thresholds(self,
                         model_name: str,
                         metrics: Dict[str, float],
                         processing_time: float):
        """성능 임계값 체크 및 알림 생성"""

        # 정확도 체크
        if metrics.get('accuracy', 1.0) < self.thresholds['accuracy']:
            self._create_alert(
                'performance',
                'critical',
                f'{model_name} 모델의 정확도가 임계값 이하입니다: {metrics["accuracy"]:.3f}',
                'accuracy',
                metrics['accuracy'],
                self.thresholds['accuracy']
            )

        # 오탐률 체크
        if metrics.get('false_positive_rate', 0) > self.thresholds['false_positive_rate']:
            self._create_alert(
                'performance',
                'warning',
                f'{model_name} 모델의 오탐률이 임계값을 초과했습니다: {metrics["false_positive_rate"]:.3f}',
                'false_positive_rate',
                metrics['false_positive_rate'],
                self.thresholds['false_positive_rate']
            )

        # 미탐률 체크
        if metrics.get('false_negative_rate', 0) > self.thresholds['false_negative_rate']:
            self._create_alert(
                'performance',
                'critical',
                f'{model_name} 모델의 미탐률이 임계값을 초과했습니다: {metrics["false_negative_rate"]:.3f}',
                'false_negative_rate',
                metrics['false_negative_rate'],
                self.thresholds['false_negative_rate']
            )

        # 처리 시간 체크
        if processing_time > self.thresholds['processing_time']:
            self._create_alert(
                'performance',
                'warning',
                f'{model_name} 모델의 처리 시간이 임계값을 초과했습니다: {processing_time:.2f}초',
                'processing_time',
                processing_time,
                self.thresholds['processing_time']
            )

    def _create_alert(self,
                     alert_type: str,
                     severity: str,
                     message: str,
                     metric_name: str = None,
                     metric_value: float = None,
                     threshold_value: float = None):
        """알림 생성"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        timestamp = datetime.now().isoformat()

        cursor.execute("""
            INSERT INTO alerts (
                timestamp, alert_type, severity, message,
                metric_name, metric_value, threshold_value
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp, alert_type, severity, message,
            metric_name, metric_value, threshold_value
        ))

        conn.commit()
        conn.close()

    def get_recent_metrics(self,
                          hours: int = 24,
                          model_name: str = None) -> pd.DataFrame:
        """최근 성능 메트릭 조회"""
        conn = sqlite3.connect(self.db_path)

        query = """
            SELECT * FROM performance_metrics
            WHERE timestamp >= datetime('now', '-{} hours')
        """.format(hours)

        if model_name:
            query += f" AND model_name = '{model_name}'"

        query += " ORDER BY timestamp DESC"

        df = pd.read_sql_query(query, conn)
        conn.close()

        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])

        return df

    def get_recent_resource_usage(self, hours: int = 24) -> pd.DataFrame:
        """최근 리소스 사용량 조회"""
        conn = sqlite3.connect(self.db_path)

        query = """
            SELECT * FROM resource_usage
            WHERE timestamp >= datetime('now', '-{} hours')
            ORDER BY timestamp DESC
        """.format(hours)

        df = pd.read_sql_query(query, conn)
        conn.close()

        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])

        return df

    def get_unresolved_alerts(self) -> pd.DataFrame:
        """미해결 알림 조회"""
        conn = sqlite3.connect(self.db_path)

        query = """
            SELECT * FROM alerts
            WHERE resolved = 0
            ORDER BY timestamp DESC
        """

        df = pd.read_sql_query(query, conn)
        conn.close()

        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])

        return df

    def resolve_alert(self, alert_id: int):
        """알림 해결 처리"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            UPDATE alerts
            SET resolved = 1
            WHERE id = ?
        """, (alert_id,))

        conn.commit()
        conn.close()

    def get_performance_summary(self, hours: int = 24) -> Dict[str, Any]:
        """성능 요약 통계"""
        df = self.get_recent_metrics(hours)

        if df.empty:
            return {}

        summary = {
            'total_records_processed': df['records_processed'].sum(),
            'total_errors': df['error_count'].sum(),
            'avg_accuracy': df['accuracy'].mean(),
            'avg_processing_time': df['processing_time'].mean(),
            'avg_false_positive_rate': df['false_positive_rate'].mean(),
            'avg_false_negative_rate': df['false_negative_rate'].mean(),
            'models_evaluated': df['model_name'].nunique(),
            'evaluation_count': len(df)
        }

        return summary


class DashboardUI:
    """Streamlit 기반 모니터링 대시보드 UI"""

    def __init__(self, monitor: PerformanceMonitor):
        """
        대시보드 UI 초기화

        Args:
            monitor: 성능 모니터 인스턴스
        """
        self.monitor = monitor

    def run(self):
        """대시보드 실행"""
        st.set_page_config(
            page_title="K-IFRS 1019 모니터링",
            page_icon="📊",
            layout="wide"
        )

        st.title("📊 K-IFRS 1019 앙상블 검증 시스템 - 성능 모니터링")
        st.markdown("---")

        # 사이드바 설정
        with st.sidebar:
            st.header("⚙️ 설정")

            time_range = st.selectbox(
                "시간 범위",
                options=[1, 6, 12, 24, 48, 72],
                index=3,
                format_func=lambda x: f"최근 {x}시간"
            )

            auto_refresh = st.checkbox("자동 새로고침", value=True)
            if auto_refresh:
                refresh_interval = st.slider(
                    "새로고침 간격 (초)",
                    min_value=10,
                    max_value=300,
                    value=60
                )

            st.markdown("---")

            # 임계값 설정
            st.subheader("🎯 임계값 설정")

            with st.expander("성능 임계값"):
                accuracy_threshold = st.slider(
                    "최소 정확도",
                    min_value=0.80,
                    max_value=0.99,
                    value=self.monitor.thresholds['accuracy'],
                    step=0.01
                )

                fp_threshold = st.slider(
                    "최대 오탐률",
                    min_value=0.01,
                    max_value=0.20,
                    value=self.monitor.thresholds['false_positive_rate'],
                    step=0.01
                )

                fn_threshold = st.slider(
                    "최대 미탐률",
                    min_value=0.01,
                    max_value=0.10,
                    value=self.monitor.thresholds['false_negative_rate'],
                    step=0.01
                )

            # 임계값 업데이트
            if st.button("임계값 적용"):
                self.monitor.thresholds['accuracy'] = accuracy_threshold
                self.monitor.thresholds['false_positive_rate'] = fp_threshold
                self.monitor.thresholds['false_negative_rate'] = fn_threshold
                st.success("임계값이 업데이트되었습니다!")

        # 메인 대시보드
        self._show_alerts()
        self._show_summary_metrics(time_range)
        self._show_performance_charts(time_range)
        self._show_resource_usage(time_range)
        self._show_detailed_metrics(time_range)

        # 자동 새로고침
        if auto_refresh:
            time.sleep(refresh_interval)
            st.rerun()

    def _show_alerts(self):
        """알림 표시"""
        st.header("🚨 알림")

        alerts_df = self.monitor.get_unresolved_alerts()

        if alerts_df.empty:
            st.success("✅ 현재 활성화된 알림이 없습니다.")
        else:
            # 심각도별 색상
            severity_colors = {
                'critical': '🔴',
                'warning': '🟡',
                'info': '🔵'
            }

            for _, alert in alerts_df.iterrows():
                severity_icon = severity_colors.get(alert['severity'], '⚪')

                with st.expander(
                    f"{severity_icon} [{alert['severity'].upper()}] {alert['message']}",
                    expanded=(alert['severity'] == 'critical')
                ):
                    col1, col2 = st.columns([3, 1])

                    with col1:
                        st.write(f"**시간:** {alert['timestamp']}")
                        st.write(f"**유형:** {alert['alert_type']}")

                        if alert['metric_name']:
                            st.write(f"**메트릭:** {alert['metric_name']}")
                            st.write(f"**현재 값:** {alert['metric_value']:.3f}")
                            st.write(f"**임계값:** {alert['threshold_value']:.3f}")

                    with col2:
                        if st.button("해결", key=f"resolve_{alert['id']}"):
                            self.monitor.resolve_alert(alert['id'])
                            st.rerun()

        st.markdown("---")

    def _show_summary_metrics(self, hours: int):
        """요약 메트릭 표시"""
        st.header("📈 성능 요약")

        summary = self.monitor.get_performance_summary(hours)

        if not summary:
            st.info("표시할 데이터가 없습니다.")
            return

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "평균 정확도",
                f"{summary['avg_accuracy']:.2%}",
                delta=None
            )

        with col2:
            st.metric(
                "처리된 레코드",
                f"{summary['total_records_processed']:,}",
                delta=None
            )

        with col3:
            st.metric(
                "평균 오탐률",
                f"{summary['avg_false_positive_rate']:.2%}",
                delta=None,
                delta_color="inverse"
            )

        with col4:
            st.metric(
                "평균 미탐률",
                f"{summary['avg_false_negative_rate']:.2%}",
                delta=None,
                delta_color="inverse"
            )

        col5, col6, col7, col8 = st.columns(4)

        with col5:
            st.metric(
                "평가 횟수",
                f"{summary['evaluation_count']:,}",
                delta=None
            )

        with col6:
            st.metric(
                "평가된 모델 수",
                f"{summary['models_evaluated']}",
                delta=None
            )

        with col7:
            st.metric(
                "평균 처리 시간",
                f"{summary['avg_processing_time']:.2f}초",
                delta=None
            )

        with col8:
            st.metric(
                "총 오류 수",
                f"{summary['total_errors']:,}",
                delta=None,
                delta_color="inverse"
            )

        st.markdown("---")

    def _show_performance_charts(self, hours: int):
        """성능 차트 표시"""
        st.header("📊 성능 추이")

        df = self.monitor.get_recent_metrics(hours)

        if df.empty:
            st.info("표시할 데이터가 없습니다.")
            return

        # 정확도 추이
        fig_accuracy = go.Figure()

        for model in df['model_name'].unique():
            model_df = df[df['model_name'] == model]
            fig_accuracy.add_trace(go.Scatter(
                x=model_df['timestamp'],
                y=model_df['accuracy'],
                mode='lines+markers',
                name=model
            ))

        fig_accuracy.add_hline(
            y=self.monitor.thresholds['accuracy'],
            line_dash="dash",
            line_color="red",
            annotation_text="임계값"
        )

        fig_accuracy.update_layout(
            title="정확도 추이",
            xaxis_title="시간",
            yaxis_title="정확도",
            yaxis_tickformat=".1%",
            hovermode='x unified'
        )

        st.plotly_chart(fig_accuracy, use_container_width=True)

        # 오탐/미탐률 추이
        col1, col2 = st.columns(2)

        with col1:
            fig_fp = px.line(
                df,
                x='timestamp',
                y='false_positive_rate',
                color='model_name',
                title="오탐률 추이"
            )
            fig_fp.add_hline(
                y=self.monitor.thresholds['false_positive_rate'],
                line_dash="dash",
                line_color="red"
            )
            fig_fp.update_yaxes(tickformat=".1%")
            st.plotly_chart(fig_fp, use_container_width=True)

        with col2:
            fig_fn = px.line(
                df,
                x='timestamp',
                y='false_negative_rate',
                color='model_name',
                title="미탐률 추이"
            )
            fig_fn.add_hline(
                y=self.monitor.thresholds['false_negative_rate'],
                line_dash="dash",
                line_color="red"
            )
            fig_fn.update_yaxes(tickformat=".1%")
            st.plotly_chart(fig_fn, use_container_width=True)

        # 처리 시간 추이
        fig_time = px.box(
            df,
            x='model_name',
            y='processing_time',
            title="모델별 처리 시간 분포"
        )
        fig_time.add_hline(
            y=self.monitor.thresholds['processing_time'],
            line_dash="dash",
            line_color="red",
            annotation_text="임계값"
        )
        st.plotly_chart(fig_time, use_container_width=True)

        st.markdown("---")

    def _show_resource_usage(self, hours: int):
        """리소스 사용량 표시"""
        st.header("💻 리소스 사용량")

        df = self.monitor.get_recent_resource_usage(hours)

        if df.empty:
            st.info("표시할 데이터가 없습니다.")
            return

        col1, col2 = st.columns(2)

        with col1:
            # CPU 사용률
            fig_cpu = go.Figure()
            fig_cpu.add_trace(go.Scatter(
                x=df['timestamp'],
                y=df['cpu_percent'],
                mode='lines',
                name='CPU 사용률',
                fill='tozeroy'
            ))
            fig_cpu.add_hline(
                y=self.monitor.thresholds['cpu_usage'],
                line_dash="dash",
                line_color="red",
                annotation_text="임계값"
            )
            fig_cpu.update_layout(
                title="CPU 사용률",
                xaxis_title="시간",
                yaxis_title="사용률 (%)",
                yaxis_range=[0, 100]
            )
            st.plotly_chart(fig_cpu, use_container_width=True)

        with col2:
            # 메모리 사용률
            fig_mem = go.Figure()
            fig_mem.add_trace(go.Scatter(
                x=df['timestamp'],
                y=df['memory_percent'],
                mode='lines',
                name='메모리 사용률',
                fill='tozeroy'
            ))
            fig_mem.add_hline(
                y=self.monitor.thresholds['memory_usage'],
                line_dash="dash",
                line_color="red",
                annotation_text="임계값"
            )
            fig_mem.update_layout(
                title="메모리 사용률",
                xaxis_title="시간",
                yaxis_title="사용률 (%)",
                yaxis_range=[0, 100]
            )
            st.plotly_chart(fig_mem, use_container_width=True)

        # 현재 리소스 상태
        st.subheader("현재 리소스 상태")

        latest = df.iloc[0]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "CPU 사용률",
                f"{latest['cpu_percent']:.1f}%"
            )
            st.progress(min(latest['cpu_percent'] / 100, 1.0))

        with col2:
            st.metric(
                "메모리 사용률",
                f"{latest['memory_percent']:.1f}%"
            )
            st.progress(min(latest['memory_percent'] / 100, 1.0))

        with col3:
            st.metric(
                "메모리 사용량",
                f"{latest['memory_mb']:.0f} MB"
            )

        st.markdown("---")

    def _show_detailed_metrics(self, hours: int):
        """상세 메트릭 테이블 표시"""
        st.header("📋 상세 메트릭")

        df = self.monitor.get_recent_metrics(hours)

        if df.empty:
            st.info("표시할 데이터가 없습니다.")
            return

        # 표시할 컬럼 선택
        display_columns = [
            'timestamp', 'model_name', 'accuracy', 'precision_score',
            'recall_score', 'f1_score', 'false_positive_rate',
            'false_negative_rate', 'processing_time', 'records_processed',
            'error_count'
        ]

        # 데이터프레임 스타일링
        styled_df = df[display_columns].copy()
        styled_df['timestamp'] = styled_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')

        # 숫자 포맷팅
        format_dict = {
            'accuracy': '{:.2%}',
            'precision_score': '{:.2%}',
            'recall_score': '{:.2%}',
            'f1_score': '{:.3f}',
            'false_positive_rate': '{:.2%}',
            'false_negative_rate': '{:.2%}',
            'processing_time': '{:.2f}s',
            'records_processed': '{:,}',
            'error_count': '{:,}'
        }

        st.dataframe(
            styled_df.head(50),
            use_container_width=True,
            hide_index=True
        )

        # CSV 다운로드
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 CSV로 다운로드",
            data=csv,
            file_name=f"performance_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )


def main():
    """메인 실행 함수"""
    monitor = PerformanceMonitor()
    dashboard = DashboardUI(monitor)
    dashboard.run()


if __name__ == "__main__":
    main()
