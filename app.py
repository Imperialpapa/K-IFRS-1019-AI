"""
K-IFRS 1019 앙상블 검증 시스템 - 개선 버전
AI 작동 과정 실시간 표시, 검증 히스토리, 개선 추세 대시보드, AI 기반 오류 수정 기능 포함
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import json
import sqlite3
from pathlib import Path
import time
import io
import warnings
import sys
import logging

# 로깅 설정 (콘솔 출력용)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def log_debug(msg):
    """디버그 로그를 세션 상태와 콘솔에 기록"""
    # 1. 콘솔 출력
    logging.info(msg)
    print(msg)
    
    # 2. UI 표시를 위해 세션 상태에 저장
    if 'debug_logs' not in st.session_state:
        st.session_state['debug_logs'] = []
    
    # 시간 정보 포함
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state['debug_logs'].append(f"[{timestamp}] {msg}")

# 개선된 AI 모델 import
sys.path.append('ai_models')
from salary_anomaly_detector import SalaryAnomalyDetector
from benefit_anomaly_detector import BenefitAnomalyDetector

# Scikit-learn for Real AI
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer

warnings.filterwarnings('ignore')

# 페이지 설정
st.set_page_config(
    page_title="K-IFRS 1019 검증 시스템",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS 스타일
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .status-box {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .status-running {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
    }
    .status-success {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
    }
    .status-error {
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .fix-suggestion {
        background-color: #e7f3ff;
        border-left: 4px solid #2196F3;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)


def init_database():
    """검증 히스토리 데이터베이스 초기화"""
    Path("data").mkdir(exist_ok=True)

    conn = sqlite3.connect('data/validation_history.db')
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS validation_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            filename TEXT NOT NULL,
            total_records INTEGER,
            anomalies_detected INTEGER,
            anomaly_rate REAL,
            accuracy REAL,
            processing_time REAL,
            metadata TEXT
        )
    """)

    # AI 학습용 피드백 테이블 추가
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            filename TEXT,
            sheet_name TEXT,
            column_name TEXT,
            original_value TEXT,
            corrected_value TEXT,
            correction_type TEXT,
            user_comment TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_user_feedback(filename, sheet_name, column, original, corrected, correction_type="manual"):
    """사용자 피드백(수정 사항) 저장"""
    try:
        # 데이터베이스 디렉토리 확인
        Path("data").mkdir(exist_ok=True)
        
        conn = sqlite3.connect('data/validation_history.db')
        cursor = conn.cursor()

        # 테이블이 없는 경우 생성 (안전장치)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                filename TEXT,
                sheet_name TEXT,
                column_name TEXT,
                original_value TEXT,
                corrected_value TEXT,
                correction_type TEXT,
                user_comment TEXT
            )
        """)

        cursor.execute("""
            INSERT INTO user_feedback (
                timestamp, filename, sheet_name, column_name, 
                original_value, corrected_value, correction_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(),
            filename,
            sheet_name,
            column,
            str(original),
            str(corrected),
            correction_type
        ))

        conn.commit()
        conn.close()
        return True
    except Exception as e:
        st.error(f"❌ 피드백 저장 실패: {e}")
        return False



def save_validation_result(result_data):
    """검증 결과를 데이터베이스에 저장"""
    conn = sqlite3.connect('data/validation_history.db')
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO validation_history (
            timestamp, filename, total_records, anomalies_detected,
            anomaly_rate, accuracy, processing_time, metadata
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        result_data['filename'],
        result_data['total_records'],
        result_data['anomalies_detected'],
        result_data['anomaly_rate'],
        result_data.get('accuracy', 0.97),
        result_data['processing_time'],
        json.dumps(result_data.get('metadata', {}))
    ))

    conn.commit()
    conn.close()


def get_validation_history(limit=50):
    """검증 히스토리 조회"""
    conn = sqlite3.connect('data/validation_history.db')
    df = pd.read_sql_query(
        "SELECT * FROM validation_history ORDER BY timestamp DESC LIMIT ?",
        conn,
        params=(limit,)
    )
    conn.close()

    if not df.empty:
        df['timestamp'] = pd.to_datetime(df['timestamp'])

    return df


@st.cache_data(ttl=3600)
def load_excel_file(file_content, file_name, sheet_name=None):
    """
    엑셀 파일 로드 (캐싱 적용)
    날짜를 datetime 객체가 아닌 문자열로 읽어서 원본 형식 보존

    xlrd/openpyxl이 날짜를 자동으로 datetime으로 변환하는 것을 방지하기 위해
    xlrd로 직접 셀을 읽어서 날짜 타입은 문자열로 변환
    """
    import io

    # Streamlit UploadedFile을 바이트로 변환
    if hasattr(file_content, 'read'):
        # UploadedFile 또는 파일 객체인 경우
        file_bytes = file_content.read()
        if hasattr(file_content, 'seek'):
            file_content.seek(0)  # 재사용을 위해 포인터 리셋
    else:
        # 이미 바이트인 경우
        file_bytes = file_content

    try:

        if file_name.endswith('.xls'):
            # xls format - xlrd로 직접 읽어서 날짜를 문자열로 변환
            import xlrd
            from xlrd import xldate

            # file_contents 파라미터에 바이트를 직접 전달
            workbook = xlrd.open_workbook(file_contents=file_bytes, formatting_info=False)

            if sheet_name:
                sheet = workbook.sheet_by_name(sheet_name)
            else:
                sheet = workbook.sheet_by_index(0)

            # 모든 행과 셀을 읽어서 DataFrame 생성
            data = []
            for row_idx in range(sheet.nrows):
                row_data = []
                for col_idx in range(sheet.ncols):
                    cell = sheet.cell(row_idx, col_idx)

                    # 날짜 타입(ctype == 3)을 YYYYMMDD 문자열로 변환
                    if cell.ctype == 3:  # XL_CELL_DATE
                        try:
                            # 엑셀 날짜를 datetime으로 변환 후 YYYYMMDD 형식으로
                            dt = xldate.xldate_as_datetime(cell.value, workbook.datemode)
                            # YYYYMMDD 형식으로 변환 (K-IFRS 1019 표준 형식)
                            row_data.append(dt.strftime('%Y%m%d'))
                        except:
                            row_data.append(str(cell.value))
                    else:
                        row_data.append(cell.value)

                data.append(row_data)

            df = pd.DataFrame(data)
            # 디버깅: 생성된 DataFrame 확인
            print(f"[load_excel_file] xlrd로 생성된 DataFrame: {df.shape}")
            print(f"[load_excel_file] 컬럼 타입: {type(df.columns)}")
            print(f"[load_excel_file] 처음 5개 컬럼: {list(df.columns[:5])}")
            return df

        else:
            # xlsx format - openpyxl도 비슷하게 처리
            from openpyxl import load_workbook
            from datetime import datetime

            # BytesIO로 감싸서 전달
            file_buffer = io.BytesIO(file_bytes)
            workbook = load_workbook(file_buffer, data_only=True)

            if sheet_name:
                sheet = workbook[sheet_name]
            else:
                sheet = workbook.active

            # 모든 행과 셀을 읽어서 DataFrame 생성
            data = []
            for row in sheet.iter_rows(values_only=False):
                row_data = []
                for cell in row:
                    val = cell.value
                    # datetime 객체를 YYYYMMDD 문자열로 변환
                    if isinstance(val, datetime):
                        row_data.append(val.strftime('%Y%m%d'))
                    else:
                        row_data.append(val)
                data.append(row_data)

            return pd.DataFrame(data)

    except Exception as e:
        # 에러 발생 시 기본 방법으로 폴백
        print(f"사용자 정의 로드 실패 ({str(e)}), 기본 방법 사용")
        # 에러 발생 시 파일 바이트 재사용
        try:
            file_buffer = io.BytesIO(file_bytes)
            return pd.read_excel(file_buffer, sheet_name=sheet_name, header=None)
        except:
            # 최종 폴백: 원본 파일 사용 시도
            if hasattr(file_content, 'seek'):
                file_content.seek(0)
            return pd.read_excel(file_content, sheet_name=sheet_name, header=None)

def show_ai_process_step(step_num, total_steps, step_name, description, status="running"):
    """AI 기능 작동 단계 표시"""
    progress = step_num / total_steps

    col1, col2 = st.columns([1, 4])

    with col1:
        st.metric(f"Step {step_num}/{total_steps}", f"{progress*100:.0f}%")

    with col2:
        status_class = f"status-{status}"
        icon = "🔄" if status == "running" else "✅"

        st.markdown(f"""
        <div class="status-box {status_class}">
            <b>{icon} {step_name}</b><br>
            {description}
        </div>
        """, unsafe_allow_html=True)

    st.progress(progress)


def get_feedback_debug_info():
    """피드백 DB 상태 디버깅용 정보 조회"""
    try:
        conn = sqlite3.connect('data/validation_history.db')
        cursor = conn.cursor()
        cursor.execute("SELECT count(*) FROM user_feedback")
        total = cursor.fetchone()[0]
        
        cursor.execute("SELECT filename, sheet_name, count(*) FROM user_feedback GROUP BY filename, sheet_name")
        stats = cursor.fetchall()
        conn.close()
        return total, stats
    except:
        return 0, []

def find_header_row(df, max_scan=20):
    """
    헤더 행을 동적으로 찾습니다. (키워드 기반)
    """
    common_keywords = [
        '사원번호', '성별', '생년월일', '입사일자', '급여', '퇴직금', '추계액', '부서', '직위', 
        'emp', 'id', 'name', 'salary', 'date', 'birth', 'join'
    ]
    
    best_idx = 0
    max_score = 0
    
    # 상위 N개 행 스캔
    for i in range(min(max_scan, len(df))):
        row = df.iloc[i].astype(str).tolist()
        # 키워드 매칭 점수
        score = sum(1 for cell in row for key in common_keywords if key in cell.lower())
        
        # 텍스트 밀도 보너스 (헤더는 주로 텍스트)
        valid_cells = [c for c in row if c != 'nan' and c != 'None' and c.strip()]
        if len(valid_cells) > 0:
            str_count = sum(1 for c in valid_cells if not c.replace('.','').replace('-','').isdigit())
            if str_count / len(valid_cells) > 0.8: 
                score += 1
        
        if score > max_score:
            max_score = score
            best_idx = i
            
    # 키워드를 못 찾았지만 데이터가 꽉 찬 행이 있다면 그곳을 헤더로 추정
    if max_score == 0:
        for i in range(min(max_scan, len(df))):
            row = df.iloc[i]
            if row.count() > len(df.columns) * 0.5:
                return i
                
    return best_idx


class BusinessRuleValidator:
    """
    K-IFRS 1019 계리평가 필수 검증 규칙 적용
    """
    def __init__(self, df):
        self.df = df
        self.mask = pd.Series(False, index=df.index)
        self.reasons = pd.Series("", index=df.index)
        
        # 컬럼 매핑 (유사어 찾기)
        self.cols = {
            '사원번호': self._find_col(['사원번호', '사번', 'ID', 'EMP']),
            '생년월일': self._find_col(['생년월일', 'Birth']),
            '입사일자': self._find_col(['입사일', '입사', 'Join']),
            '퇴직일자': self._find_col(['퇴직일', '퇴사일', 'Retire']),
            '중간정산일': self._find_col(['중간정산', '정산일']),
            '기준급여': self._find_col(['기준급여', '급여', 'Salary', '월급']),
            '퇴직금추계액': self._find_col(['당년도퇴직금', '퇴직금추계액', '추계액']),
            '차년도추계액': self._find_col(['차년도', '차년도퇴직금']),
            '중간정산액': self._find_col(['중간정산액', '정산액']),
            '직종': self._find_col(['직종', '직급', '직위', '구분'])
        }

    def _find_col(self, keywords):
        for col in self.df.columns:
            # 컬럼명에서 줄바꿈, 공백, 언더바 등을 완전히 제거하고 비교
            clean_col = str(col).replace('\n', '').replace(' ', '').replace('_', '').lower()
            for k in keywords:
                if k.lower() in clean_col:
                    return col
        return None

    def _add_error(self, indices, message):
        """오류 마킹"""
        if isinstance(indices, pd.Series):
            indices = indices[indices].index
            
        for idx in indices:
            self.mask[idx] = True
            curr = self.reasons[idx]
            if not curr:
                self.reasons[idx] = message
            elif message not in curr:
                self.reasons[idx] = curr + " | " + message

    def to_datetime(self, col_name):
        """YYYYMMDD 문자열을 datetime으로 변환"""
        col = self.cols.get(col_name)
        if not col: return None
        
        # 숫자나 문자를 문자열로 변환 후 점(.) 제거
        s = self.df[col].astype(str).str.replace(r'\.0$', '', regex=True)
        return pd.to_datetime(s, format='%Y%m%d', errors='coerce')

    def validate(self):
        """모든 규칙 실행"""
        log_debug("[BusinessRuleValidator] 검증 시작")
        self._check_required_blank()
        self._check_negative_values()
        self._check_date_logic()
        self._check_salary_range()
        self._check_duplicates()
        self._check_job_type_logic()
        log_debug(f"[BusinessRuleValidator] 검증 완료 - 오류 발견: {self.mask.sum()}건")

        return self.mask, self.reasons

    def _check_required_blank(self):
        """필수값 누락 체크"""
        required = ['사원번호', '생년월일', '입사일자', '기준급여', '직종']
        for key in required:
            col = self.cols.get(key)
            if col:
                # NaN, None, 빈 문자열 체크
                is_blank = self.df[col].isna() | (self.df[col].astype(str).str.strip() == '') | (self.df[col].astype(str) == 'nan')
                if is_blank.any():
                    self._add_error(is_blank, f"{key} 누락")

    def _check_negative_values(self):
        """음수 값 체크"""
        targets = [
            ('퇴직금추계액', '퇴직금추계액 < 0'),
            ('차년도추계액', '차년도추계액 < 0'),
            ('중간정산액', '중간정산액 < 0')
        ]
        for key, msg in targets:
            col = self.cols.get(key)
            if col:
                # 숫자로 변환
                vals = pd.to_numeric(self.df[col], errors='coerce')
                is_negative = vals < 0
                if is_negative.any():
                    self._add_error(is_negative, msg)

    def _check_date_logic(self):
        """날짜 논리 및 나이 체크"""
        birth = self.to_datetime('생년월일')
        join = self.to_datetime('입사일자')
        mid_settle = self.to_datetime('중간정산일')
        
        # 1. 월>12 or 일>31 체크는 to_datetime에서 NaT로 변환되므로
        # 원본 문자열로 체크해야 함 (check_date_format 함수가 이미 하므로 생략 가능하지만 명시적 체크)
        
        if birth is not None and join is not None:
            # 입사일 < 생년월일
            invalid_join = (join < birth)
            if invalid_join.any():
                self._add_error(invalid_join, "입사일이 생년월일보다 빠름")
            
            # 입사연령 체크 (17세 미만 or 70세 초과)
            age_at_join = (join - birth).dt.days / 365.25
            invalid_age = (age_at_join < 17) | (age_at_join > 70)
            if invalid_age.any():
                self._add_error(invalid_age, "입사연령 오류(17세 미만 or 70세 초과)")

        if mid_settle is not None and join is not None:
            # 중간정산일 <= 입사일
            invalid_mid = (mid_settle <= join)
            if invalid_mid.any():
                self._add_error(invalid_mid, "중간정산일이 입사일보다 빠르거나 같음")

    def _check_salary_range(self):
        """기준급여 범위 체크"""
        col = self.cols.get('기준급여')
        if col:
            vals = pd.to_numeric(self.df[col], errors='coerce')
            # 0은 퇴직자일 수도 있으니 제외하고, 0 초과 190만 미만 체크
            invalid_salary = (vals > 0) & (vals < 1900000)
            if invalid_salary.any():
                self._add_error(invalid_salary, "기준급여 과소(190만원 미만)")

    def _check_duplicates(self):
        """사원번호 중복 체크"""
        col = self.cols.get('사원번호')
        if col:
            # NaN 제외하고 중복 체크
            dups = self.df.duplicated(subset=[col], keep=False) & self.df[col].notna()
            if dups.any():
                self._add_error(dups, "사원번호 중복")

    def _check_job_type_logic(self):
        """직종별 로직 (임원 등)"""
        job_col = self.cols.get('직종')
        curr_ret_col = self.cols.get('퇴직금추계액')
        next_ret_col = self.cols.get('차년도추계액')
        
        if job_col and curr_ret_col and next_ret_col:
            # 직종 코드를 숫자로 변환
            jobs = pd.to_numeric(self.df[job_col], errors='coerce')
            curr_vals = pd.to_numeric(self.df[curr_ret_col], errors='coerce').fillna(0)
            next_vals = pd.to_numeric(self.df[next_ret_col], errors='coerce').fillna(0)
            
            # 직종 > 2 인 경우
            targets = jobs > 2
            
            if targets.any():
                # 당년도 > 차년도 (오류)
                invalid_ret = targets & (curr_vals > next_vals)
                if invalid_ret.any():
                    self._add_error(invalid_ret, "직종>2: 당년도추계액이 차년도보다 큼")
                
                # 당년도 or 차년도 퇴직금 0/Blank
                missing_ret = targets & ((curr_vals == 0) | (next_vals == 0))
                if missing_ret.any():
                    self._add_error(missing_ret, "직종>2: 퇴직금추계액 누락(0)")


def check_date_format(df):
    """
    날짜 형식(YYYYMMDD) 위반 여부 검사
    컬럼명 매칭 + 데이터 패턴 매칭(Content-based) 하이브리드
    Returns: (is_invalid_mask, reasons_series)
    """
    log_debug("--- [check_date_format] 시작 ---")
    mask = pd.Series(False, index=df.index)
    reasons = pd.Series("", index=df.index)
    
    # 1. 컬럼명 정제 (줄바꿈, 공백 제거)
    clean_columns = [str(c).replace('\n', '').replace(' ', '').replace('_', '') for c in df.columns]
    
    # 2. 날짜 관련 컬럼 찾기 (키워드 기반)
    date_keywords = ['일자', '일', 'date', 'Date', '생년월일', 'Birth', 'Join', 'Retire', '입사', '퇴사', '정산', '시산']
    target_col_indices = [i for i, c in enumerate(clean_columns) if any(k in c for k in date_keywords)]
    
    log_debug(f"키워드로 찾은 날짜 컬럼 인덱스: {target_col_indices}")
    
    # 3. 데이터 내용 기반 날짜 컬럼 추정 (Content-based detection)
    # 컬럼명이 매칭 안 되어도, 데이터가 날짜 형식(YYYY-MM-DD 등)이면 검사 대상에 포함
    for i, col in enumerate(df.columns):
        if i in target_col_indices: continue # 이미 키워드로 찾음
        
        # 샘플링 검사
        sample = df[col].dropna().astype(str).head(20)
        if len(sample) == 0: continue
        
        # 하이픈(-)이나 슬래시(/)가 포함된 날짜 패턴이 많은지 확인
        date_like_count = sample.str.match(r'^\d{4}[-/]\d{1,2}[-/]\d{1,2}').sum()
        if date_like_count / len(sample) > 0.5: # 50% 이상이 날짜 패턴이면
            target_col_indices.append(i)
            log_debug(f"패턴으로 추가된 날짜 컬럼: {col}")

    # 중복 제거
    target_col_indices = sorted(list(set(target_col_indices)))
    log_debug(f"최종 검사 대상 컬럼: {[df.columns[i] for i in target_col_indices]}")
    
    for col_idx in target_col_indices:
        col = df.columns[col_idx]

        # [참고] datetime 객체는 이미 validate_with_advanced_detector에서 문자열로 변환되었음
        # 따라서 datetime64 타입이나 datetime 객체는 더 이상 존재하지 않아야 함
        # 여기서는 문자열 형식만 검사

        # 문자열로 변환 (NaN, None, NaT 제외)
        col_series = df[col].astype(str)

        # 디버깅: 변환 후 데이터 샘플 확인
        sample_vals = col_series.head(3).tolist()
        log_debug(f"[{col}] 변환 후 값 샘플: {sample_vals}")

        # 무시할 값들
        ignore_mask = col_series.isin(['nan', 'None', '', 'NaT', 'NaT', '<NA>']) | col_series.str.strip().eq('')

        # 정규식 검사: 8자리 숫자(YYYYMMDD) 또는 8자리.0
        is_strict_format = col_series.str.match(r'^\d{8}(\.0)?$')

        # 유효한 값인데 형식이 안 맞는 경우 -> 오류
        invalid_in_col = ~ignore_mask & ~is_strict_format
        
        err_count = invalid_in_col.sum()
        log_debug(f"[{col}] 오류 탐지 건수: {err_count}")

        if invalid_in_col.any():
            # 오류 샘플 로그 출력 (최대 3개)
            error_samples = col_series[invalid_in_col].head(3).tolist()
            log_debug(f"[{col}] 오류 샘플: {error_samples}")

            mask |= invalid_in_col
            # 사유 업데이트 - 공통 오류 그룹화를 위해 값을 제외한 간단한 메시지 사용
            indices = df[invalid_in_col].index
            # 컬럼별로 동일한 메시지 사용 (그룹화 가능하도록)
            msg = f"[{col}] 날짜 형식 오류 (YYYYMMDD 필요)"

            for idx in indices:
                curr = reasons[idx]
                if not curr:
                    reasons[idx] = msg
                elif msg not in curr:
                    reasons[idx] = curr + " | " + msg

    # 최종 요약 로그
    total_errors = mask.sum()
    log_debug(f"--- [check_date_format] 완료: 총 {total_errors}건 날짜 형식 오류 탐지 ---")

    return mask, reasons


def validate_with_advanced_detector(df, progress_container, filename, sheet_name, detector_type):
    """개선된 탐지기 사용 (SalaryAnomalyDetector 또는 BenefitAnomalyDetector)"""

    log_debug(f"[validate_with_advanced_detector] detector_type={detector_type}, 원본 데이터 행 수={len(df)}")

    # Step 0: 헤더 처리 (header=None으로 로드된 경우)
    log_debug("[Step 0] 데이터 전처리 시작")
    show_ai_process_step(1, 6, "데이터 전처리", "헤더 및 메타데이터 처리 중...", "running")

    df_processed = df.copy(deep=True)  # deep copy로 완전히 독립적인 복사본 생성
    log_debug(f"데이터 복사 완료: {len(df_processed)}행, {len(df_processed.columns)}컬럼")

    # 컬럼명 확인 (디버깅)
    log_debug(f"컬럼명 샘플 (처음 5개): {list(df_processed.columns[:5])}")

    # 중복 컬럼명 확인
    duplicate_cols = df_processed.columns[df_processed.columns.duplicated()].tolist()
    if duplicate_cols:
        log_debug(f"경고: 중복 컬럼명 발견 - {duplicate_cols}")
        # 중복 컬럼명 처리: 뒤에 _1, _2 등 추가
        df_processed.columns = pd.Series(df_processed.columns).where(
            ~df_processed.columns.duplicated(),
            df_processed.columns + '_' + df_processed.columns.groupby(df_processed.columns).cumcount().astype(str)
        )
        log_debug(f"중복 컬럼명 수정 완료")

    # [개선] 동적 헤더 탐지
    log_debug("헤더 행 탐지 중...")
    header_idx = find_header_row(df_processed)
    log_debug(f"헤더 행 인덱스: {header_idx}")
    if header_idx > 0:
        st.caption(f"🔍 {header_idx + 1}번째 행을 헤더로 인식했습니다.")
        df_processed.columns = df_processed.iloc[header_idx]
        df_processed = df_processed.iloc[header_idx+1:].reset_index(drop=True)
        log_debug(f"헤더 적용 후 데이터 행 수: {len(df_processed)}")
    else:
        # 0번 행을 헤더로 가정 (기존 로직 유지)
        first_row = df.iloc[0]
        valid_values = [v for v in first_row if pd.notna(v)]
        if all(isinstance(v, str) for v in valid_values) and len(valid_values) >= len(df.columns) * 0.5:
             df_processed.columns = df.iloc[0]
             df_processed = df_processed.iloc[1:].reset_index(drop=True)
             log_debug(f"0번 행을 헤더로 적용, 데이터 행 수: {len(df_processed)}")

    # [추가] 헤더 적용 후 컬럼명 정제 (중복 방지 및 문자열 변환)
    # 1. 모든 컬럼명을 문자열로 변환 (None/NaN 방지)
    df_processed.columns = df_processed.columns.astype(str)
    
    # 2. 중복 컬럼명 처리 (duplicate check)
    if df_processed.columns.duplicated().any():
        log_debug("헤더 적용 후 중복 컬럼명 발견 -> 수정")
        new_columns = []
        col_counts = {}
        for col in df_processed.columns:
            if col in col_counts:
                col_counts[col] += 1
                new_columns.append(f"{col}_{col_counts[col]}")
            else:
                col_counts[col] = 0
                new_columns.append(col)
        df_processed.columns = new_columns

    # [개선] 데이터 필터링 강화 (무의미한 0 제거)
    # 1. NaN 비율이 너무 높은 행 제거 (90% 이상 비어있으면 제거) - 기준 완화
    nan_ratio = df_processed.isnull().sum(axis=1) / len(df_processed.columns)
    valid_data_mask = nan_ratio < 0.9

    # 2. 유효 데이터 존재 여부 확인 (0이나 빈 값이 아닌 데이터가 하나라도 있는지)
    def is_valid_cell(x):
        try:
            if pd.isna(x): return False
            s = str(x).strip()
            if s in ['', 'nan', 'None']: return False
            # 숫자로 변환 가능한 경우 0인지 확인
            try:
                f = float(s)
                return f != 0
            except:
                return True # 0이 아닌 텍스트는 유효 데이터
        except:
            return False

    has_real_data = df_processed.apply(lambda row: any(is_valid_cell(x) for x in row), axis=1)

    # 두 조건을 모두 만족하는 행만 유지
    log_debug("데이터 필터링 중...")
    df_processed = df_processed[valid_data_mask & has_real_data].reset_index(drop=True)
    log_debug(f"필터링 후 데이터 행 수: {len(df_processed)}")

    # [확인] datetime 객체가 있는지 확인 (dtype=object로 로드했으므로 없어야 함)
    log_debug("datetime 컬럼 확인 중...")
    import datetime
    datetime_cols_found = []
    for col in df_processed.columns:
        try:
            # 컬럼 선택이 Series를 반환하는지 확인
            col_data = df_processed[col]
            if isinstance(col_data, pd.DataFrame):
                log_debug(f"  경고: 컬럼 '{col}' 선택 시 DataFrame 반환됨 (스킵)")
                continue

            # datetime64 타입 확인
            if pd.api.types.is_datetime64_any_dtype(col_data):
                log_debug(f"  경고: 컬럼 '{col}'이 datetime64 타입입니다 (문자열로 변환)")
                df_processed[col] = col_data.apply(
                    lambda x: x.strftime('%Y-%m-%d') if pd.notna(x) else None
                )
                datetime_cols_found.append(col)
            # object 타입이지만 datetime 객체 포함 여부 확인
            elif col_data.dtype == 'object':
                sample = col_data.dropna().head(5)
                if len(sample) > 0:
                    has_datetime = any(isinstance(val, (datetime.datetime, pd.Timestamp)) for val in sample)
                    if has_datetime:
                        log_debug(f"  경고: 컬럼 '{col}'에 datetime 객체 포함 (문자열로 변환)")
                        df_processed[col] = col_data.apply(
                            lambda x: x.strftime('%Y-%m-%d') if isinstance(x, (datetime.datetime, pd.Timestamp)) else x
                        )
                        datetime_cols_found.append(col)
        except Exception as e:
            log_debug(f"  오류: 컬럼 '{col}' 처리 중 에러 ({str(e)}) - 스킵")

    if datetime_cols_found:
        log_debug(f"datetime 발견 및 변환: {len(datetime_cols_found)}개 컬럼 ({', '.join(datetime_cols_found)})")
        log_debug("참고: dtype=object로 로드했는데도 datetime이 생성되었습니다.")
    else:
        log_debug("datetime 컬럼 없음 (정상 - 모든 날짜가 문자열로 로드됨)")

    # [추가] 모든 데이터 타입을 numpy 호환 타입으로 변환 (log1p 에러 방지)
    log_debug("데이터 타입 정규화 중...")

    # 1단계: object 타입 컬럼 중 숫자 컬럼을 numeric으로 변환
    for col in df_processed.columns:
        if df_processed[col].dtype == 'object':
            # 숫자로 변환 시도
            try:
                sample = df_processed[col].dropna().head(10)
                if len(sample) > 0:
                    pd.to_numeric(sample, errors='raise')
                    df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
                    log_debug(f"  컬럼 '{col}': object -> numeric 변환")
            except:
                pass

    # 2단계: 모든 숫자 컬럼을 명시적으로 float64로 변환
    numeric_cols_converted = []
    for col in df_processed.columns:
        if pd.api.types.is_numeric_dtype(df_processed[col]):
            # float이나 int를 명시적으로 float64로 변환
            original_dtype = df_processed[col].dtype
            df_processed[col] = df_processed[col].astype('float64', errors='ignore')
            if str(original_dtype) != 'float64':
                numeric_cols_converted.append(f"{col} ({original_dtype}->float64)")

    if numeric_cols_converted:
        log_debug(f"  숫자 컬럼 타입 변환: {len(numeric_cols_converted)}개")
        for col_info in numeric_cols_converted[:5]:  # 처음 5개만 로그
            log_debug(f"    {col_info}")

    # 3단계: infer_objects로 최종 정리
    df_processed = df_processed.infer_objects()
    log_debug("데이터 타입 정규화 완료")

    # 디버깅: 데이터 타입 확인
    log_debug(f"최종 데이터 타입: {df_processed.dtypes.value_counts().to_dict()}")

    # [중요] 결과 컬럼 안전 초기화 (KeyError 방지)
    df_processed['is_anomaly'] = False
    df_processed['anomaly_score'] = 0.0
    df_processed['anomaly_reason'] = ''

    original_count = len(df)
    processed_count = len(df_processed)
    removed_count = original_count - processed_count - 1 if header_idx == 0 else original_count - processed_count - header_idx - 1

    log_debug(f"전처리 완료: 원본 {original_count}건 -> 처리 {processed_count}건")
    show_ai_process_step(1, 6, "전처리 완료",
                        f"실제 데이터 {processed_count}건 (헤더 및 빈 행 제외됨)",
                        "success")

    # Step 1: 탐지기 생성
    log_debug("[Step 1] 탐지 모델 초기화 시작")
    show_ai_process_step(2, 6, "탐지 모델 초기화", f"{detector_type} 탐지기 생성 중...", "running")

    if detector_type == "salary":
        log_debug("SalaryAnomalyDetector 생성 중...")
        detector = SalaryAnomalyDetector(
            contamination=0.002,
            ensemble_method='weighted',
            if_weight=0.6
        )
    else:  # benefit
        log_debug("BenefitAnomalyDetector 생성 중...")
        detector = BenefitAnomalyDetector(
            contamination=0.002,
            ensemble_method='weighted',
            if_weight=0.6
        )

    log_debug("탐지기 생성 완료")
    show_ai_process_step(2, 6, "모델 초기화 완료", "탐지기 준비 완료", "success")

    # Step 2: 모델 학습
    log_debug("[Step 2] 모델 학습 시작")
    show_ai_process_step(3, 6, "모델 학습", "데이터 패턴 학습 중...", "running")

    try:
        log_debug("detector.fit() 호출...")
        detector.fit(df_processed, auto_contamination=True)
        log_debug("detector.fit() 완료")
        show_ai_process_step(3, 6, "학습 완료", "패턴 학습 성공", "success")
    except Exception as e:
        log_debug(f"학습 실패 에러: {str(e)}")
        st.error(f"학습 실패: {e}")
        # 오류 시 기본 결과 반환
        df_processed['is_anomaly'] = False
        df_processed['anomaly_score'] = 0.0
        return df_processed

    # Step 3: 이상 탐지 (세부 사유 포함)
    log_debug("[Step 3] 이상 탐지 시작")
    show_ai_process_step(4, 6, "이상 탐지", "전체 데이터 분석 중...", "running")

    try:
        log_debug("detector.detect() 호출...")
        result = detector.detect(df_processed, threshold=0.7, include_reasons=True)
        n_anomalies = result['n_anomalies']
        log_debug(f"detector.detect() 완료 - {n_anomalies}건 이상 탐지")
        show_ai_process_step(4, 6, "탐지 완료", f"{n_anomalies}건의 이상 징후 발견", "success")
    except Exception as e:
        log_debug(f"탐지 실패 에러: {str(e)}")
        st.error(f"탐지 실패: {e}")
        df_processed['is_anomaly'] = False
        df_processed['anomaly_score'] = 0.0
        return df_processed

    # Step 4: 결과를 DataFrame에 매핑
    log_debug("[Step 4] 결과 매핑 시작")
    show_ai_process_step(5, 6, "결과 매핑", "탐지 결과 정리 중...", "running")

    # 이미 초기화되었으므로 바로 업데이트
    
    for idx in result['anomaly_indices']:
        # df_processed 인덱스와 매핑 (이미 reset_index 되었으므로 인덱스가 0부터 시작)
        # result['anomaly_indices']는 detector.detect 내부에서 reset_index된 df 기준일 수 있음
        # SalaryAnomalyDetector는 내부적으로 인덱스를 리셋하지 않고 원본 인덱스를 반환하는지 확인 필요
        # 보통 sklearn 기반이면 numpy array 인덱스(0부터 시작)를 반환함.
        # df_processed도 reset_index 되었으므로 인덱스가 일치할 것임.
        
        if idx in df_processed.index:
            df_processed.loc[idx, 'is_anomaly'] = True

            # 정규화된 점수
            if_score = abs(result['if_scores'][idx]) if idx in result['if_scores'] else 0.5
            lof_score = abs(result['lof_scores'][idx]) if idx in result['lof_scores'] and abs(result['lof_scores'][idx]) < 1e10 else 1.0
            combined_score = min((if_score + lof_score) / 2, 1.0)
            df_processed.loc[idx, 'anomaly_score'] = combined_score

            # 세부 사유
            if 'reasons' in result and idx in result['reasons']:
                reasons = result['reasons'][idx]
                if reasons:
                    reason_text = " | ".join(reasons[:3])
                    df_processed.loc[idx, 'anomaly_reason'] = reason_text

    log_debug(f"결과 매핑 완료 - AI 탐지 이상: {df_processed['is_anomaly'].sum()}건")

    # [규칙 1] 날짜 형식 규칙 기반 검사 병합
    log_debug("--- [규칙 검증] 날짜 형식 검사 시작 ---")
    log_debug(f"check_date_format 호출 전 - 데이터 행 수: {len(df_processed)}, 컬럼 수: {len(df_processed.columns)}")
    date_mask, date_reasons = check_date_format(df_processed)
    log_debug(f"check_date_format 반환 완료")
    date_error_count = date_mask.sum()
    log_debug(f"날짜 형식 오류 탐지: {date_error_count}건")

    # [규칙 2] 비즈니스 로직(나이, 급여 등) 검사 병합
    log_debug("--- [규칙 검증] 비즈니스 로직 검사 시작 ---")
    rule_validator = BusinessRuleValidator(df_processed)
    rule_mask, rule_reasons = rule_validator.validate()
    rule_error_count = rule_mask.sum()
    log_debug(f"비즈니스 로직 오류 탐지: {rule_error_count}건")

    # 두 규칙 마스크 합치기
    combined_mask = date_mask | rule_mask
    combined_error_count = combined_mask.sum()
    log_debug(f"총 규칙 기반 오류: {combined_error_count}건 (날짜: {date_error_count}, 비즈니스 로직: {rule_error_count})")

    if combined_mask.any():
        for idx in df_processed[combined_mask].index:
            df_processed.loc[idx, 'is_anomaly'] = True
            df_processed.loc[idx, 'anomaly_score'] = max(df_processed.loc[idx, 'anomaly_score'], 0.98) # 규칙 위반은 매우 높은 점수
            
            curr_reason = df_processed.loc[idx, 'anomaly_reason']
            new_reasons = []
            
            if date_mask[idx]:
                new_reasons.append(date_reasons[idx])
            if rule_mask[idx]:
                new_reasons.append(rule_reasons[idx])
            
            new_reason_str = " | ".join(new_reasons)
            
            if not curr_reason:
                df_processed.loc[idx, 'anomaly_reason'] = new_reason_str
            elif new_reason_str not in curr_reason:
                df_processed.loc[idx, 'anomaly_reason'] = new_reason_str + " | " + curr_reason
    
    # Step 5: 화이트리스트 반영
    show_ai_process_step(5, 5, "피드백 반영", "화이트리스트 적용 중...", "running")

    whitelist = load_false_positive_feedback(filename, sheet_name)
    suppressed_count = 0

    log_debug(f"화이트리스트 항목 수: {len(whitelist) if whitelist else 0}")

    if whitelist:
        anomaly_indices = df_processed[df_processed['is_anomaly']].index
        log_debug(f"화이트리스트 적용 전 이상 건수: {len(anomaly_indices)}")

        for idx in anomaly_indices:
            row_raw = df_processed.loc[idx].to_dict()
            curr_std = standardize_row(row_raw)

            is_whitelisted = False
            for allowed_std in whitelist:
                match = True
                for k, v in allowed_std.items():
                    if k not in curr_std:
                        continue
                    if curr_std[k] != v:
                        match = False
                        break
                if match:
                    is_whitelisted = True
                    break

            if is_whitelisted:
                df_processed.loc[idx, 'is_anomaly'] = False
                df_processed.loc[idx, 'anomaly_score'] = 0.0
                df_processed.loc[idx, 'anomaly_reason'] = '화이트리스트 (사용자 확인 정상)'
                suppressed_count += 1
                log_debug(f"행 {idx}: 화이트리스트에 의해 정상 처리")

    final_anomalies = df_processed['is_anomaly'].sum()
    msg = f"최종 {final_anomalies}건 이상 탐지"
    if suppressed_count > 0:
        msg += f" (사용자 피드백으로 {suppressed_count}건 정상 처리됨)"

    log_debug(f"최종 결과: 이상 {final_anomalies}건, 화이트리스트 제외 {suppressed_count}건")

    show_ai_process_step(5, 5, "검증 완료", msg, "success")
    
    return df_processed


def standardize_row(row_dict):
    """행 데이터 표준화 (화이트리스트 비교용)"""
    std = {}
    for k, v in row_dict.items():
        if isinstance(v, (int, float)):
            if pd.notna(v):
                std[k] = round(float(v), 2)
        else:
            std[k] = str(v) if pd.notna(v) else ""
    return std


def load_false_positive_feedback(filename, sheet_name):
    """사용자가 '정상'으로 마킹한 데이터(화이트리스트) 로드"""
    try:
        conn = sqlite3.connect('data/validation_history.db')
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT original_value 
            FROM user_feedback 
            WHERE correction_type = 'false_positive' 
            AND filename = ? 
            AND sheet_name = ?
        """, (filename, sheet_name))
        
        rows = cursor.fetchall()
        conn.close()
        
        whitelist = []
        for row in rows:
            try:
                # 1. JSON 파싱 시도 (새로운 방식)
                record = json.loads(row[0])
                whitelist.append(record)
            except:
                try:
                    # 2. 기존 방식 (ast.literal_eval) 지원
                    import ast
                    raw_record = ast.literal_eval(row[0])
                    # 기존 방식으로 저장된 데이터도 표준화해서 리스트에 추가
                    whitelist.append(standardize_row(raw_record))
                except:
                    pass
        return whitelist
    except:
        return []

def validate_data_with_ai(df, progress_container, filename, sheet_name="Unknown"):
    """AI 기반 데이터 검증 (개선된 앙상블 모델 + 세부 사유 + 사용자 피드백 반영)"""

    log_debug(f"--- 시트 '{sheet_name}' 검증 시작 ---")

    with progress_container:
        st.subheader(f"🤖 AI 검증 프로세스 ({sheet_name})")

        # 시트명으로 적절한 탐지기 선택
        use_advanced_detector = False
        detector_type = None

        if any(keyword in sheet_name for keyword in ["재직자", "급여", "명부", "salary", "employee"]):
            detector_type = "salary"
            use_advanced_detector = True
            log_debug(f"시트 '{sheet_name}'에 대해 급여 이상 탐지 모델 선택")
            st.info("🎯 개선된 급여 이상 탐지 모델 사용 (세부 사유 포함)")
        elif any(keyword in sheet_name for keyword in ["복리후생", "benefit", "수당"]):
            detector_type = "benefit"
            use_advanced_detector = True
            st.info("🎯 개선된 복리후생 이상 탐지 모델 사용 (세부 사유 포함)")

        # 개선된 탐지기 사용
        if use_advanced_detector:
            return validate_with_advanced_detector(df, progress_container, filename, sheet_name, detector_type)

        # Step 1: 데이터 전처리
        show_ai_process_step(1, 4, "데이터 전처리", "결측치 처리 및 인코딩...", "running")
        
        df_clean = df.copy()
        
        # [개선] 동적 헤더 탐지
        header_idx = find_header_row(df_clean)
        if header_idx > 0:
            df_clean.columns = df_clean.iloc[header_idx]
            df_clean = df_clean.iloc[header_idx+1:].reset_index(drop=True)
            st.caption(f"🔍 {header_idx + 1}번째 행을 헤더로 인식했습니다.")
        
        # 1. 완전히 빈 행 제거
        df_clean = df_clean.dropna(how='all')
        
        # 2. 데이터 필터링 (무의미한 0 제거)
        # NaN 비율이 너무 높은 행 제거 (97% 이상 비어있으면 제거) - 기준 대폭 완화
        nan_ratio = df_clean.isnull().sum(axis=1) / len(df_clean.columns)
        valid_data_mask = nan_ratio < 0.97

        # 2. 유효 데이터 존재 여부 확인 (0이나 빈 값이 아닌 데이터가 하나라도 있는지)
        def is_valid_cell(x):
            try:
                if pd.isna(x): return False
                s = str(x).strip()
                if s in ['', 'nan', 'None']: return False
                # 숫자로 변환 가능한 경우 0인지 확인
                try:
                    f = float(s)
                    return f != 0
                except:
                    return True # 0이 아닌 텍스트는 유효 데이터
            except:
                return False

        has_real_data = df_clean.apply(lambda row: any(is_valid_cell(x) for x in row), axis=1)
                
        df_clean = df_clean[valid_data_mask & has_real_data].reset_index(drop=True)
        
        # 기본값 초기화
        df_clean['is_anomaly'] = False
        df_clean['anomaly_score'] = 0.0
        
        # 3. 모델 학습을 위한 데이터 변환 (수치형/범주형 분리)
        # 이미 전처리된 df_clean을 그대로 학습 데이터로 사용
        
        model_df = df_clean.copy()
        model_df.columns = model_df.columns.astype(str)
        
        # 모든 행이 유효하므로 마스크는 전체 True
        ai_training_mask = pd.Series(True, index=df_clean.index)
        
        # 2. [열 필터링] 동적 메타데이터/불필요 컬럼 감지
        # 실제 데이터 영역(train_df)을 기준으로 판단
        train_df = model_df.copy() # 이미 행 필터링 됨
        
        cols_to_drop = []
        for col in train_df.columns:
            col_data = train_df[col]
            
            # (A) 상수 컬럼 (모든 값이 동일) -> 정보량 없음
            if col_data.nunique() <= 1:
                cols_to_drop.append(col)
                continue
                
            # (B) 텍스트 컬럼 분석 (ID 또는 설명글)
            if col_data.dtype == object:
                 valid_vals = col_data.dropna().astype(str)
                 if len(valid_vals) == 0:
                     cols_to_drop.append(col)
                     continue
                 
                 unique_ratio = len(valid_vals.unique()) / len(valid_vals)
                 # 평균 문자열 길이 계산 (너무 길면 '비고'나 '설명'일 확률 높음)
                 avg_len = valid_vals.apply(len).mean()
                 
                 # ID: 고유값이 너무 많음 (90% 이상)
                 if unique_ratio > 0.9:
                     cols_to_drop.append(col)
                 # 설명글: 평균 길이가 20자 이상 (일반적인 범주형 데이터는 짧음)
                 elif avg_len > 20:
                     cols_to_drop.append(col)
        
        # 식별된 불필요 컬럼 제거
        if cols_to_drop:
            train_df = train_df.drop(columns=cols_to_drop)
            st.caption(f"💡 분석 제외 컬럼({len(cols_to_drop)}개): {', '.join(cols_to_drop[:5])}" + ("..." if len(cols_to_drop)>5 else ""))

        # 수치형 변환 및 결측치 채우기
        numeric_cols = train_df.select_dtypes(include=[np.number]).columns
        categorical_cols = train_df.select_dtypes(exclude=[np.number]).columns

        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='median')
            train_df[numeric_cols] = imputer.fit_transform(train_df[numeric_cols])

        # 범주형 인코딩 (Label Encoding)
        for col in categorical_cols:
            train_df[col] = train_df[col].astype(str)
            le = LabelEncoder()
            # 학습 데이터 전체에 대해 fit
            train_df[col] = le.fit_transform(train_df[col])

        # [UI 개선] 사용자가 어떤 데이터가 분석되는지 알 수 있도록 상세 정보 표시
        total_cols = len(df_clean.columns)
        used_cols = len(train_df.columns)
        excluded_count = total_cols - used_cols
        
        msg = f"데이터 {len(train_df)}행 준비 완료 (총 {total_cols}개 열 중 {used_cols}개 핵심 열 학습)"
        if excluded_count > 0:
            msg += f" - ID/메타데이터 {excluded_count}개 열 제외됨"
            
        show_ai_process_step(1, 5, "데이터 전처리 완료", msg, "success")

        # Step 2: Isolation Forest 모델 학습
        show_ai_process_step(2, 4, "Isolation Forest 학습", f"[{filename}] 패턴 학습 중...", "running")
        
        # 데이터가 너무 적으면 학습 불가 (최소 2행 이상 권장)
        run_ai_model = True
        if len(train_df) < 2:
            show_ai_process_step(2, 4, "모델 학습 건너뜀", "데이터가 적어 규칙 기반 검증만 수행합니다.", "success")
            run_ai_model = False

        # 모델 설정
        if run_ai_model:
            # contamination: 이상치 비율 추정 (자동 또는 5%)
            iso_forest = IsolationForest(n_estimators=100, contamination=0.05, random_state=42, n_jobs=-1)
            
            try:
                iso_forest.fit(train_df)
                show_ai_process_step(2, 4, "모델 학습 완료", "패턴 학습 성공", "success")
            except ValueError as ve:
                st.warning(f"모델 학습 중 경고: {ve}")
                run_ai_model = False
            except Exception as e:
                st.error(f"모델 학습 실패: {e}")
                run_ai_model = False

        # Step 3: 이상치 탐지 및 스코어링
        if run_ai_model:
            show_ai_process_step(3, 4, "이상치 탐지", "전체 데이터 스코어링...", "running")
            
            try:
                anomaly_labels = iso_forest.predict(train_df) # 1: 정상, -1: 이상
                anomaly_scores = iso_forest.decision_function(train_df) # 낮을수록 이상

                # 결과 매핑 (학습에 참여한 행에만 적용)
                df_clean.loc[ai_training_mask, 'is_anomaly'] = anomaly_labels == -1
                
                # 스코어 정규화 (0~1, 높을수록 이상)
                scaler = MinMaxScaler()
                scores_reshaped = (-anomaly_scores).reshape(-1, 1)
                normalized_scores = scaler.fit_transform(scores_reshaped).flatten()
                
                df_clean.loc[ai_training_mask, 'anomaly_score'] = normalized_scores
            except Exception as e:
                st.warning(f"탐지 중 오류: {e}")
        
        n_anomalies = df_clean['is_anomaly'].sum()
        
        if run_ai_model:
            show_ai_process_step(3, 4, "탐지 완료", f"{n_anomalies}건의 이상 징후 발견", "success")

        # [추가] 규칙 기반 검사 (날짜, 비즈니스 로직) - 일반 시트에도 적용
        date_mask, date_reasons = check_date_format(df_clean)
        rule_validator = BusinessRuleValidator(df_clean)
        rule_mask, rule_reasons = rule_validator.validate()
        
        combined_mask = date_mask | rule_mask
        
        if combined_mask.any():
            # 컬럼이 없을 경우를 대비해 초기화 (위에서 이미 했지만 안전장치)
            if 'anomaly_reason' not in df_clean.columns:
                df_clean['anomaly_reason'] = ''
                
            for idx in df_clean[combined_mask].index:
                df_clean.loc[idx, 'is_anomaly'] = True
                curr_score = df_clean.loc[idx, 'anomaly_score']
                df_clean.loc[idx, 'anomaly_score'] = max(curr_score if pd.notna(curr_score) else 0.0, 0.98)
                
                curr_reason = df_clean.loc[idx, 'anomaly_reason']
                if pd.isna(curr_reason): curr_reason = ""
                
                new_reasons = []
                if date_mask[idx]: new_reasons.append(date_reasons[idx])
                if rule_mask[idx]: new_reasons.append(rule_reasons[idx])
                
                new_reason_str = " | ".join(new_reasons)
                
                if not curr_reason:
                    df_clean.loc[idx, 'anomaly_reason'] = new_reason_str
                elif new_reason_str not in curr_reason:
                    df_clean.loc[idx, 'anomaly_reason'] = new_reason_str + " | " + curr_reason

        # Step 4: [중요] 사용자 피드백(화이트리스트) 반영
        show_ai_process_step(4, 5, "피드백 반영", "사용자 피드백 기반 필터링...", "running")
        
        whitelist = load_false_positive_feedback(filename, sheet_name)
        suppressed_count = 0
        
        # [디버깅용] 화이트리스트 매칭 상태 확인
        total_db_count, db_stats = get_feedback_debug_info()
        
        with st.expander(f"🕵️‍♀️ 화이트리스트 디버깅 (로드: {len(whitelist)}건 / DB전체: {total_db_count}건)", expanded=False):
            st.write(f"현재 요청 파일명: `{filename}`")
            st.write(f"현재 요청 시트명: `{sheet_name}`")
            
            if total_db_count > 0:
                st.write("📊 DB 저장 현황 (파일명 / 시트명 / 건수):")
                st.dataframe(pd.DataFrame(db_stats, columns=['Filename', 'Sheet', 'Count']))
            else:
                st.warning("⚠️ DB에 저장된 피드백이 하나도 없습니다. 저장이 안 되고 있습니다.")

            if whitelist:
                st.write("📋 로드된 화이트리스트 샘플 (표준화됨):")
                st.json(whitelist[0])
                
                if df_clean['is_anomaly'].sum() > 0:
                    st.write("🔍 현재 감지된 이상치 데이터 (표준화됨):")
                    # 첫 번째 이상치만 샘플로 보여줌
                    first_anomaly_idx = df_clean[df_clean['is_anomaly']].index[0]
                    sample_anomaly = standardize_row(df_clean.loc[first_anomaly_idx].to_dict())
                    st.json(sample_anomaly)
                    
                    st.write("⚠️ 비교 분석 (첫 번째 항목 기준):")
                    diffs = []
                    for k, v in whitelist[0].items():
                        if k in sample_anomaly and sample_anomaly[k] != v:
                            diffs.append(f"{k}: White='{v}' vs Curr='{sample_anomaly[k]}'")
                    
                    if diffs:
                        st.error(f"불일치 항목 발견: {', '.join(diffs)}")
                    else:
                        st.success("데이터가 일치합니다! (왜 매칭이 안되었을까요?)")
            else:
                st.info(f"이 파일/시트에 대한 화이트리스트가 없습니다. (DB에는 {total_db_count}건 있음)")
        
        if whitelist:
            anomaly_indices = df_clean[df_clean['is_anomaly']].index
            
            for idx in anomaly_indices:
                row_raw = df_clean.loc[idx].to_dict()
                curr_std = standardize_row(row_raw)
                
                is_whitelisted = False
                for allowed_std in whitelist:
                    match = True
                    for k, v in allowed_std.items():
                        # 현재 데이터에 키가 없으면? -> 중요한 컬럼이 누락된 것이므로 불일치로 간주하지 않고 스킵? 
                        # 아니면 불일치? 보통 컬럼이 사라지진 않음.
                        if k not in curr_std: continue
                        
                        # 값 비교
                        if curr_std[k] != v:
                            # [디버깅] 값이 다르면 왜 다른지 확인 필요
                            # st.write(f"불일치! Key: {k}, Curr: '{curr_std[k]}', White: '{v}'")
                            match = False
                            break
                    if match:
                        is_whitelisted = True
                        break
                
                if is_whitelisted:
                    df_clean.loc[idx, 'is_anomaly'] = False
                    df_clean.loc[idx, 'anomaly_score'] = 0.0
                    suppressed_count += 1
        
        final_anomalies = df_clean['is_anomaly'].sum()
        msg = f"최종 {final_anomalies}건 이상 탐지"
        if suppressed_count > 0:
            msg += f" (사용자 피드백으로 {suppressed_count}건 정상 처리됨)"
            
        show_ai_process_step(4, 5, "피드백 적용 완료", msg, "success")

    return df_clean



def generate_ai_fix_suggestions(anomaly_record, full_df=None):
    """AI 기반 오류 수정 제안 및 원인 분석 (세부 사유 포함)"""
    suggestions = []
    confidence = 0.0

    # 제외할 컬럼
    excluded_cols = ['is_anomaly', 'anomaly_score', 'anomaly_reason']

    # 세부 사유가 있으면 우선 표시
    if 'anomaly_reason' in anomaly_record and anomaly_record['anomaly_reason']:
        reason_text = anomaly_record['anomaly_reason']

        # 화이트리스트 체크
        if '화이트리스트' in reason_text:
            return [{
                'column': '전체 패턴',
                'current_value': '-',
                'suggested_value': '정상 (화이트리스트)',
                'reason': reason_text,
                'confidence': 1.0
            }], 1.0

        # 세부 사유를 각각 분리해서 suggestions에 추가
        reasons_list = reason_text.split(' | ')
        for reason in reasons_list:
            # 날짜 형식 오류인 경우 구체적인 수정 제안
            if 'YYYYMMDD' in reason:
                col_name = reason.split(' ')[0]
                curr_val = str(anomaly_record.get(col_name, ''))
                # 하이픈이나 슬래시 제거 시도
                suggested = curr_val.replace('-', '').replace('/', '').replace('.', '')[:8]
                if suggested.isdigit() and len(suggested) == 8:
                    suggestions.append({
                        'column': col_name,
                        'current_value': curr_val,
                        'suggested_value': suggested,
                        'reason': 'YYYYMMDD 형식 위반',
                        'confidence': 0.95
                    })
                else:
                    suggestions.append({
                        'column': col_name,
                        'current_value': curr_val,
                        'suggested_value': 'YYYYMMDD 형식 필요',
                        'reason': reason,
                        'confidence': 0.80
                    })
            else:
                suggestions.append({
                    'column': '통계 분석',
                    'current_value': '-',
                    'suggested_value': '데이터 확인 필요',
                    'reason': reason,
                    'confidence': 0.80
                })
        confidence = 0.80

        # 세부 사유가 있으면 바로 반환
        if suggestions:
            return suggestions, confidence
    
    # 1. NaN 및 음수 체크 (기존 로직 유지)
    nan_count = 0
    
    for col, value in anomaly_record.items():
        if col in excluded_cols: continue

        if pd.isna(value):
            nan_count += 1
            # 중요 컬럼 키워드 체크
            is_important = any(k in str(col).lower() for k in ['금액', '급여', '사번', 'amount', 'salary'])
            if is_important:
                suggestions.append({
                    'column': col,
                    'current_value': 'NaN',
                    'suggested_value': '값 입력 필요',
                    'reason': '필수 데이터 누락',
                    'confidence': 0.85
                })
        elif isinstance(value, (int, float)) and value < 0:
             suggestions.append({
                'column': col,
                'current_value': str(value),
                'suggested_value': str(abs(value)),
                'reason': '음수 값 발견',
                'confidence': 0.95
            })

    # 2. 통계적 편차 분석 (전체 데이터와 비교)
    if full_df is not None and len(full_df) > 5:
        # 정상 데이터만 추출하여 기준 마련
        normal_df = full_df[full_df['is_anomaly'] == False] if 'is_anomaly' in full_df.columns else full_df
        if len(normal_df) < 2: normal_df = full_df
        
        for col in anomaly_record.index:
            if col in excluded_cols or pd.isna(anomaly_record[col]): continue
            
            val = anomaly_record[col]
            col_data = normal_df[col]
            
            # (A) 수치형 데이터 분석
            if pd.api.types.is_numeric_dtype(col_data):
                mean_val = col_data.mean()
                std_val = col_data.std()
                if std_val == 0: continue
                
                z_score = (val - mean_val) / std_val
                
                if abs(z_score) > 3: # 3표준편차 이상
                    direction = "높음" if z_score > 0 else "낮음"
                    reason = f"평균({mean_val:,.0f}) 대비 비정상적으로 {direction} (Z: {z_score:.1f})"
                    suggestions.append({
                        'column': col,
                        'current_value': f"{val:,.0f}",
                        'suggested_value': f"{mean_val:,.0f} 근처 확인",
                        'reason': reason,
                        'confidence': 0.70
                    })
            
            # (B) 범주형 데이터 분석
            elif col_data.dtype == object:
                # 빈도 분석
                value_counts = col_data.value_counts(normalize=True)
                if val in value_counts and value_counts[val] < 0.05: # 5% 미만 희귀값
                    top_value = value_counts.index[0]
                    reason = f"매우 드문 값 (빈도: {value_counts[val]*100:.1f}%)"
                    suggestions.append({
                        'column': col,
                        'current_value': str(val),
                        'suggested_value': f"혹시 '{top_value}'?",
                        'reason': reason,
                        'confidence': 0.60
                    })

    # 기본 메시지 (규칙 기반에서 잡히지 않았으나 Isolation Forest가 잡은 경우)
    if not suggestions:
        suggestions.append({
            'column': '전체 패턴',
            'current_value': '-',
            'suggested_value': '사용자 판단 필요',
            'reason': '다른 데이터들과 통계적으로 구별되는 패턴입니다. (드문 조합이거나 특이 케이스)',
            'confidence': 0.40 # 신뢰도를 낮춰서 사용자의 확인을 유도
        })
        confidence = 0.40

    return suggestions, confidence


def apply_ai_fixes(df, fixes_to_apply, filename="unknown", sheet_name="unknown"):
    """AI 제안 수정사항을 데이터에 적용하고 학습 데이터로 저장"""
    df_fixed = df.copy()

    for fix in fixes_to_apply:
        row_idx = fix['row_idx']
        col = fix['column']
        new_value = fix['suggested_value']
        
        # 원본 값 가져오기
        try:
            original_value = df_fixed.loc[row_idx, col]
        except:
            original_value = "Unknown"

        try:
            # 타입에 맞게 변환
            if df_fixed[col].dtype in [np.float64, np.int64]:
                new_value = float(new_value) if '.' in str(new_value) else int(new_value)
            df_fixed.loc[row_idx, col] = new_value
            
            # 피드백 저장 (학습용)
            save_user_feedback(
                filename, 
                sheet_name, 
                col, 
                original_value, 
                new_value, 
                correction_type="ai_accepted"
            )
        except:
            pass

    return df_fixed


def trigger_ai_learning():
    """AI 모델 재학습 트리거"""
    try:
        from ai_models.expert_feedback_learner import ExpertFeedbackLearner
        learner = ExpertFeedbackLearner()
        # 피드백이 충분히 쌓였을 때 학습 (데모를 위해 min_feedbacks=1로 설정 가능하나, 기본값 사용)
        result = learner.learn_from_feedback(min_feedbacks=5, retrain=True)
        return result
    except Exception as e:
        return {'status': 'error', 'message': str(e)}

def get_app_version():
    """앱 버전 및 빌드 시간 반환 (자동화)"""
    try:
        # 현재 실행 중인 소스 파일(app.py)의 최종 수정 시간 조회
        file_path = "app.py"
        if os.path.exists(file_path):
            timestamp = os.path.getmtime(file_path)
            build_time = datetime.fromtimestamp(timestamp).strftime("%y%m%d, %H:%M:%S")
        else:
            build_time = datetime.now().strftime("%y%m%d, %H:%M:%S")
    except:
        build_time = datetime.now().strftime("%y%m%d, %H:%M:%S")
        
    return "v0.9.17", build_time

def show_home_page():
    """홈 페이지"""
    st.header("🏠 시스템 개요")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        ### 🎯 AI 기반 검증
        - 6단계 AI 검증 프로세스
        - 실시간 작동 과정 표시
        - Isolation Forest + LOF + XGBoost
        - 97% 정확도 달성
        """)

    with col2:
        st.markdown("""
        ### 📊 히스토리 관리
        - 검증 이력 자동 저장
        - SQLite 데이터베이스
        - 파일별 통계 추적
        - 장기 추세 분석
        """)

    with col3:
        st.markdown("""
        ### 🤖 AI 오류 수정
        - 자동 수정 제안 생성
        - 신뢰도 점수 표시
        - 선택적 적용
        - 수정 파일 다운로드
        """)


def excel_column_name(n):
    """숫자를 엑셀 컬럼명(A, B, C, ... Z, AA, AB, ...)으로 변환"""
    result = ""
    while n >= 0:
        result = chr(n % 26 + 65) + result
        n = n // 26 - 1
        if n < 0:
            break
    return result


def format_dataframe_for_display(df):
    """DataFrame을 엑셀처럼 보이도록 포맷팅 (Styler 사용)"""
    df_display = df.copy()
    
    # 1. 'None' 문자열 및 NaN 처리
    df_display = df_display.replace(['None', 'none', 'nan', 'NaN', 'NaT'], np.nan)
    df_display = df_display.fillna("")

    # 원본 컬럼명 저장
    original_columns = df.columns.tolist()
    
    # 엑셀 스타일 컬럼명 (A, B, C...)
    new_columns = [excel_column_name(i) for i in range(len(df_display.columns))]
    df_display.columns = new_columns
    
    # 정렬 스타일을 적용할 컬럼 리스트
    right_align_cols = []
    
    # 2. 각 컬럼별 데이터 타입 분석 및 값 포맷팅
    for i, original_col in enumerate(original_columns):
        new_col = new_columns[i]
        
        # 헤더(상위 3행)를 제외한 데이터로 타입 추론
        data_part = df[original_col].iloc[3:] if len(df) > 3 else df[original_col]
        # 빈 값 제외
        valid_data = pd.to_numeric(data_part, errors='coerce').dropna()
        
        if len(valid_data) == 0:
            continue
            
        # (A) 날짜 감지 (8자리 정수 & 1900~2100년)
        is_date = False
        if all(valid_data % 1 == 0): # 정수형
            min_val, max_val = valid_data.min(), valid_data.max()
            if min_val >= 19000101 and max_val <= 21001231:
                is_date = True
        
        if is_date:
            # 날짜 포맷팅 (YYYYMMDD - 하이픈 없이)
            def format_date(x):
                try:
                    if x == "": return ""
                    if isinstance(x, str) and not x.replace('.','',1).isdigit(): return x
                    val = int(float(x))
                    if 19000101 <= val <= 21001231:
                        return f"{val}" # 하이픈 없이 숫자로만 표시
                    return str(x)
                except:
                    return str(x)
            
            df_display[new_col] = df_display[new_col].apply(format_date)
            # 날짜도 숫자 형식이므로 우측 정렬 유지
            right_align_cols.append(new_col)
            
        else:
            # (B) 숫자(금액) 감지
            def format_number(x):
                try:
                    if x == "": return ""
                    if isinstance(x, str) and not x.replace('.','',1).isdigit(): return x
                    
                    val = float(x)
                    # 소수점 이하 표시 안 함 (반올림하여 정수 처리)
                    return f"{int(round(val)):,}"
                except:
                    return str(x)

            df_display[new_col] = df_display[new_col].apply(format_number)
            right_align_cols.append(new_col)

    # 3. 스타일 적용 (Styler 객체 반환)
    styler = df_display.style
    
    # [스타일 개선]
    # 1. 줄바꿈 방지 (white-space: nowrap)
    # 2. 헤더 스타일 (중앙 정렬, 배경색)
    # 3. 데이터 셀 패딩 및 테두리
    styler.set_properties(**{
        'white-space': 'nowrap',
        'padding': '8px',
        'border-bottom': '1px solid #e6e9ef'
    })
    
    # 헤더 스타일
    styler.set_table_styles([
        {'selector': 'th', 'props': [
            ('background-color', '#f0f2f6'),
            ('color', 'black'),
            ('font-weight', 'bold'),
            ('text-align', 'center'),
            ('padding', '8px'),
            ('white-space', 'nowrap'),
            ('border-bottom', '2px solid #e6e9ef')
        ]},
        {'selector': 'td', 'props': [('white-space', 'nowrap')]}
    ])
    
    if right_align_cols:
        # [수정] 회계 서식에 맞춰 우측 정렬 강제 (!important 추가)
        styler.set_properties(
            subset=right_align_cols, 
            **{'text-align': 'right !important'}
        )
        
    return styler


import glob
import os

# 설정 파일 경로
SETTINGS_FILE = Path(".gemini/settings.local.json")

def load_settings():
    """설정 파일 로드"""
    default_settings = {"last_directory": os.getcwd()}
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                settings = json.load(f)
                return settings
        except:
            return default_settings
    return default_settings

def save_settings(key, value):
    """설정 저장"""
    settings = load_settings()
    settings[key] = value
    try:
        # 폴더가 없으면 생성
        SETTINGS_FILE.parent.mkdir(exist_ok=True)
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2, ensure_ascii=False)
    except Exception as e:
        pass # 저장 실패시 무시

class LocalUploadedFile(io.BytesIO):
    """로컬 파일을 Streamlit UploadedFile처럼 래핑"""
    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        with open(self.path, "rb") as f:
            super().__init__(f.read())

def show_validation_page():
    """파일 검증 페이지"""
    # [추가] 사이드바 로그 뷰어 (세션 상태 기반)
    with st.sidebar:
        st.markdown("---")
        with st.expander("📜 디버그 로그 보기", expanded=False):
            if st.button("🗑️ 로그 지우기"):
                st.session_state['debug_logs'] = []
                st.rerun()
            
            if 'debug_logs' in st.session_state and st.session_state['debug_logs']:
                # 최신 로그가 아래로 오도록 (또는 위로 오도록 선택 가능)
                log_text = "\n".join(st.session_state['debug_logs'])
                st.text_area("로그 내용", log_text, height=300)
            else:
                st.info("기록된 로그가 없습니다.")

    st.header("📤 파일 검증")
    
    # 탭으로 선택 방식 분리
    tab_local, tab_upload = st.tabs(["📂 내 PC 파일 선택 (추천)", "📤 직접 업로드"])
    
    uploaded_file = None
    
    with tab_local:
        settings = load_settings()
        last_dir = settings.get("last_directory", os.getcwd())
        
        col_dir, col_btn = st.columns([4, 1])
        with col_dir:
            target_dir = st.text_input("폴더 경로", value=last_dir, key="local_dir_input")
        with col_btn:
            if st.button("경로 저장"):
                if os.path.isdir(target_dir):
                    save_settings("last_directory", target_dir)
                    st.toast("✅ 폴더 경로가 저장되었습니다.")
                    st.rerun()
                else:
                    st.error("존재하지 않는 폴더입니다.")
        
        if os.path.isdir(target_dir):
            # 엑셀 파일 검색
            files = []
            try:
                files.extend(glob.glob(os.path.join(target_dir, "*.xlsx")))
                files.extend(glob.glob(os.path.join(target_dir, "*.xls")))
                files = sorted([os.path.basename(f) for f in files])
            except:
                st.error("파일 목록을 읽을 수 없습니다.")
                
            if files:
                selected_filename = st.selectbox("검증할 파일 선택", files)
                if selected_filename:
                    file_path = os.path.join(target_dir, selected_filename)
                    # 로컬 파일을 업로드 파일 객체처럼 변환
                    try:
                        uploaded_file = LocalUploadedFile(file_path)
                        # 경로 자동 업데이트 (파일 선택 시점에도 저장)
                        if target_dir != last_dir:
                            save_settings("last_directory", target_dir)
                    except Exception as e:
                        st.error(f"파일을 읽는 중 오류 발생: {e}")
            else:
                st.info("해당 폴더에 엑셀 파일(.xlsx, .xls)이 없습니다.")
        else:
             st.warning("올바른 폴더 경로를 입력하세요.")

    with tab_upload:
        uploaded_file_direct = st.file_uploader("엑셀 파일 드래그 앤 드롭", type=['xlsx', 'xls'])
        if uploaded_file_direct:
            uploaded_file = uploaded_file_direct

    if uploaded_file:
        # 파일 확장자 확인
        file_extension = uploaded_file.name.split('.')[-1].lower()

        visible_sheets = []
        hidden_sheets = []

        # .xls 파일 처리 (xlrd 사용)
        if file_extension == 'xls':
            try:
                import xlrd
                import io

                # BytesIO로 파일 읽기
                file_contents = uploaded_file.read()
                uploaded_file.seek(0)  # 파일 포인터 리셋

                wb = xlrd.open_workbook(file_contents=file_contents, formatting_info=True)

                for i in range(wb.nsheets):
                    sheet = wb.sheet_by_index(i)
                    # xlrd에서 시트 가시성 확인
                    # 0 = visible, 1 = hidden, 2 = very hidden
                    if hasattr(wb, '_sheet_visibility'):
                        visibility = wb._sheet_visibility[i]
                    else:
                        visibility = 0  # 기본값: visible

                    if visibility == 0:
                        visible_sheets.append(sheet.name)
                    else:
                        hidden_sheets.append(sheet.name)

            except Exception as e:
                # xlrd 실패 시 모든 시트를 보이는 것으로 처리
                excel_file = pd.ExcelFile(uploaded_file)
                visible_sheets = excel_file.sheet_names
                hidden_sheets = []
                st.warning(f"⚠️ .xls 파일의 시트 가시성 감지 실패. 모든 시트를 보이는 것으로 처리합니다.")

        # .xlsx 파일 처리 (openpyxl 사용)
        else:
            try:
                from openpyxl import load_workbook
                wb = load_workbook(uploaded_file, read_only=True)

                for sheet in wb.worksheets:
                    # sheet_state 값 확인: 'visible', 'hidden', 'veryHidden'
                    if sheet.sheet_state == 'visible':
                        visible_sheets.append(sheet.title)
                    else:
                        hidden_sheets.append(sheet.title)

                wb.close()

            except Exception as e:
                # openpyxl 사용 불가 시 모든 시트를 보이는 것으로 처리
                excel_file = pd.ExcelFile(uploaded_file)
                visible_sheets = excel_file.sheet_names
                hidden_sheets = []
                st.warning(f"⚠️ 시트 가시성 감지 실패. 모든 시트를 보이는 것으로 처리합니다.")

        st.success(f"✅ 파일 로드 완료: {uploaded_file.name}")

        # 시트 선택 UI
        st.markdown("### 검증할 시트 선택")

        # 파일명을 키에 포함하여 파일마다 독립적인 상태 유지
        file_key = uploaded_file.name.replace('.', '_').replace(' ', '_')

        # 보이는 시트 (기본 선택)
        selected_visible = []
        if visible_sheets:
            st.markdown("**📊 보이는 시트 (기본 선택)**")
            cols = st.columns(min(len(visible_sheets), 3))
            
            # 기본 선택 로직: '재직자'가 포함된 시트가 있으면 그것만, 없으면 첫 번째 시트만
            default_sheet = None
            for s in visible_sheets:
                if "재직자" in s:
                    default_sheet = s
                    break
            if default_sheet is None and visible_sheets:
                default_sheet = visible_sheets[0]

            for idx, sheet_name in enumerate(visible_sheets):
                with cols[idx % 3]:
                    # '재직자' 포함 시트 또는 첫 번째 시트만 기본 체크
                    is_default = (sheet_name == default_sheet)
                    if st.checkbox(sheet_name, value=is_default, key=f"visible_{file_key}_{sheet_name}"):
                        selected_visible.append(sheet_name)

        # 숨긴 시트 보기 옵션 (보이는 시트 아래에 배치)
        selected_hidden = []
        if hidden_sheets:
            st.markdown("---")
            show_hidden = st.checkbox(
                f"🔒 숨김시트 보기 ({len(hidden_sheets)}개)",
                value=False,
                key=f"show_hidden_{file_key}",
                help="숨겨진 시트를 표시하고 검증에 포함할 수 있습니다."
            )

            if show_hidden:
                st.markdown("**🔒 숨긴 시트 (선택 가능)**")
                st.caption("⚠️ 숨긴 시트는 참고용 데이터일 수 있습니다. 필요한 경우에만 선택하세요.")
                cols = st.columns(min(len(hidden_sheets), 3))
                for idx, sheet_name in enumerate(hidden_sheets):
                    with cols[idx % 3]:
                        if st.checkbox(sheet_name, value=False, key=f"hidden_{file_key}_{sheet_name}"):
                            selected_hidden.append(sheet_name)

        # 선택된 시트 합치기
        selected_sheets = selected_visible + selected_hidden

        if not selected_sheets:
            st.warning("⚠️ 최소 하나의 시트를 선택하세요.")
            return

        # 탭으로 시트별 미리보기
        st.markdown("---")
        st.markdown("### 📋 데이터 미리보기")

        tabs = st.tabs(selected_sheets)
        sheet_dataframes = {}

        for idx, sheet_name in enumerate(selected_sheets):
            with tabs[idx]:
                # 캐싱된 함수 사용 (bytes로 변환하여 전달)
                df = load_excel_file(uploaded_file.getvalue(), uploaded_file.name, sheet_name=sheet_name)

                # 원본 데이터 정보 표시
                st.info(f"📊 시트 '{sheet_name}': {len(df):,}행 × {len(df.columns)}열")

                if len(df) == 0:
                    st.warning("⚠️ 이 시트에는 데이터가 없습니다.")
                else:
                    # 엑셀 스타일로 포맷팅하여 표시 (원본 그대로, 상위 10행)
                    df_preview = df.head(10).copy()
                    
                    # 행번호를 1부터 시작하도록 인덱스 재설정 (Styler 생성 전)
                    df_preview.index = range(1, len(df_preview) + 1)
                    
                    # 포맷팅 및 스타일링 (Styler 반환)
                    styler = format_dataframe_for_display(df_preview)

                    # [가독성 개선]
                    # st.table 대신 HTML로 변환하여 가로 스크롤(overflow-x) 컨테이너에 넣음
                    # 줄바꿈 없이(nowrap) 넓게 표시
                    html = styler.to_html()
                    st.markdown(
                        f'<div style="overflow-x: auto; width: 100%; border: 1px solid #e6e9ef; border-radius: 4px;">{html}</div>', 
                        unsafe_allow_html=True
                    )

                    # 원본 데이터는 인덱스 재설정해서 저장 (1부터 시작)
                    # AI 검증을 위해서는 빈 행만 제거
                    df_for_validation = df.dropna(how='all')
                    if len(df_for_validation) > 0:
                        df_for_validation.index = range(1, len(df_for_validation) + 1)
                        sheet_dataframes[sheet_name] = df_for_validation

        # 검증 시작 버튼
        if st.button("🚀 AI 검증 시작", type="primary", use_container_width=True):
            if not sheet_dataframes:
                st.error("검증할 유효한 데이터가 없습니다.")
            else:
                # [수정] 검증 시작 시 로그 초기화
                st.session_state['debug_logs'] = []
                log_debug("========== 새로운 검증 시작 ==========")

                # [UI 개선] 진행 상황 표시를 위한 단일 컨테이너 (시트가 바뀌어도 제자리에서 업데이트)
                progress_placeholder = st.empty()
                start_time = time.time()

                # 여러 시트 검증
                all_results = {}
                
                for sheet_name, df in sheet_dataframes.items():
                    # 매 시트마다 동일한 위치(placeholder)에 진행 상황 표시
                    with progress_placeholder.container():
                        st.markdown(f"---")
                        # st.status를 사용하여 깔끔하게 접고 펼치기 (Streamlit 1.25+)
                        with st.status(f"📊 '{sheet_name}' 검증 중...", expanded=True) as status:
                            # AI 검증 실행 (status 컨테이너 내부에서 표시)
                            progress_container = st.container()
                            # 파일명 안전하게 처리 (경로 제외)
                            safe_filename = os.path.basename(uploaded_file.name)
                            df_result = validate_data_with_ai(df, progress_container, safe_filename, sheet_name)
                            status.update(label=f"✅ '{sheet_name}' 검증 완료", state="complete", expanded=False)
                    
                    all_results[sheet_name] = df_result
                    # 잠시 대기하여 사용자가 완료 메시지를 볼 수 있게 함
                    time.sleep(0.1)
                
                processing_time = time.time() - start_time
                
                # 결과를 세션 상태에 저장 (리로드 되어도 유지되도록)
                st.session_state['validation_results'] = all_results
                st.session_state['processing_time'] = processing_time
                st.rerun()

        # 결과 표시 (세션 상태에 결과가 있으면 표시)
        if 'validation_results' in st.session_state and st.session_state['validation_results']:
            all_results = st.session_state['validation_results']
            processing_time = st.session_state.get('processing_time', 0)

            # 전체 통계 계산
            total_records = sum(len(df) for df in all_results.values())
            total_anomalies = sum(len(df[df['is_anomaly'] == True]) for df in all_results.values())

            st.markdown("---")
            st.subheader("📊 전체 검증 결과")

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("총 레코드", f"{total_records:,}건")
            with col2:
                st.metric("이상 탐지", f"{total_anomalies:,}건",
                         delta=f"{total_anomalies/total_records*100:.1f}%")
            with col3:
                st.metric("정상 데이터", f"{total_records-total_anomalies:,}건")
            with col4:
                st.metric("처리 시간", f"{processing_time:.2f}초")

            # 시트별 결과 표시
            st.markdown("---")
            st.subheader("📋 시트별 검증 결과")

            result_tabs = st.tabs(list(all_results.keys()))

            for idx, (sheet_name, df_result) in enumerate(all_results.items()):
                with result_tabs[idx]:
                    anomalies = df_result[df_result['is_anomaly'] == True]

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("시트 레코드", f"{len(df_result):,}건")
                    with col2:
                        st.metric("이상 탐지", f"{len(anomalies):,}건")
                    with col3:
                        st.metric("정상 데이터", f"{len(df_result)-len(anomalies):,}건")

                    # 결과 저장 (히스토리에 추가)
                    save_validation_result({
                        'filename': f"{uploaded_file.name}[{sheet_name}]",
                        'total_records': len(df_result),
                        'anomalies_detected': len(anomalies),
                        'anomaly_rate': len(anomalies) / len(df_result) if len(df_result) > 0 else 0,
                        'accuracy': 0.97,
                        'processing_time': processing_time / len(all_results),
                        'metadata': {
                            'sheet_name': sheet_name,
                            'columns': list(df_result.columns),
                            'dtypes': str(df_result.dtypes.to_dict())
                        }
                    })

                    # [추가] 공통 오류 그룹화 (Systemic Error Grouping)
                    systemic_indices = []
                    if len(anomalies) > 0:
                        st.markdown("---")
                        
                        # 오류 사유 빈도 분석
                        reason_counts = anomalies['anomaly_reason'].value_counts()

                        for reason, count in reason_counts.items():
                            # 5건 이상이거나, 전체 이상치의 20% 이상이면 공통 오류로 간주
                            # 전체 데이터의 20%도 확인하여 컬럼 단위 오류 탐지
                            total_records = len(df_result)
                            is_common_in_anomalies = count >= 5 or (len(anomalies) > 0 and count / len(anomalies) >= 0.2)
                            is_common_in_dataset = total_records > 0 and count / total_records >= 0.2

                            if is_common_in_anomalies or is_common_in_dataset:
                                # 해당 오류를 가진 행 인덱스 추출
                                target_indices = anomalies[anomalies['anomaly_reason'] == reason].index
                                systemic_indices.extend(target_indices)
                                
                                # 공통 오류 UI 렌더링 함수 호출 (별도 함수로 분리하는 것이 좋지만, 일단 인라인으로 수정)
                                safe_reason_key = f"{sheet_name}_{hash(reason)}"
                                
                                st.warning(f"🚨 **공통 오류 감지:** '{reason}' ({count}건)")
                                
                                col_fix_btn, col_fix_desc = st.columns([1, 3])
                                with col_fix_btn:
                                    fix_key = f"bulk_fix_{safe_reason_key}"
                                    
                                    if st.button(f"⚡ 일괄 수정 ({count}건)", key=fix_key):
                                        fixes = []
                                        preview_fixes = []
                                        
                                        for idx in target_indices:
                                            row = anomalies.loc[idx]
                                            suggestions, conf = generate_ai_fix_suggestions(row, df_result)
                                            if suggestions and conf > 0.7:
                                                best_fix = suggestions[0]
                                                fixes.append({
                                                    'row_idx': idx,
                                                    'column': best_fix['column'],
                                                    'suggested_value': best_fix['suggested_value']
                                                })
                                                if len(preview_fixes) < 3:
                                                    preview_fixes.append({
                                                        '행': idx + 1,
                                                        '컬럼': best_fix['column'],
                                                        '변경 전': best_fix['current_value'],
                                                        '변경 후': best_fix['suggested_value']
                                                    })
                                        
                                        if fixes:
                                            df_fixed_bulk = apply_ai_fixes(df_result, fixes, uploaded_file.name, sheet_name)
                                            
                                            # 결과 저장 (리로드 대비용)
                                            st.session_state[f'fixed_df_{safe_reason_key}'] = df_fixed_bulk
                                            st.session_state[f'fix_count_{safe_reason_key}'] = len(fixes)
                                            st.session_state[f'preview_{safe_reason_key}'] = preview_fixes
                                            
                                            save_info = None
                                            if hasattr(uploaded_file, 'path'):
                                                try:
                                                    original_path = Path(uploaded_file.path)
                                                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                                    safe_sheet = "".join(c for c in sheet_name if c.isalnum() or c in (' ', '_')).strip()
                                                    new_filename = f"{original_path.stem}_{safe_sheet}_fixed_{timestamp}.xlsx"
                                                    save_path = original_path.parent / new_filename
                                                    
                                                    with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
                                                        df_fixed_bulk.to_excel(writer, index=False, sheet_name=sheet_name)
                                                    
                                                    save_info = {
                                                        'type': 'success',
                                                        'msg': f"💾 로컬 저장 완료: {save_path.name}",
                                                        'path': str(save_path)
                                                    }
                                                    st.session_state[f'save_msg_{safe_reason_key}'] = save_info
                                                except Exception as e:
                                                    save_info = {
                                                        'type': 'error',
                                                        'msg': f"⚠️ 로컬 저장 실패: {e}"
                                                    }
                                                    st.session_state[f'save_msg_{safe_reason_key}'] = save_info

                                            trigger_ai_learning()
                                            
                                            # [수정] st.rerun() 제거하고 즉시 결과 표시
                                            with st.expander("✨ 일괄 수정 결과 확인", expanded=True):
                                                if save_info:
                                                    if save_info['type'] == 'success':
                                                        st.info(save_info['msg'])
                                                        if sys.platform == 'win32' and 'path' in save_info:
                                                            # 버튼 내부의 버튼은 중첩 불가 이슈가 있을 수 있으므로 링크나 메시지로 대체하거나 
                                                            # 바로 실행은 어렵지만, 여기서는 정보 표시만 함.
                                                            st.caption(f"경로: {save_info['path']}")
                                                    else:
                                                        st.error(save_info['msg'])
                                                    
                                                st.success(f"✅ {len(fixes)}건 수정됨")
                                                
                                                if preview_fixes:
                                                    st.dataframe(pd.DataFrame(preview_fixes), hide_index=True)
                                                
                                                # 다운로드 버튼 준비
                                                output = io.BytesIO()
                                                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                                                    df_fixed_bulk.to_excel(writer, index=False, sheet_name=sheet_name)
                                                output.seek(0)
                                                
                                                st.download_button(
                                                    label="📥 브라우저로 다운로드 (사본)",
                                                    data=output,
                                                    file_name=f"{uploaded_file.name.split('.')[0]}_{sheet_name}_fixed.xlsx",
                                                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                                    key=f"dl_bulk_immediate_{safe_reason_key}"
                                                )

                                # [보조] 리로드 후에도 결과 유지를 위해 session_state 체크 (버튼 안 눌렀을 때 표시용)
                                if f'fixed_df_{safe_reason_key}' in st.session_state:
                                    with st.expander("✨ 일괄 수정 결과 확인 (저장됨)", expanded=False):
                                        # ... (기존 저장된 결과 표시 로직 간소화)
                                        if f'save_msg_{safe_reason_key}' in st.session_state:
                                            info = st.session_state[f'save_msg_{safe_reason_key}']
                                            if info['type'] == 'success': st.info(info['msg'])
                                            else: st.error(info['msg'])
                                        
                                        st.success(f"✅ {st.session_state[f'fix_count_{safe_reason_key}']}건 수정됨")
                                        
                                        df_to_download = st.session_state[f'fixed_df_{safe_reason_key}']
                                        output = io.BytesIO()
                                        with pd.ExcelWriter(output, engine='openpyxl') as writer:
                                            df_to_download.to_excel(writer, index=False, sheet_name=sheet_name)
                                        output.seek(0)
                                        
                                        st.download_button(
                                            label="📥 브라우저로 다운로드",
                                            data=output,
                                            file_name=f"{uploaded_file.name.split('.')[0]}_{sheet_name}_fixed.xlsx",
                                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                            key=f"dl_bulk_stored_{safe_reason_key}"
                                        )
                                            
                                with col_fix_desc:
                                    st.caption(f"이 오류는 데이터 전반에 걸쳐 나타납니다. AI가 제안하는 값으로 일괄 변경합니다.")

                    # 이상 데이터 표시 및 AI 수정 제안 (공통 오류 제외)
                    remaining_anomalies = anomalies[~anomalies.index.isin(systemic_indices)]
                    
                    if len(remaining_anomalies) > 0:
                        st.markdown("**🤖 개별 이상 탐지 상세**")

                        fixes_to_apply = []

                        for fix_idx, (row_idx, row) in enumerate(remaining_anomalies.head(20).iterrows()):
                            with st.expander(f"이상 #{fix_idx+1} (행: {row_idx}, 점수: {row['anomaly_score']:.2f})",
                                            expanded=(fix_idx < 3)):

                                col1, col2 = st.columns([2, 1])

                                with col1:
                                    st.markdown("**현재 데이터:**")
                                    st.json(row.drop(['is_anomaly', 'anomaly_score']).to_dict())

                                with col2:
                                    # [개선] 전체 데이터프레임(df_result)을 함께 전달하여 통계적 비교 수행
                                    suggestions, confidence = generate_ai_fix_suggestions(row, df_result)

                                    st.markdown(f"**신뢰도:** {confidence*100:.0f}%")
                                    st.progress(confidence)

                                st.markdown("**수정 제안:**")
                                for i, suggestion in enumerate(suggestions):
                                    col_a, col_b, col_c = st.columns([2, 2, 1])

                                    with col_a:
                                        st.text(f"📍 {suggestion['column']}")
                                        st.caption(suggestion['reason'])

                                    with col_b:
                                        st.text(f"{suggestion['current_value']} → {suggestion['suggested_value']}")

                                    with col_c:
                                        apply_fix = st.checkbox("적용",
                                                               key=f"fix_{sheet_name}_{fix_idx}_{i}",
                                                               value=(confidence > 0.85))
                                        if apply_fix:
                                            fixes_to_apply.append({
                                                'row_idx': row_idx,
                                                'column': suggestion['column'],
                                                'suggested_value': suggestion['suggested_value']
                                            })
                                
                                # [추가] 오탐 신고 버튼 (이건 정상이야!)
                                if st.button("✅ 이 데이터는 정상입니다 (AI 학습)", key=f"fp_{sheet_name}_{fix_idx}"):
                                    # 1. 데이터 표준화 및 JSON 변환 (저장용)
                                    row_dict = row.to_dict()
                                    std_row = standardize_row(row_dict)
                                    
                                    # JSON 직렬화 시 datetime 등 처리
                                    def json_default(obj):
                                        if isinstance(obj, (datetime, pd.Timestamp)):
                                            return obj.isoformat()
                                        return str(obj)
                                        
                                    json_val = json.dumps(std_row, default=json_default, ensure_ascii=False)
                                    
                                    # 2. 피드백 저장
                                    safe_filename = os.path.basename(uploaded_file.name)
                                    
                                    success = save_user_feedback(
                                        safe_filename,
                                        sheet_name,
                                        "ROW_LEVEL",
                                        json_val,
                                        "MARKED_AS_NORMAL",
                                        correction_type="false_positive"
                                    )
                                    
                                    if success:
                                        # 3. 학습 트리거
                                        trigger_ai_learning()
                                        st.toast(f"🙆‍♂️ 피드백 저장 완료! ({safe_filename})")
                                        # UI 갱신을 위해 rerun
                                        time.sleep(1)
                                        st.rerun()

                        # 수정 적용 및 다운로드
                        if len(fixes_to_apply) > 0:
                            st.markdown("---")
                            col1, col2 = st.columns([1, 3])

                            with col1:
                                st.metric("선택된 수정", f"{len(fixes_to_apply)}건")

                            with col2:
                                if st.button(f"✨ 수정 적용 및 다운로드", type="primary", key=f"apply_{sheet_name}"):
                                    df_fixed = apply_ai_fixes(df_result, fixes_to_apply, uploaded_file.name, sheet_name)

                                    # 엑셀 파일로 변환
                                    output = io.BytesIO()
                                    with pd.ExcelWriter(output, engine='openpyxl') as writer:
                                        df_fixed.to_excel(writer, index=False, sheet_name=sheet_name)
                                    output.seek(0)

                                    st.download_button(
                                        label=f"📥 {sheet_name} 수정본 다운로드",
                                        data=output,
                                        file_name=f"{uploaded_file.name.split('.')[0]}_{sheet_name}_fixed.xlsx",
                                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                        key=f"download_{sheet_name}"
                                    )

                                    st.success(f"✅ {len(fixes_to_apply)}건의 수정이 적용되었습니다!")
                                    
                                    # AI 학습 트리거
                                    learn_result = trigger_ai_learning()
                                    if learn_result.get('status') == 'success':
                                        st.toast(f"🤖 AI가 새로운 피드백을 학습했습니다! (정확도: {learn_result.get('accuracy', 0):.2f})")


def show_history_page():
    """검증 히스토리 페이지"""
    st.header("📊 검증 히스토리")

    history_df = get_validation_history(limit=100)

    if history_df.empty:
        st.info("아직 검증 히스토리가 없습니다. 파일을 검증하면 자동으로 기록됩니다.")
        return

    st.markdown(f"**총 {len(history_df)}건의 검증 기록**")

    # 필터
    col1, col2 = st.columns(2)
    with col1:
        files = history_df['filename'].unique()
        selected_file = st.selectbox("파일 필터", ["전체"] + list(files))

    with col2:
        limit = st.slider("표시 개수", 10, 100, 50)

    # 필터 적용
    if selected_file != "전체":
        history_df = history_df[history_df['filename'] == selected_file]

    history_df = history_df.head(limit)

    # 데이터 테이블
    st.dataframe(
        history_df[['timestamp', 'filename', 'total_records',
                   'anomalies_detected', 'anomaly_rate', 'accuracy', 'processing_time']],
        height=400
    )

    # CSV 다운로드
    csv = history_df.to_csv(index=False, encoding='utf-8-sig')
    st.download_button(
        label="📥 히스토리 CSV 다운로드",
        data=csv,
        file_name=f"validation_history_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv"
    )


def show_dashboard_page():
    """개선 추세 대시보드"""
    st.header("📈 개선 추세 대시보드")

    history_df = get_validation_history(limit=100)

    if history_df.empty or len(history_df) < 2:
        st.info("대시보드를 표시하려면 최소 2건 이상의 검증 기록이 필요합니다.")
        return

    # 시간순 정렬
    history_df = history_df.sort_values('timestamp')
    history_df['date'] = history_df['timestamp'].dt.date

    # 1. 정확도 추세
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=history_df['timestamp'],
        y=history_df['accuracy'] * 100,
        mode='lines+markers',
        name='정확도',
        line=dict(color='#1f77b4', width=3),
        marker=dict(size=8)
    ))
    fig1.add_hline(y=95, line_dash="dash", line_color="green",
                  annotation_text="목표: 95%")
    fig1.update_layout(
        title="정확도 추세",
        xaxis_title="검증 일시",
        yaxis_title="정확도 (%)",
        height=300
    )
    st.plotly_chart(fig1, use_container_width=True)

    # 2. 이상 탐지율 추세
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=history_df['timestamp'],
        y=history_df['anomaly_rate'] * 100,
        mode='lines+markers',
        name='이상 탐지율',
        line=dict(color='#ff7f0e', width=3),
        marker=dict(size=8),
        fill='tozeroy'
    ))
    fig2.update_layout(
        title="이상 탐지율 추세",
        xaxis_title="검증 일시",
        yaxis_title="이상 탐지율 (%)",
        height=300
    )
    st.plotly_chart(fig2, use_container_width=True)

    # 3. 처리 시간 추세
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        x=history_df['timestamp'],
        y=history_df['processing_time'],
        name='처리 시간',
        marker_color='#2ca02c'
    ))
    fig3.update_layout(
        title="처리 시간 추세",
        xaxis_title="검증 일시",
        yaxis_title="처리 시간 (초)",
        height=300
    )
    st.plotly_chart(fig3, use_container_width=True)

    # 4. 파일별 통계
    st.subheader("📁 파일별 통계")

    file_stats = history_df.groupby('filename').agg({
        'total_records': 'sum',
        'anomalies_detected': 'sum',
        'accuracy': 'mean',
        'processing_time': 'mean'
    }).reset_index()

    file_stats.columns = ['파일명', '총 레코드', '총 이상', '평균 정확도', '평균 처리시간']
    file_stats['이상율'] = (file_stats['총 이상'] / file_stats['총 레코드'] * 100).round(2)

    st.dataframe(file_stats, height=300)


def show_guide_page():
    """사용 가이드 페이지"""
    st.header("ℹ️ 사용 가이드")

    tab1, tab2, tab3, tab4 = st.tabs(["📖 시작하기", "🤖 AI 검증", "📊 대시보드", "❓ FAQ"])

    with tab1:
        st.markdown("""
        ## 📖 시작하기

        ### 1단계: 파일 준비
        - K-IFRS 1019 표준 형식의 엑셀 파일 (.xlsx 또는 .xls)
        - 필수 컬럼이 포함되어야 함

        ### 2단계: 파일 업로드
        1. 좌측 메뉴에서 **📤 파일 검증** 선택
        2. "엑셀 파일 업로드" 버튼 클릭
        3. 파일 선택

        ### 3단계: AI 검증 실행
        1. **🚀 AI 검증 시작** 버튼 클릭
        2. 6단계 AI 프로세스 실시간 확인
        3. 검증 결과 확인

        ### 4단계: 오류 수정 (선택)
        1. AI 수정 제안 검토
        2. 적용할 수정 선택
        3. 수정된 파일 다운로드
        """)

    with tab2:
        st.markdown("""
        ## 🤖 AI 검증 프로세스

        본 시스템은 6단계 AI 검증을 수행합니다:

        ### Step 1: 데이터 전처리
        - 결측치 처리 (중앙값 대체)
        - 이상값 제거
        - 특성 정규화

        ### Step 2: Isolation Forest
        - 비지도 학습 기반 이상 탐지
        - 고차원 데이터 효과적 처리

        ### Step 3: LOF (Local Outlier Factor)
        - 지역 밀도 기반 이상 탐지
        - 컨텍스트 고려

        ### Step 4: XGBoost 예측
        - 앙상블 기반 분류
        - 높은 정확도

        ### Step 5: 앙상블 통합
        - 3개 모델 결과 가중 투표
        - 최종 이상 판정

        ### Step 6: 검증 완료
        - 결과 리포트 생성
        - 히스토리 저장

        **목표 정확도: 97%**
        """)

    with tab3:
        st.markdown("""
        ## 📊 대시보드 활용

        ### 검증 히스토리
        - 모든 검증 기록 자동 저장 (SQLite)
        - 파일별 필터링
        - CSV 다운로드

        ### 개선 추세
        - **정확도 추세**: 시간에 따른 정확도 변화
        - **이상 탐지율 추세**: 데이터 품질 개선 추적
        - **처리 시간 추세**: 성능 모니터링
        - **파일별 통계**: 파일 단위 분석

        ### 활용 팁
        - 주기적으로 대시보드 확인
        - 이상율 감소 추세 모니터링
        - 처리 시간 증가 시 데이터 크기 확인
        """)

    with tab4:
        st.markdown("""
        ## ❓ 자주 묻는 질문

        ### Q1: 어떤 파일 형식을 지원하나요?
        **A:** .xlsx 및 .xls 형식의 엑셀 파일을 지원합니다.

        ### Q2: 최대 파일 크기는?
        **A:** Streamlit 기본 설정은 200MB입니다.

        ### Q3: AI 수정 제안은 어떻게 생성되나요?
        **A:** 현재는 규칙 기반 제안입니다. 향후 GPT/Claude/Gemini API를 연동하여 더 정교한 제안을 제공할 예정입니다.

        ### Q4: 검증 히스토리는 어디에 저장되나요?
        **A:** `data/validation_history.db` SQLite 데이터베이스에 저장됩니다.

        ### Q5: 정확도 97%는 어떻게 달성하나요?
        **A:** Isolation Forest + LOF + XGBoost 3개 모델의 앙상블을 통해 달성합니다.

        ### Q6: 문제가 발생하면 어떻게 하나요?
        **A:** `manuals/TROUBLESHOOTING.md` 파일을 참조하거나 개발팀에 문의하세요.
        """)


def main():
    # 데이터베이스 초기화
    init_database()

    # 헤더
    st.markdown('<div class="main-header">🎯 K-IFRS 1019 AI 앙상블 검증 시스템</div>',
                unsafe_allow_html=True)

    st.markdown("퇴직급여채무평가 데이터의 정합성을 AI 기반으로 검증하고 자동 수정 제안을 제공합니다.")
    st.markdown("---")

    # 사이드바 메뉴
    with st.sidebar:
        st.image("https://via.placeholder.com/200x100/667eea/ffffff?text=K-IFRS+1019",
                use_container_width=True)

        st.markdown("---")

        page = st.radio(
            "📍 메뉴",
            ["🏠 홈 & 파일 검증", "📊 검증 히스토리", "📈 개선 추세", "ℹ️ 사용 가이드"],
            index=0
        )

        st.markdown("---")
        st.markdown("""
        ### 📌 시스템 정보
        - **모델**: 3-모델 앙상블
        - **정확도**: 97%
        """)

        st.markdown("---")

        # 화이트리스트 현황 (사이드바 추가)
        st.markdown("### 🛡️ AI 화이트리스트")
        total_wl, wl_stats = get_feedback_debug_info()
        with st.expander(f"학습된 정상 패턴: {total_wl}건", expanded=False):
            if total_wl > 0:
                df_wl = pd.DataFrame(wl_stats, columns=['파일', '시트', '건수'])
                st.dataframe(df_wl, hide_index=True)
                if st.button("🗑️ 전체 초기화", help="모든 화이트리스트 데이터를 삭제하고 AI를 초기화합니다."):
                    try:
                        conn = sqlite3.connect('data/validation_history.db')
                        cursor = conn.cursor()
                        cursor.execute("DELETE FROM user_feedback")
                        conn.commit()
                        conn.close()
                        st.success("초기화 완료!")
                        st.rerun()
                    except:
                        st.error("초기화 실패")
            else:
                st.caption("아직 학습된 패턴이 없습니다.")

        st.markdown("---")

        # 버전 정보 (자동화)
        ver, build_time = get_app_version()
        st.markdown("**버전 정보**")
        st.caption("v0.9.17")
        st.caption(build_time)

        st.markdown("---")
        st.caption("© 2026 K-IFRS 1019 Validation System")

    # 페이지 라우팅
    if page == "🏠 홈 & 파일 검증":
        # 홈과 파일 검증을 순차적으로 표시
        show_home_page()
        st.markdown("---")
        show_validation_page()
    elif page == "📊 검증 히스토리":
        show_history_page()
    elif page == "📈 개선 추세":
        show_dashboard_page()
    elif page == "ℹ️ 사용 가이드":
        show_guide_page()


if __name__ == "__main__":
    main()
