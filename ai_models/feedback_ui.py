"""
전문가 피드백 수집 UI
검증 결과에 대한 전문가 검토 및 피드백 입력
"""

import streamlit as st
import json
from datetime import datetime
from validation_history_schema import ValidationHistoryDB, ExpertFeedback


def show_feedback_interface():
    """피드백 수집 인터페이스"""

    st.header("🎓 전문가 피드백")

    # DB 로드
    db = ValidationHistoryDB()

    # 피드백이 없는 기록 필터링
    records_without_feedback = [
        r for r in db.records
        if r.expert_feedback is None
    ]

    if not records_without_feedback:
        st.success("모든 검증 기록에 피드백이 입력되었습니다!")
        return

    st.info(f"피드백 대기 중: {len(records_without_feedback)}건")

    # 기록 선택
    record_options = {
        f"{r.record_id} - {r.file_name} ({r.validation_date.strftime('%Y-%m-%d')})": r
        for r in records_without_feedback[:10]  # 최근 10건
    }

    selected_key = st.selectbox(
        "검토할 검증 기록 선택",
        options=list(record_options.keys())
    )

    if not selected_key:
        return

    record = record_options[selected_key]

    # 검증 결과 표시
    st.markdown("---")
    st.subheader("📊 검증 결과")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("종합 점수", f"{record.overall_score}/100")
    with col2:
        st.metric("상태", record.status)
    with col3:
        st.metric("오류", f"{len(record.errors)}건")
    with col4:
        st.metric("경고", f"{len(record.warnings)}건")

    # 오류 목록
    st.markdown("### 🔍 발견된 오류")
    for i, error in enumerate(record.errors, 1):
        with st.expander(f"{i}. [{error.severity}] {error.error_type}"):
            st.write(f"**시트**: {error.sheet_name}")
            st.write(f"**컬럼**: {error.column}")
            st.write(f"**영향 건수**: {error.affected_count}건")
            st.write(f"**메시지**: {error.message}")

            # 오류별 피드백
            st.markdown("---")
            is_correct = st.radio(
                "이 오류 판단이 정확합니까?",
                ["정확함", "오탐 (실제로는 오류 아님)", "심각도 조정 필요"],
                key=f"error_{i}"
            )

            if is_correct == "심각도 조정 필요":
                new_severity = st.select_slider(
                    "수정된 심각도",
                    options=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
                    key=f"severity_{i}"
                )

    st.markdown("---")

    # 미탐된 오류 입력
    st.markdown("### ➕ 발견하지 못한 오류 (미탐)")
    add_missed = st.checkbox("미탐된 오류가 있습니까?")

    missed_errors = []
    if add_missed:
        num_missed = st.number_input("미탐 오류 개수", 1, 10, 1)

        for i in range(num_missed):
            st.markdown(f"**미탐 오류 {i+1}**")
            col1, col2 = st.columns(2)

            with col1:
                error_type = st.text_input(
                    "오류 타입",
                    key=f"missed_type_{i}"
                )
                sheet_name = st.text_input(
                    "시트명",
                    key=f"missed_sheet_{i}"
                )

            with col2:
                severity = st.selectbox(
                    "심각도",
                    ["LOW", "MEDIUM", "HIGH", "CRITICAL"],
                    key=f"missed_severity_{i}"
                )
                description = st.text_area(
                    "설명",
                    key=f"missed_desc_{i}"
                )

            if error_type and sheet_name:
                missed_errors.append({
                    'error_type': error_type,
                    'severity': severity,
                    'sheet_name': sheet_name,
                    'description': description
                })

    # 전체 평가
    st.markdown("---")
    st.markdown("### 📋 전체 평가")

    overall_assessment = st.radio(
        "검증 시스템의 전체 성능 평가",
        [
            "정확함 - 모든 오류를 적절히 발견",
            "과민 - 너무 많은 오탐",
            "둔감 - 중요한 오류를 놓침"
        ]
    )

    suggestions = st.text_area(
        "개선 제안 및 코멘트",
        placeholder="검증 로직 개선을 위한 제안을 입력하세요..."
    )

    # 검토자 정보
    st.markdown("---")
    reviewer_name = st.text_input("검토자 이름", "")

    # 제출
    if st.button("💾 피드백 제출", type="primary"):
        if not reviewer_name:
            st.error("검토자 이름을 입력하세요")
            return

        # 피드백 객체 생성
        feedback = ExpertFeedback(
            reviewer_name=reviewer_name,
            review_date=datetime.now(),
            error_feedbacks=[],  # 각 오류별 피드백 (상세 구현 생략)
            overall_assessment=overall_assessment.split(" - ")[0].lower(),
            false_positives=[],  # 오탐 목록 (상세 구현 생략)
            false_negatives=missed_errors,
            suggestions=[suggestions] if suggestions else []
        )

        # DB 업데이트
        if db.update_with_feedback(record.record_id, feedback):
            st.success("✅ 피드백이 저장되었습니다!")
            st.balloons()

            # 통계 업데이트 표시
            stats = db.get_statistics()
            st.info(
                f"전체 {stats['total_records']}건 중 "
                f"{stats['with_expert_feedback']}건 피드백 완료 "
                f"({stats['feedback_ratio']*100:.1f}%)"
            )
        else:
            st.error("피드백 저장 실패")


def show_feedback_statistics():
    """피드백 통계 표시"""

    st.header("📊 피드백 통계")

    db = ValidationHistoryDB()
    stats = db.get_statistics()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("총 검증 기록", f"{stats['total_records']}건")

    with col2:
        st.metric("피드백 완료", f"{stats['with_expert_feedback']}건")

    with col3:
        st.metric(
            "피드백 비율",
            f"{stats['feedback_ratio']*100:.1f}%"
        )

    # 업종별 분포
    if stats['industries']:
        st.markdown("### 업종별 분포")
        industries_df = pd.DataFrame(
            list(stats['industries'].items()),
            columns=['업종', '건수']
        )
        st.bar_chart(industries_df.set_index('업종'))

    # 학습 준비 상태
    st.markdown("---")
    training_ready = stats['with_expert_feedback'] >= 30

    if training_ready:
        st.success(
            f"✅ AI 학습 준비 완료! "
            f"({stats['with_expert_feedback']}건 ≥ 30건)"
        )
        if st.button("🚀 AI 모델 학습 시작"):
            st.info("AI 모델 학습은 다음 단계에서 구현됩니다.")
    else:
        remaining = 30 - stats['with_expert_feedback']
        st.warning(
            f"⏳ AI 학습을 위해 {remaining}건의 피드백이 더 필요합니다."
        )


if __name__ == "__main__":
    st.set_page_config(
        page_title="전문가 피드백",
        page_icon="🎓",
        layout="wide"
    )

    tab1, tab2 = st.tabs(["피드백 입력", "통계"])

    with tab1:
        show_feedback_interface()

    with tab2:
        show_feedback_statistics()
