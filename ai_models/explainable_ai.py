"""
K-IFRS 1019 앙상블 검증 시스템 - 설명 가능 AI (XAI)
Phase 7.4: 모델 예측 설명 및 해석

주요 기능:
1. SHAP을 사용한 특성 중요도 분석
2. LIME을 사용한 개별 예측 설명
3. 규칙 기반 설명 생성
4. 시각화 도구
5. 검증 결과에 대한 자연어 설명 생성
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import matplotlib.pyplot as plt
import json
from datetime import datetime


class ModelExplainer:
    """모델 설명 생성기 (SHAP/LIME 대체 경량 버전)"""

    def __init__(self, model, feature_names: List[str], class_names: List[str] = None):
        """
        설명 생성기 초기화

        Args:
            model: 학습된 모델
            feature_names: 특성 이름 리스트
            class_names: 클래스 이름 리스트
        """
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names or ['정상', '이상']

    def explain_instance(self, instance: np.ndarray, top_k: int = 5) -> Dict[str, Any]:
        """
        개별 인스턴스 예측 설명

        Args:
            instance: 예측할 인스턴스
            top_k: 상위 k개 특성 반환

        Returns:
            Dict: 설명 정보
        """
        # 예측
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(instance.reshape(1, -1))[0]
            prediction = np.argmax(probabilities)
        else:
            prediction = self.model.predict(instance.reshape(1, -1))[0]
            probabilities = None

        # 특성 중요도 추정 (Perturbation 기반)
        feature_importance = self._calculate_feature_importance(instance)

        # 상위 k개 특성
        top_indices = np.argsort(np.abs(feature_importance))[-top_k:][::-1]

        explanation = {
            'prediction': int(prediction),
            'prediction_label': self.class_names[prediction],
            'probabilities': probabilities.tolist() if probabilities is not None else None,
            'feature_importance': {
                self.feature_names[i]: float(feature_importance[i])
                for i in top_indices
            },
            'top_features': [
                {
                    'name': self.feature_names[i],
                    'value': float(instance[i]),
                    'importance': float(feature_importance[i])
                }
                for i in top_indices
            ]
        }

        return explanation

    def _calculate_feature_importance(self, instance: np.ndarray, n_samples: int = 100) -> np.ndarray:
        """
        Perturbation 기반 특성 중요도 계산

        Args:
            instance: 인스턴스
            n_samples: 샘플링 수

        Returns:
            특성별 중요도
        """
        # 원본 예측
        base_pred = self.model.predict_proba(instance.reshape(1, -1))[0] \
            if hasattr(self.model, 'predict_proba') \
            else self.model.predict(instance.reshape(1, -1))

        feature_importance = np.zeros(len(instance))

        for i in range(len(instance)):
            # 특성 i를 제거한 예측
            perturbed_instances = []

            for _ in range(n_samples):
                perturbed = instance.copy()
                # 해당 특성을 랜덤하게 변경
                perturbed[i] = np.random.normal(
                    np.mean(instance),
                    np.std(instance) if np.std(instance) > 0 else 1.0
                )
                perturbed_instances.append(perturbed)

            perturbed_instances = np.array(perturbed_instances)

            # 변경된 예측
            if hasattr(self.model, 'predict_proba'):
                perturbed_preds = self.model.predict_proba(perturbed_instances)
                # 예측 확률의 변화량 (절댓값 평균)
                importance = np.mean(np.abs(perturbed_preds - base_pred))
            else:
                perturbed_preds = self.model.predict(perturbed_instances)
                # 예측 변화 비율
                importance = np.mean(perturbed_preds != base_pred[0])

            feature_importance[i] = importance

        return feature_importance

    def get_feature_importance_global(self, X: np.ndarray) -> Dict[str, float]:
        """
        전역 특성 중요도 (모델 전체)

        Args:
            X: 데이터셋

        Returns:
            특성별 중요도
        """
        if hasattr(self.model, 'feature_importances_'):
            # Tree 기반 모델
            importance = self.model.feature_importances_
        else:
            # 샘플링 기반 추정
            importance = np.zeros(X.shape[1])

            sample_size = min(100, len(X))
            sample_indices = np.random.choice(len(X), sample_size, replace=False)

            for idx in sample_indices:
                instance_importance = self._calculate_feature_importance(X[idx])
                importance += instance_importance

            importance /= sample_size

        return {
            self.feature_names[i]: float(importance[i])
            for i in range(len(importance))
        }


class ValidationExplainer:
    """검증 결과 설명 생성기"""

    def __init__(self, feature_descriptions: Dict[str, str] = None):
        """
        검증 설명 생성기 초기화

        Args:
            feature_descriptions: 특성별 설명
        """
        self.feature_descriptions = feature_descriptions or {}

        # K-IFRS 1019 관련 규칙
        self.validation_rules = {
            'salary_growth_rate': {
                'min': -0.1,
                'max': 0.15,
                'description': '급여 증가율은 일반적으로 -10% ~ 15% 사이입니다.'
            },
            'service_years': {
                'min': 0,
                'max': 50,
                'description': '근속 연수는 0~50년 범위가 정상입니다.'
            },
            'retirement_age': {
                'min': 55,
                'max': 70,
                'description': '퇴직 연령은 55~70세 범위가 일반적입니다.'
            },
            'benefit_obligation': {
                'min': 0,
                'description': '급여채무는 항상 0 이상이어야 합니다.'
            }
        }

    def explain_validation_result(self,
                                 record: pd.Series,
                                 prediction: int,
                                 probabilities: np.ndarray,
                                 feature_importance: Dict[str, float]) -> str:
        """
        검증 결과 자연어 설명 생성

        Args:
            record: 검증 레코드
            prediction: 예측 (0: 정상, 1: 이상)
            probabilities: 클래스별 확률
            feature_importance: 특성 중요도

        Returns:
            자연어 설명
        """
        explanation_parts = []

        # 1. 예측 결과
        if prediction == 0:
            explanation_parts.append(
                f"이 레코드는 **정상**으로 분류되었습니다. "
                f"(신뢰도: {probabilities[0]:.1%})"
            )
        else:
            explanation_parts.append(
                f"이 레코드는 **이상**으로 분류되었습니다. "
                f"(신뢰도: {probabilities[1]:.1%})"
            )

        # 2. 주요 영향 특성
        top_features = sorted(
            feature_importance.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:3]

        explanation_parts.append("\n### 주요 영향 요인:")

        for feature_name, importance in top_features:
            if feature_name in record.index:
                value = record[feature_name]
                explanation_parts.append(
                    f"- **{feature_name}**: {value:.2f} "
                    f"(영향도: {abs(importance):.1%})"
                )

                # 특성별 상세 설명
                feature_explanation = self._explain_feature(feature_name, value)
                if feature_explanation:
                    explanation_parts.append(f"  - {feature_explanation}")

        # 3. 규칙 기반 검증
        rule_violations = self._check_rules(record)
        if rule_violations:
            explanation_parts.append("\n### 규칙 위반 사항:")
            for violation in rule_violations:
                explanation_parts.append(f"- {violation}")

        # 4. 권장 사항
        recommendations = self._generate_recommendations(
            prediction,
            record,
            rule_violations
        )
        if recommendations:
            explanation_parts.append("\n### 권장 사항:")
            for rec in recommendations:
                explanation_parts.append(f"- {rec}")

        return "\n".join(explanation_parts)

    def _explain_feature(self, feature_name: str, value: float) -> str:
        """특성별 상세 설명"""
        if feature_name in self.feature_descriptions:
            return self.feature_descriptions[feature_name]

        # 규칙 기반 설명
        if feature_name in self.validation_rules:
            rule = self.validation_rules[feature_name]

            if 'min' in rule and value < rule['min']:
                return f"값이 최소 기준({rule['min']})보다 낮습니다. {rule['description']}"
            elif 'max' in rule and value > rule['max']:
                return f"값이 최대 기준({rule['max']})보다 높습니다. {rule['description']}"
            else:
                return rule['description']

        return ""

    def _check_rules(self, record: pd.Series) -> List[str]:
        """규칙 기반 검증"""
        violations = []

        for feature_name, rule in self.validation_rules.items():
            if feature_name not in record.index:
                continue

            value = record[feature_name]

            if 'min' in rule and value < rule['min']:
                violations.append(
                    f"{feature_name}이(가) 최소값({rule['min']})보다 작습니다: {value:.2f}"
                )

            if 'max' in rule and value > rule['max']:
                violations.append(
                    f"{feature_name}이(가) 최대값({rule['max']})보다 큽니다: {value:.2f}"
                )

        return violations

    def _generate_recommendations(self,
                                 prediction: int,
                                 record: pd.Series,
                                 rule_violations: List[str]) -> List[str]:
        """권장 사항 생성"""
        recommendations = []

        if prediction == 1:  # 이상
            recommendations.append("전문가의 추가 검토가 필요합니다.")

            if rule_violations:
                recommendations.append("규칙 위반 사항을 확인하고 데이터를 재검토하세요.")

            # 특정 특성에 대한 권장사항
            if 'salary_growth_rate' in record.index:
                rate = record['salary_growth_rate']
                if abs(rate) > 0.15:
                    recommendations.append(
                        "급여 증가율이 비정상적으로 높습니다. "
                        "승진, 직급 변경 등의 이력을 확인하세요."
                    )

            if 'benefit_obligation' in record.index:
                obligation = record['benefit_obligation']
                if obligation < 0:
                    recommendations.append(
                        "급여채무가 음수입니다. 계산 오류를 확인하세요."
                    )

        else:  # 정상
            if rule_violations:
                recommendations.append(
                    "정상으로 분류되었으나 일부 규칙 위반이 있습니다. "
                    "재검토를 권장합니다."
                )

        return recommendations

    def generate_report(self,
                       validation_results: pd.DataFrame,
                       model_explanations: List[Dict]) -> str:
        """
        전체 검증 결과 리포트 생성

        Args:
            validation_results: 검증 결과 데이터프레임
            model_explanations: 모델 설명 리스트

        Returns:
            마크다운 형식 리포트
        """
        report = ["# K-IFRS 1019 검증 결과 리포트\n"]
        report.append(f"**생성 일시:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        # 요약 통계
        report.append("## 1. 요약")
        report.append(f"- 총 검증 레코드 수: {len(validation_results):,}")

        if 'prediction' in validation_results.columns:
            normal_count = (validation_results['prediction'] == 0).sum()
            anomaly_count = (validation_results['prediction'] == 1).sum()

            report.append(f"- 정상: {normal_count:,} ({normal_count/len(validation_results):.1%})")
            report.append(f"- 이상: {anomaly_count:,} ({anomaly_count/len(validation_results):.1%})")

        # 주요 이상 패턴
        report.append("\n## 2. 주요 이상 패턴")

        if model_explanations:
            # 특성 중요도 집계
            feature_importance_sum = {}
            for explanation in model_explanations:
                if 'feature_importance' in explanation:
                    for feature, importance in explanation['feature_importance'].items():
                        if feature not in feature_importance_sum:
                            feature_importance_sum[feature] = 0
                        feature_importance_sum[feature] += abs(importance)

            # 상위 5개 특성
            top_features = sorted(
                feature_importance_sum.items(),
                key=lambda x: x[1],
                reverse=True
            )[:5]

            report.append("\n### 가장 영향력 있는 특성:")
            for i, (feature, importance) in enumerate(top_features, 1):
                report.append(f"{i}. **{feature}** (누적 영향도: {importance:.2f})")

        # 권장 사항
        report.append("\n## 3. 전반적인 권장 사항")
        report.append("1. 이상으로 분류된 레코드는 전문가의 추가 검토가 필요합니다.")
        report.append("2. 반복적으로 나타나는 이상 패턴을 분석하여 프로세스를 개선하세요.")
        report.append("3. 규칙 위반 사항은 데이터 입력 단계에서 검증을 강화하세요.")
        report.append("4. 모델의 신뢰도가 낮은 경우(< 70%) 추가 검증이 필요합니다.")

        return "\n".join(report)


class ExplainabilityDashboard:
    """설명 가능성 대시보드"""

    def __init__(self,
                 explainer: ModelExplainer,
                 validation_explainer: ValidationExplainer):
        """
        대시보드 초기화

        Args:
            explainer: 모델 설명 생성기
            validation_explainer: 검증 설명 생성기
        """
        self.explainer = explainer
        self.validation_explainer = validation_explainer

    def visualize_feature_importance(self,
                                    X: np.ndarray,
                                    save_path: str = None) -> plt.Figure:
        """
        전역 특성 중요도 시각화

        Args:
            X: 데이터셋
            save_path: 저장 경로

        Returns:
            Figure 객체
        """
        importance = self.explainer.get_feature_importance_global(X)

        # 정렬
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        features = [f[0] for f in sorted_features[:10]]  # 상위 10개
        values = [f[1] for f in sorted_features[:10]]

        # 시각화
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(features, values)
        ax.set_xlabel('중요도')
        ax.set_title('특성 중요도 (전역)')
        ax.invert_yaxis()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        return fig

    def visualize_instance_explanation(self,
                                      instance: np.ndarray,
                                      save_path: str = None) -> plt.Figure:
        """
        개별 인스턴스 설명 시각화

        Args:
            instance: 인스턴스
            save_path: 저장 경로

        Returns:
            Figure 객체
        """
        explanation = self.explainer.explain_instance(instance)

        top_features = explanation['top_features']
        features = [f['name'] for f in top_features]
        importance = [f['importance'] for f in top_features]
        values = [f['value'] for f in top_features]

        # 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # 특성 중요도
        colors = ['green' if imp > 0 else 'red' for imp in importance]
        ax1.barh(features, importance, color=colors)
        ax1.set_xlabel('중요도')
        ax1.set_title('특성 중요도 (이 인스턴스)')
        ax1.invert_yaxis()

        # 특성 값
        ax2.barh(features, values)
        ax2.set_xlabel('특성 값')
        ax2.set_title('특성 값')
        ax2.invert_yaxis()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        return fig

    def export_explanations(self,
                          validation_results: pd.DataFrame,
                          explanations: List[Dict],
                          output_path: str):
        """
        설명을 JSON 파일로 내보내기

        Args:
            validation_results: 검증 결과
            explanations: 설명 리스트
            output_path: 출력 경로
        """
        export_data = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'total_records': len(validation_results),
                'total_explanations': len(explanations)
            },
            'explanations': explanations
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)


# 사용 예시
if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification

    # 샘플 데이터 생성
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=5,
        random_state=42
    )

    feature_names = [
        'salary_growth_rate',
        'service_years',
        'retirement_age',
        'benefit_obligation',
        'discount_rate',
        'mortality_rate',
        'employee_age',
        'position_level',
        'department_code',
        'hire_year'
    ]

    # 모델 학습
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    # 설명 생성기
    explainer = ModelExplainer(
        model=model,
        feature_names=feature_names,
        class_names=['정상', '이상']
    )

    # 개별 인스턴스 설명
    instance = X[0]
    explanation = explainer.explain_instance(instance)
    print("=== 개별 인스턴스 설명 ===")
    print(json.dumps(explanation, indent=2, ensure_ascii=False))

    # 전역 특성 중요도
    global_importance = explainer.get_feature_importance_global(X[:100])
    print("\n=== 전역 특성 중요도 ===")
    for feature, importance in sorted(
        global_importance.items(),
        key=lambda x: x[1],
        reverse=True
    ):
        print(f"{feature}: {importance:.4f}")

    # 검증 설명
    validation_explainer = ValidationExplainer()

    record = pd.Series({
        'salary_growth_rate': 0.12,
        'service_years': 15,
        'retirement_age': 60,
        'benefit_obligation': 50000000
    })

    prediction = 0
    probabilities = np.array([0.85, 0.15])
    feature_importance = {'salary_growth_rate': 0.3, 'service_years': 0.25}

    natural_language_explanation = validation_explainer.explain_validation_result(
        record,
        prediction,
        probabilities,
        feature_importance
    )

    print("\n=== 자연어 설명 ===")
    print(natural_language_explanation)

    # 대시보드
    dashboard = ExplainabilityDashboard(explainer, validation_explainer)

    # 특성 중요도 시각화
    fig = dashboard.visualize_feature_importance(X[:100])
    plt.savefig('ai_models/feature_importance.png')
    print("\n특성 중요도 시각화 저장됨: feature_importance.png")

    # 개별 인스턴스 시각화
    fig = dashboard.visualize_instance_explanation(instance)
    plt.savefig('ai_models/instance_explanation.png')
    print("인스턴스 설명 시각화 저장됨: instance_explanation.png")
