"""투표 메커니즘 - 다수결, 가중 투표, 신뢰도 기반 투표"""
import numpy as np
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

class VotingMechanism:
    def __init__(self, voting_type: str = 'weighted'):
        self.voting_type = voting_type  # 'majority', 'weighted', 'confidence'

    def vote(self, predictions: Dict[str, int], weights: Dict[str, float] = None,
             confidences: Dict[str, float] = None) -> Tuple[int, float]:
        """투표 수행"""
        if self.voting_type == 'majority':
            return self._majority_vote(predictions)
        elif self.voting_type == 'weighted':
            return self._weighted_vote(predictions, weights or {})
        else:
            return self._confidence_vote(predictions, confidences or {})

    def _majority_vote(self, predictions: Dict[str, int]) -> Tuple[int, float]:
        """다수결 투표"""
        votes = list(predictions.values())
        unique, counts = np.unique(votes, return_counts=True)
        winner = unique[np.argmax(counts)]
        confidence = counts.max() / len(votes)
        return winner, confidence

    def _weighted_vote(self, predictions: Dict[str, int], weights: Dict[str, float]) -> Tuple[int, float]:
        """가중 투표"""
        vote_scores = {}
        for model, pred in predictions.items():
            weight = weights.get(model, 1.0 / len(predictions))
            vote_scores[pred] = vote_scores.get(pred, 0) + weight
        winner = max(vote_scores, key=vote_scores.get)
        confidence = vote_scores[winner] / sum(vote_scores.values())
        return winner, confidence

    def _confidence_vote(self, predictions: Dict[str, int], confidences: Dict[str, float]) -> Tuple[int, float]:
        """신뢰도 기반 투표"""
        vote_scores = {}
        for model, pred in predictions.items():
            conf = confidences.get(model, 0.5)
            vote_scores[pred] = vote_scores.get(pred, 0) + conf
        winner = max(vote_scores, key=vote_scores.get)
        confidence = vote_scores[winner] / sum(vote_scores.values())
        return winner, confidence

if __name__ == "__main__":
    vm = VotingMechanism('weighted')
    preds = {'m1': 1, 'm2': 1, 'm3': 0, 'm4': 1}
    weights = {'m1': 0.4, 'm2': 0.3, 'm3': 0.2, 'm4': 0.1}
    result, conf = vm.vote(preds, weights)
    print(f"투표 결과: {result} (신뢰도: {conf:.2%})")
