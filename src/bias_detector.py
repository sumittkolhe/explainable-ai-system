"""
Bias Detection and Fairness Module for Explainable AI System.
Analyzes model predictions for bias across protected attributes.
"""

import logging
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import pandas as pd
from collections import defaultdict


logger = logging.getLogger('ExplainableAI')


class BiasDetector:
    """
    Comprehensive bias detection and fairness analysis.
    
    Implements multiple fairness metrics:
    - Demographic Parity
    - Equalized Odds
    - Equal Opportunity
    - Predictive Parity
    - Calibration
    """
    
    def __init__(self, config: dict = None):
        """
        Initialize bias detector.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or {}
        self.fairness_config = self.config.get('fairness', {})
        
        self.protected_attributes = self.fairness_config.get(
            'protected_attributes', ['gender', 'race', 'age_group']
        )
        self.disparity_threshold = self.fairness_config.get('disparity_threshold', 0.1)
        
        self.analysis_results = {}
    
    def analyze(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
        protected_attrs: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Perform comprehensive bias analysis.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_prob: Prediction probabilities.
            protected_attrs: DataFrame with protected attribute columns.
            
        Returns:
            Dictionary with bias analysis results.
        """
        results = {
            'summary': {},
            'metrics_by_attribute': {},
            'disparities': {},
            'recommendations': []
        }
        
        for attr in protected_attrs.columns:
            if attr not in self.protected_attributes:
                continue
            
            logger.info(f"Analyzing bias for attribute: {attr}")
            
            attr_results = self._analyze_attribute(
                y_true, y_pred, y_prob, 
                protected_attrs[attr].values,
                attr
            )
            
            results['metrics_by_attribute'][attr] = attr_results
            
            # Check for significant disparities
            disparities = self._check_disparities(attr_results, attr)
            if disparities:
                results['disparities'][attr] = disparities
        
        # Generate summary
        results['summary'] = self._generate_summary(results)
        
        # Generate recommendations
        results['recommendations'] = self._generate_recommendations(results)
        
        self.analysis_results = results
        return results
    
    def _analyze_attribute(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
        attr_values: np.ndarray,
        attr_name: str
    ) -> Dict[str, Any]:
        """
        Analyze bias for a single protected attribute.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_prob: Prediction probabilities.
            attr_values: Protected attribute values.
            attr_name: Attribute name.
            
        Returns:
            Metrics for each group.
        """
        groups = np.unique(attr_values)
        group_metrics = {}
        
        for group in groups:
            mask = attr_values == group
            group_y_true = y_true[mask]
            group_y_pred = y_pred[mask]
            group_y_prob = y_prob[mask]
            
            metrics = self._calculate_group_metrics(
                group_y_true, group_y_pred, group_y_prob
            )
            metrics['sample_count'] = int(mask.sum())
            metrics['sample_proportion'] = float(mask.mean())
            
            group_metrics[str(group)] = metrics
        
        # Calculate fairness metrics across groups
        fairness_metrics = self._calculate_fairness_metrics(group_metrics)
        
        return {
            'group_metrics': group_metrics,
            'fairness_metrics': fairness_metrics
        }
    
    def _calculate_group_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, float]:
        """Calculate metrics for a single group."""
        n = len(y_true)
        
        if n == 0:
            return {
                'positive_rate': 0.0,
                'true_positive_rate': 0.0,
                'false_positive_rate': 0.0,
                'precision': 0.0,
                'accuracy': 0.0,
                'avg_probability': 0.0
            }
        
        # Positive rate (demographic parity)
        positive_rate = float(y_pred.mean())
        
        # True positive rate (equal opportunity)
        positives = y_true == 1
        if positives.sum() > 0:
            tpr = float(y_pred[positives].mean())
        else:
            tpr = 0.0
        
        # False positive rate
        negatives = y_true == 0
        if negatives.sum() > 0:
            fpr = float(y_pred[negatives].mean())
        else:
            fpr = 0.0
        
        # Precision (predictive parity)
        predicted_positives = y_pred == 1
        if predicted_positives.sum() > 0:
            precision = float(y_true[predicted_positives].mean())
        else:
            precision = 0.0
        
        # Accuracy
        accuracy = float((y_pred == y_true).mean())
        
        # Average probability
        avg_prob = float(y_prob.mean())
        
        return {
            'positive_rate': positive_rate,
            'true_positive_rate': tpr,
            'false_positive_rate': fpr,
            'precision': precision,
            'accuracy': accuracy,
            'avg_probability': avg_prob
        }
    
    def _calculate_fairness_metrics(
        self,
        group_metrics: Dict[str, Dict]
    ) -> Dict[str, float]:
        """
        Calculate fairness metrics across groups.
        
        Args:
            group_metrics: Metrics for each group.
            
        Returns:
            Fairness metric values.
        """
        if len(group_metrics) < 2:
            return {}
        
        groups = list(group_metrics.keys())
        
        # Get metric values for each group
        positive_rates = [group_metrics[g]['positive_rate'] for g in groups]
        tprs = [group_metrics[g]['true_positive_rate'] for g in groups]
        fprs = [group_metrics[g]['false_positive_rate'] for g in groups]
        precisions = [group_metrics[g]['precision'] for g in groups]
        
        # Calculate disparities
        fairness_metrics = {
            # Demographic Parity: max difference in positive rates
            'demographic_parity_difference': max(positive_rates) - min(positive_rates),
            'demographic_parity_ratio': min(positive_rates) / max(positive_rates) if max(positive_rates) > 0 else 0,
            
            # Equal Opportunity: max difference in TPRs
            'equal_opportunity_difference': max(tprs) - min(tprs),
            
            # Equalized Odds: considers both TPR and FPR
            'equalized_odds_difference': max(
                max(tprs) - min(tprs),
                max(fprs) - min(fprs)
            ),
            
            # Predictive Parity: max difference in precision
            'predictive_parity_difference': max(precisions) - min(precisions) if all(p > 0 for p in precisions) else 0,
        }
        
        return fairness_metrics
    
    def _check_disparities(
        self,
        attr_results: Dict,
        attr_name: str
    ) -> List[Dict]:
        """Check for significant disparities."""
        disparities = []
        
        fairness_metrics = attr_results.get('fairness_metrics', {})
        
        metric_thresholds = {
            'demographic_parity_difference': self.disparity_threshold,
            'equal_opportunity_difference': self.disparity_threshold,
            'equalized_odds_difference': self.disparity_threshold,
            'predictive_parity_difference': self.disparity_threshold
        }
        
        for metric, threshold in metric_thresholds.items():
            value = fairness_metrics.get(metric, 0)
            if value > threshold:
                disparities.append({
                    'metric': metric,
                    'value': value,
                    'threshold': threshold,
                    'severity': 'high' if value > threshold * 2 else 'medium'
                })
        
        return disparities
    
    def _generate_summary(self, results: Dict) -> Dict:
        """Generate summary of bias analysis."""
        total_disparities = sum(len(d) for d in results['disparities'].values())
        
        biased_attributes = [
            attr for attr, disparities in results['disparities'].items()
            if len(disparities) > 0
        ]
        
        return {
            'total_attributes_analyzed': len(results['metrics_by_attribute']),
            'attributes_with_bias': len(biased_attributes),
            'biased_attributes': biased_attributes,
            'total_disparities_found': total_disparities,
            'overall_fairness_status': 'FAIR' if total_disparities == 0 else 'BIAS_DETECTED'
        }
    
    def _generate_recommendations(self, results: Dict) -> List[str]:
        """Generate recommendations based on bias analysis."""
        recommendations = []
        
        for attr, disparities in results['disparities'].items():
            for disparity in disparities:
                metric = disparity['metric']
                severity = disparity['severity']
                
                if metric == 'demographic_parity_difference':
                    recommendations.append(
                        f"[{severity.upper()}] {attr}: Different groups have significantly different "
                        f"positive prediction rates. Consider resampling or reweighting training data."
                    )
                elif metric == 'equal_opportunity_difference':
                    recommendations.append(
                        f"[{severity.upper()}] {attr}: True positive rates differ across groups. "
                        f"The model may miss positive cases more often for some groups."
                    )
                elif metric == 'equalized_odds_difference':
                    recommendations.append(
                        f"[{severity.upper()}] {attr}: Error rates differ across groups. "
                        f"Consider post-processing calibration or threshold adjustment."
                    )
                elif metric == 'predictive_parity_difference':
                    recommendations.append(
                        f"[{severity.upper()}] {attr}: Precision differs across groups. "
                        f"Positive predictions are less reliable for some groups."
                    )
        
        if not recommendations:
            recommendations.append(
                "No significant bias detected. Continue monitoring with new data."
            )
        
        return recommendations
    
    def get_disparity_report(self) -> pd.DataFrame:
        """
        Get a tabular disparity report.
        
        Returns:
            DataFrame with disparity details.
        """
        if not self.analysis_results:
            return pd.DataFrame()
        
        records = []
        
        for attr, disparities in self.analysis_results.get('disparities', {}).items():
            for disparity in disparities:
                records.append({
                    'attribute': attr,
                    'metric': disparity['metric'],
                    'value': disparity['value'],
                    'threshold': disparity['threshold'],
                    'severity': disparity['severity']
                })
        
        return pd.DataFrame(records)
    
    def get_group_comparison(self, attribute: str) -> pd.DataFrame:
        """
        Get group-by-group comparison for an attribute.
        
        Args:
            attribute: Protected attribute name.
            
        Returns:
            DataFrame comparing groups.
        """
        if attribute not in self.analysis_results.get('metrics_by_attribute', {}):
            return pd.DataFrame()
        
        group_metrics = self.analysis_results['metrics_by_attribute'][attribute]['group_metrics']
        
        records = []
        for group, metrics in group_metrics.items():
            record = {'group': group}
            record.update(metrics)
            records.append(record)
        
        return pd.DataFrame(records)
    
    def generate_fairness_report(self) -> str:
        """
        Generate human-readable fairness report.
        
        Returns:
            Formatted report string.
        """
        if not self.analysis_results:
            return "No analysis results available. Run analyze() first."
        
        lines = []
        lines.append("=" * 60)
        lines.append("FAIRNESS & BIAS ANALYSIS REPORT")
        lines.append("=" * 60)
        
        summary = self.analysis_results.get('summary', {})
        lines.append(f"\nOverall Status: {summary.get('overall_fairness_status', 'UNKNOWN')}")
        lines.append(f"Attributes Analyzed: {summary.get('total_attributes_analyzed', 0)}")
        lines.append(f"Attributes with Bias: {summary.get('attributes_with_bias', 0)}")
        
        if summary.get('biased_attributes'):
            lines.append(f"Biased Attributes: {', '.join(summary['biased_attributes'])}")
        
        lines.append("\n" + "-" * 60)
        lines.append("RECOMMENDATIONS")
        lines.append("-" * 60)
        
        for rec in self.analysis_results.get('recommendations', []):
            lines.append(f"\n• {rec}")
        
        lines.append("\n" + "=" * 60)
        
        return "\n".join(lines)
