"""
Report Generator Module for Explainable AI System.
Generates comprehensive HTML and text reports.
"""

import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
from pathlib import Path
import json

import pandas as pd


logger = logging.getLogger('ExplainableAI')


class ReportGenerator:
    """
    Generate comprehensive reports for model explanations.
    
    Supports:
    - HTML reports with visualizations
    - JSON export
    - Text summaries
    - PDF generation (optional)
    """
    
    def __init__(self, output_dir: str = 'reports'):
        """
        Initialize report generator.
        
        Args:
            output_dir: Directory for report output.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_html_report(
        self,
        model_metrics: Dict[str, Any],
        feature_importance: pd.DataFrame,
        shap_summary: Dict[str, Any] = None,
        bias_analysis: Dict[str, Any] = None,
        sample_explanations: List[Dict] = None,
        model_name: str = "XGBoost Classifier"
    ) -> str:
        """
        Generate comprehensive HTML report.
        
        Args:
            model_metrics: Model evaluation metrics.
            feature_importance: Feature importance DataFrame.
            shap_summary: SHAP analysis results.
            bias_analysis: Bias detection results.
            sample_explanations: Sample instance explanations.
            model_name: Name of the model.
            
        Returns:
            Path to generated report.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = self.output_dir / f"explainability_report_{timestamp}.html"
        
        html_content = self._build_html_report(
            model_metrics, feature_importance, shap_summary,
            bias_analysis, sample_explanations, model_name
        )
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"HTML report generated: {report_path}")
        return str(report_path)
    
    def _build_html_report(
        self,
        model_metrics: Dict,
        feature_importance: pd.DataFrame,
        shap_summary: Dict,
        bias_analysis: Dict,
        sample_explanations: List,
        model_name: str
    ) -> str:
        """Build HTML report content."""
        
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Explainable AI Report - {model_name}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6; 
            color: #333; 
            background: #f5f7fa;
            padding: 20px;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            border-radius: 12px;
            margin-bottom: 30px;
        }}
        .header h1 {{ font-size: 2.5em; margin-bottom: 10px; }}
        .header .subtitle {{ opacity: 0.9; font-size: 1.1em; }}
        .card {{
            background: white;
            border-radius: 12px;
            padding: 25px;
            margin-bottom: 25px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        }}
        .card h2 {{
            color: #2d3748;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
            margin-bottom: 20px;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 15px;
        }}
        .metric-box {{
            background: #f8fafc;
            border-radius: 8px;
            padding: 20px;
            text-align: center;
        }}
        .metric-value {{ font-size: 2em; font-weight: bold; color: #667eea; }}
        .metric-label {{ color: #718096; font-size: 0.9em; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #e2e8f0;
        }}
        th {{ background: #f8fafc; font-weight: 600; }}
        tr:hover {{ background: #f8fafc; }}
        .status-fair {{ color: #38a169; font-weight: bold; }}
        .status-bias {{ color: #e53e3e; font-weight: bold; }}
        .bar {{
            height: 8px;
            background: #e2e8f0;
            border-radius: 4px;
            overflow: hidden;
        }}
        .bar-fill {{ height: 100%; background: #667eea; border-radius: 4px; }}
        .explanation-box {{
            background: #f8fafc;
            border-left: 4px solid #667eea;
            padding: 15px;
            margin: 10px 0;
            border-radius: 0 8px 8px 0;
        }}
        .positive {{ color: #38a169; }}
        .negative {{ color: #e53e3e; }}
        .footer {{
            text-align: center;
            padding: 20px;
            color: #718096;
            font-size: 0.9em;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔍 Explainable AI Report</h1>
            <div class="subtitle">{model_name} | Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</div>
        </div>
"""
        
        # Model Performance Section
        html += self._generate_metrics_section(model_metrics)
        
        # Feature Importance Section
        html += self._generate_feature_importance_section(feature_importance)
        
        # Bias Analysis Section
        if bias_analysis:
            html += self._generate_bias_section(bias_analysis)
        
        # Sample Explanations Section
        if sample_explanations:
            html += self._generate_explanations_section(sample_explanations)
        
        # Footer
        html += """
        <div class="footer">
            <p>Generated by Explainable AI System | Promoting Transparent & Trustworthy AI</p>
        </div>
    </div>
</body>
</html>"""
        
        return html
    
    def _generate_metrics_section(self, metrics: Dict) -> str:
        """Generate model metrics section."""
        return f"""
        <div class="card">
            <h2>📊 Model Performance</h2>
            <div class="metrics-grid">
                <div class="metric-box">
                    <div class="metric-value">{metrics.get('accuracy', 0):.1%}</div>
                    <div class="metric-label">Accuracy</div>
                </div>
                <div class="metric-box">
                    <div class="metric-value">{metrics.get('precision', 0):.1%}</div>
                    <div class="metric-label">Precision</div>
                </div>
                <div class="metric-box">
                    <div class="metric-value">{metrics.get('recall', 0):.1%}</div>
                    <div class="metric-label">Recall</div>
                </div>
                <div class="metric-box">
                    <div class="metric-value">{metrics.get('f1_score', 0):.1%}</div>
                    <div class="metric-label">F1 Score</div>
                </div>
                <div class="metric-box">
                    <div class="metric-value">{metrics.get('roc_auc', 0):.3f}</div>
                    <div class="metric-label">ROC AUC</div>
                </div>
            </div>
        </div>
"""
    
    def _generate_feature_importance_section(self, importance: pd.DataFrame) -> str:
        """Generate feature importance section."""
        rows = ""
        max_importance = importance['importance_normalized'].max() if len(importance) > 0 else 1
        
        for _, row in importance.head(15).iterrows():
            bar_width = (row['importance_normalized'] / max_importance) * 100
            rows += f"""
                <tr>
                    <td>{row['feature']}</td>
                    <td>
                        <div class="bar">
                            <div class="bar-fill" style="width: {bar_width}%"></div>
                        </div>
                    </td>
                    <td>{row['importance_normalized']:.1%}</td>
                </tr>
"""
        
        return f"""
        <div class="card">
            <h2>🎯 Feature Importance</h2>
            <p>Top features contributing to model predictions:</p>
            <table>
                <thead>
                    <tr>
                        <th>Feature</th>
                        <th>Importance</th>
                        <th>Score</th>
                    </tr>
                </thead>
                <tbody>
                    {rows}
                </tbody>
            </table>
        </div>
"""
    
    def _generate_bias_section(self, bias_analysis: Dict) -> str:
        """Generate bias analysis section."""
        summary = bias_analysis.get('summary', {})
        status = summary.get('overall_fairness_status', 'UNKNOWN')
        status_class = 'status-fair' if status == 'FAIR' else 'status-bias'
        
        recommendations_html = ""
        for rec in bias_analysis.get('recommendations', [])[:5]:
            recommendations_html += f"<li>{rec}</li>"
        
        return f"""
        <div class="card">
            <h2>⚖️ Fairness & Bias Analysis</h2>
            <p>Status: <span class="{status_class}">{status}</span></p>
            <p>Attributes Analyzed: {summary.get('total_attributes_analyzed', 0)}</p>
            <p>Disparities Found: {summary.get('total_disparities_found', 0)}</p>
            
            <h3 style="margin-top: 20px;">Recommendations</h3>
            <ul style="margin-left: 20px;">
                {recommendations_html}
            </ul>
        </div>
"""
    
    def _generate_explanations_section(self, explanations: List[Dict]) -> str:
        """Generate sample explanations section."""
        explanations_html = ""
        
        for i, exp in enumerate(explanations[:3], 1):
            positive_factors = ""
            for factor in exp.get('top_positive', [])[:3]:
                positive_factors += f"<li class='positive'>+{factor['feature']}: {factor['shap_value']:.3f}</li>"
            
            negative_factors = ""
            for factor in exp.get('top_negative', [])[:3]:
                negative_factors += f"<li class='negative'>{factor['feature']}: {factor['shap_value']:.3f}</li>"
            
            explanations_html += f"""
            <div class="explanation-box">
                <h4>Sample {i}</h4>
                <p><strong>Prediction Contribution:</strong> {exp.get('prediction_contribution', 0):.3f}</p>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px;">
                    <div>
                        <strong>Increasing Factors:</strong>
                        <ul>{positive_factors}</ul>
                    </div>
                    <div>
                        <strong>Decreasing Factors:</strong>
                        <ul>{negative_factors}</ul>
                    </div>
                </div>
            </div>
"""
        
        return f"""
        <div class="card">
            <h2>🔬 Sample Explanations</h2>
            <p>Individual prediction explanations showing key contributing factors:</p>
            {explanations_html}
        </div>
"""
    
    def export_json(
        self,
        results: Dict[str, Any],
        filename: str = None
    ) -> str:
        """
        Export results to JSON.
        
        Args:
            results: Results dictionary.
            filename: Output filename.
            
        Returns:
            Path to exported file.
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"explainability_results_{timestamp}.json"
        
        filepath = self.output_dir / filename
        
        # Convert numpy types to Python types
        def convert_types(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(item) for item in obj]
            return obj
        
        results_converted = convert_types(results)
        
        with open(filepath, 'w') as f:
            json.dump(results_converted, f, indent=2, default=str)
        
        logger.info(f"JSON export saved to {filepath}")
        return str(filepath)


# Import numpy for type conversion
import numpy as np
