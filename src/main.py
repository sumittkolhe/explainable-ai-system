"""
Explainable AI System - Main Entry Point
Command-line interface for running the explainable AI pipeline.
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import setup_logging, load_config
from src.data_preprocessing import (
    create_sample_credit_data,
    create_sample_medical_data,
    create_sample_hiring_data
)
from src.pipeline import ExplainableAIPipeline


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Explainable AI System for High-Risk Decision Making',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --demo credit
  python main.py --demo medical --samples 2000
  python main.py --data data.csv --target outcome
        """
    )
    
    parser.add_argument(
        '--demo',
        choices=['credit', 'medical', 'hiring'],
        help='Run demo with sample data (credit risk, medical diagnosis, or hiring)'
    )
    
    parser.add_argument(
        '--data',
        type=str,
        help='Path to CSV data file'
    )
    
    parser.add_argument(
        '--target',
        type=str,
        help='Target column name'
    )
    
    parser.add_argument(
        '--protected',
        nargs='+',
        help='Protected attribute columns for bias analysis'
    )
    
    parser.add_argument(
        '--samples',
        type=int,
        default=1000,
        help='Number of samples for demo data (default: 1000)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='reports',
        help='Output directory for reports'
    )
    
    parser.add_argument(
        '--no-report',
        action='store_true',
        help='Skip HTML report generation'
    )
    
    return parser.parse_args()


def run_demo(demo_type: str, n_samples: int, config: dict) -> dict:
    """
    Run demo with sample data.
    
    Args:
        demo_type: Type of demo ('credit', 'medical', 'hiring').
        n_samples: Number of samples.
        config: Configuration dictionary.
        
    Returns:
        Pipeline results.
    """
    print(f"\n{'='*60}")
    print(f"  EXPLAINABLE AI DEMO: {demo_type.upper()}")
    print(f"{'='*60}\n")
    
    # Generate sample data
    if demo_type == 'credit':
        data = create_sample_credit_data(n_samples)
        target = 'default'
        protected = ['gender']
        print("Scenario: Credit Risk Assessment")
        print("Predicting likelihood of loan default")
    elif demo_type == 'medical':
        data = create_sample_medical_data(n_samples)
        target = 'heart_disease'
        protected = ['gender', 'race']
        print("Scenario: Medical Diagnosis")
        print("Predicting heart disease risk")
    else:  # hiring
        data = create_sample_hiring_data(n_samples)
        target = 'hired'
        protected = ['gender', 'age']
        print("Scenario: Hiring Decision Support")
        print("Predicting hiring likelihood")
    
    print(f"\nDataset: {len(data)} samples, {len(data.columns)} features")
    print(f"Target: {target}")
    print(f"Protected attributes: {protected}\n")
    
    # Run pipeline
    pipeline = ExplainableAIPipeline(config)
    results = pipeline.run_full_pipeline(
        data=data,
        target=target,
        protected_attributes=protected,
        generate_report=True
    )
    
    # Print summary
    print_results_summary(results)
    
    return results


def print_results_summary(results: dict):
    """Print a summary of the pipeline results."""
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    
    # Training metrics
    if 'training' in results:
        metrics = results['training'].get('test_metrics', {})
        print(f"\n📊 Model Performance:")
        print(f"   Accuracy:  {metrics.get('accuracy', 0):.1%}")
        print(f"   Precision: {metrics.get('precision', 0):.1%}")
        print(f"   Recall:    {metrics.get('recall', 0):.1%}")
        print(f"   F1 Score:  {metrics.get('f1_score', 0):.1%}")
        print(f"   ROC AUC:   {metrics.get('roc_auc', 0):.3f}")
        
        # Top features
        importance = results['training'].get('feature_importance')
        if importance is not None and len(importance) > 0:
            print(f"\n🎯 Top 5 Features:")
            for _, row in importance.head(5).iterrows():
                print(f"   • {row['feature']}: {row['importance_normalized']:.1%}")
    
    # Bias analysis
    if 'bias' in results and results['bias']:
        summary = results['bias'].get('summary', {})
        status = summary.get('overall_fairness_status', 'UNKNOWN')
        print(f"\n⚖️ Fairness Status: {status}")
        
        if summary.get('biased_attributes'):
            print(f"   Biased attributes: {', '.join(summary['biased_attributes'])}")
        
        # Recommendations
        recommendations = results['bias'].get('recommendations', [])
        if recommendations:
            print(f"\n📋 Key Recommendations:")
            for rec in recommendations[:2]:
                print(f"   • {rec[:80]}...")
    
    # Report path
    if 'report_path' in results:
        print(f"\n📄 Report saved to: {results['report_path']}")
    
    print("\n" + "="*60 + "\n")


def main():
    """Main entry point."""
    args = parse_args()
    
    # Setup logging
    logger = setup_logging(log_level='INFO')
    
    print("\n" + "="*60)
    print("   EXPLAINABLE AI SYSTEM")
    print("   For High-Risk Decision Making")
    print("="*60 + "\n")
    
    # Load configuration
    config = load_config(args.config)
    
    if args.demo:
        # Run demo
        results = run_demo(args.demo, args.samples, config)
        
    elif args.data:
        # Load custom data
        import pandas as pd
        
        if not args.target:
            print("Error: --target is required when using --data")
            sys.exit(1)
        
        try:
            data = pd.read_csv(args.data)
        except Exception as e:
            print(f"Error loading data: {e}")
            sys.exit(1)
        
        pipeline = ExplainableAIPipeline(config)
        results = pipeline.run_full_pipeline(
            data=data,
            target=args.target,
            protected_attributes=args.protected,
            generate_report=not args.no_report
        )
        
        print_results_summary(results)
        
    else:
        # No arguments - show help and run default demo
        print("No arguments provided. Running credit risk demo...\n")
        print("Use --help for more options.\n")
        results = run_demo('credit', 1000, config)


if __name__ == '__main__':
    main()
