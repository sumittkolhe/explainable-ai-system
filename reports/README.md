# Generated Reports

This directory contains auto-generated explainability reports.

## Report Types

### HTML Reports
Comprehensive visual reports including:
- Model performance metrics
- Feature importance charts
- Bias analysis results
- Sample explanations

### JSON Exports
Machine-readable results for integration with other systems.

## Viewing Reports

HTML reports can be opened in any web browser:

```bash
# Windows
start reports/explainability_report_*.html

# Mac
open reports/explainability_report_*.html

# Linux
xdg-open reports/explainability_report_*.html
```

## Note

Report files are ignored by git to keep the repository clean.
Generate fresh reports by running the pipeline.
