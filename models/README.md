# Model Files

This directory stores trained model files.

## Saved Models

When you train a model using the pipeline, it can be saved here:

```python
from src.pipeline import ExplainableAIPipeline

pipeline = ExplainableAIPipeline()
# ... train model ...
pipeline.save('models/credit_model.pkl')
```

## Loading Models

```python
pipeline = ExplainableAIPipeline()
pipeline.load('models/credit_model.pkl')
```

## Model Format

Models are saved as pickle files containing:
- Trained XGBoost model
- Model metadata (parameters, feature names)
- Training timestamp

## Note

Model files (*.pkl, *.joblib) are ignored by git to prevent large binary files in the repository.
