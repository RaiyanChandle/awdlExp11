import pandas as pd

from pycaret.classification import (
    setup,
    compare_models,
    save_model
)

# Load dataset
df = pd.read_csv("data/titanic.csv")

# Initialize PyCaret setup
clf = setup(
    data=df,
    target="Survived",
    session_id=123,
    log_experiment=True,
    experiment_name="titanic_automl"
)

# Compare all ML models automatically
best_model = compare_models()

# Save best model
save_model(best_model, "best_model")

print("Model training completed!")