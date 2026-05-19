from pycaret.datasets import get_data

# Load Titanic dataset
df = get_data('titanic')

# Save dataset locally
df.to_csv("data/titanic.csv", index=False)

print("Dataset saved successfully!")