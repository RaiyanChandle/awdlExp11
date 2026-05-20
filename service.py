import pandas as pd
import bentoml

from pycaret.classification import load_model, predict_model

# Load trained model
model = load_model("best_model")

@bentoml.service
class TitanicClassifier:

    @bentoml.api
    def predict(self, input_data: dict) -> dict:

        # Create dataframe with ALL required columns
        df = pd.DataFrame([{
            "PassengerId": input_data.get("PassengerId", 1),
            "Pclass": input_data.get("Pclass", 3),
            "Name": input_data.get("Name", "John Doe"),
            "Sex": input_data.get("Sex", "male"),
            "Age": input_data.get("Age", 22),
            "SibSp": input_data.get("SibSp", 1),
            "Parch": input_data.get("Parch", 0),
            "Ticket": input_data.get("Ticket", "A12345"),
            "Fare": input_data.get("Fare", 7.25),
            "Cabin": input_data.get("Cabin", "C85"),
            "Embarked": input_data.get("Embarked", "S")
        }])

        # Predict
        prediction = predict_model(model, data=df)

        # Extract prediction
        pred = prediction.iloc[0]["prediction_label"]

        return {
            "prediction": int(pred)
        }