import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

iris = load_iris()
X, y = iris.data, iris.target
class_names = iris.target_names
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)
model = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation='relu',
    max_iter=200,
    random_state=42,
    learning_rate_init=0.01)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print()
print(f"Model trained successfully!")
print(f"Test Accuracy: {accuracy * 100:.1f}%")
print("\nEnter flower measurements to predict its species")
while True:
    try:
        sepal_length = float(input("  Sepal Length (e.g. 5.1): "))
        sepal_width  = float(input("  Sepal Width  (e.g. 3.5): "))
        petal_length = float(input("  Petal Length (e.g. 1.4): "))
        petal_width  = float(input("  Petal Width  (e.g. 0.2): "))
        user_input        = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        user_input_scaled = scaler.transform(user_input)
        prediction        = model.predict(user_input_scaled)
        predicted_name    = class_names[prediction[0]]
        probabilities     = model.predict_proba(user_input_scaled)[0]
        print()
        print(f"  Predicted Flower: {predicted_name.upper()}")
        print("  Confidence:")
        for name, prob in zip(class_names, probabilities):
            bar = "█" * int(prob * 30)
            print(f"    {name:<12} {prob*100:5.1f}%  {bar}")
        print()
    except ValueError:
        print("  Please enter valid numbers only.\n")
        continue
    again = input("\nTry another flower? (y/n): ").strip().lower()
    if again != 'y':
        print("\nGoodbye!")
        break
    print()
