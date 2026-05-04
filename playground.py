import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

iris = load_iris()
X, y = iris.data, iris.target
class_names = iris.target_names

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

model = MLPClassifier(hidden_layer_sizes=(16, 8), activation='relu',
                    max_iter=200, random_state=42, learning_rate_init=0.01)
model.fit(X_train, y_train)
y_pred   = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

plt.figure(figsize=(7, 5))
colors = ['red', 'green', 'blue']
for i, name in enumerate(class_names):
    mask = y == i
    plt.scatter(X[mask, 2], X[mask, 3], label=name, color=colors[i], alpha=0.7)
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.title("Iris — Petal Length vs Petal Width")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
species_counts = [np.sum(y == i) for i in range(3)]
plt.bar(class_names, species_counts, color=['red', 'green', 'blue'])
plt.xlabel("Species")
plt.ylabel("Count")
plt.title("How Many of Each Flower in Dataset")
plt.tight_layout()
plt.show()

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap='Blues')
plt.colorbar()
plt.xticks([0, 1, 2], class_names, rotation=15)
plt.yticks([0, 1, 2], class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix  |  Accuracy: {accuracy*100:.1f}%")
for i in range(3):
    for j in range(3):
        plt.text(j, i, cm[i, j], ha='center', va='center', fontsize=14,
                color='white' if cm[i, j] > 5 else 'black')
plt.tight_layout()
plt.show()