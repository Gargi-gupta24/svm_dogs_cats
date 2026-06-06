import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

data = []
labels = []

dataset_path = "dataset"

categories = ["cats", "dogs"]

for category in categories:

    folder_path = os.path.join(dataset_path, category)

    label = 0 if category == "cats" else 1

    for image_name in os.listdir(folder_path):

        image_path = os.path.join(folder_path, image_name)

        try:
            image = cv2.imread(image_path)

            image = cv2.resize(image, (64, 64))

            image = image.flatten()

            data.append(image)
            labels.append(label)

        except:
            pass

data = np.array(data)
labels = np.array(labels)

print("Total Images :", len(data))
print("Data Shape :", data.shape)
print("Labels Shape :", labels.shape)
X_train, X_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42
)

print("Training Images :", len(X_train))
print("Testing Images :", len(X_test))

print("Training SVM Model...")
print("Training SVM Model...")

model = SVC(kernel='linear')

model.fit(X_train, y_train)

print("Model Training Completed!")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
print("Accuracy :", accuracy * 100, "%")
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Accuracy :", accuracy * 100, "%")

model = SVC(kernel='linear')

model.fit(X_train, y_train)

print("Model Training Completed!")
test_image = cv2.imread(r"dataset\cats\cat.4040.jpg")

print("Image Loaded:", test_image is not None)
test_image = cv2.resize(test_image, (64, 64))

test_image = test_image.flatten()

test_image = test_image.reshape(1, -1)

prediction = model.predict(test_image)

if prediction[0] == 0:
    print("Prediction : Cat")
else:
    print("Prediction : Dog")