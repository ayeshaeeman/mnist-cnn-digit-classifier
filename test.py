import tensorflow as tf
from tensorflow.keras import layers,models

model = tf.keras.models.load_model("mnist_cnn.keras")

test_dataset = tf.keras.utils.image_dataset_from_directory(
    "MNIST",
    image_size=(28, 28),
    color_mode="grayscale",
    batch_size=32,
    shuffle=True,
    validation_split=0.2,
    subset="validation",
    seed=42
)

normalization = tf.keras.layers.Rescaling(1./255)

test_dataset = test_dataset.map(
    lambda x, y: (normalization(x), y)
)

loss, accuracy = model.evaluate(test_dataset)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy)