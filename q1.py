import tensorflow as tf;
from tensorflow.keras import layers,models

train_dataset = tf.keras.utils.image_dataset_from_directory(
    "MNIST",
    image_size=(28, 28),
    color_mode="grayscale",
    batch_size=32,
    shuffle=True,
    validation_split=0.2,
    subset="training",
    seed=42
)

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

train_dataset = train_dataset.map(
    lambda x, y: (normalization(x), y)
)

test_dataset = test_dataset.map(
    lambda x, y: (normalization(x), y)
)

model = models.Sequential([
    layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(28, 28, 1)
    ),
    layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(
        64,
        (3,3),
        activation="relu",
    ),
    layers.Conv2D(
        64,
        (3,3),
        activation="relu",
    ),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu",kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(train_dataset,validation_data=test_dataset,epochs=5)
model.save("mnist_cnn.keras")