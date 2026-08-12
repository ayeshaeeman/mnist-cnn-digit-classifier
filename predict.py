import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array
#import matplotlib.pyplot as plt

model = tf.keras.models.load_model("mnist_cnn.keras")

image = load_img(
    "testing_data/three.jpeg",
    color_mode="grayscale",
    target_size=(28, 28)
)

image = img_to_array(image)

image = image / 255.0

image = tf.expand_dims(image, axis=0)

prediction = model.predict(image)

predicted_digit = tf.argmax(prediction[0]).numpy()


#plt.imshow(image[0, :, :, 0], cmap="gray")
#plt.axis("off")
#plt.show()

print("Predicted digit:", predicted_digit)