
# a. Import required libraries
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models

# b. Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize the images
x_train = x_train / 255.0
x_test = x_test / 255.0

# Flatten images into 784 values
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# Use digit 0 as normal data
normal_train = x_train[y_train == 0]
normal_test = x_test[y_test == 0]

# c. Define Encoder
encoder = models.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(128, activation='relu'),
    layers.Dense(32, activation='relu')
])

# d. Define Decoder
decoder = models.Sequential([
    layers.Input(shape=(32,)),
    layers.Dense(128, activation='relu'),
    layers.Dense(784, activation='sigmoid')
])

# Combine Encoder and Decoder
autoencoder = models.Sequential([encoder, decoder])

# e. Compile the model
autoencoder.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# Train using normal images only
autoencoder.fit(
    normal_train, normal_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1
)

# Predict reconstructed images
reconstructed = autoencoder.predict(normal_test)

# Calculate reconstruction error
error = np.mean((normal_test - reconstructed) ** 2, axis=1)

# Set anomaly threshold
threshold = np.percentile(error, 95)

print("Anomaly Threshold:", threshold)

# Detect anomalies in test data
all_reconstructed = autoencoder.predict(x_test)
all_error = np.mean((x_test - all_reconstructed) ** 2, axis=1)

predictions = all_error > threshold

print("Total Anomalies Detected:", np.sum(predictions))

# Display original and reconstructed image
plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(x_test[0].reshape(28, 28), cmap='gray')
plt.title("Original Image")

plt.subplot(1, 2, 2)
plt.imshow(all_reconstructed[0].reshape(28, 28), cmap='gray')
plt.title("Reconstructed Image")

plt.show()