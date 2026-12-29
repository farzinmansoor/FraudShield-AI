
import sys
import platform
import numpy as np
import tensorflow as tf
import keras

from src.config import RANDOM_STATE


print("\nFraudShield AI - TensorFlow Environment Verification")
print("=" * 65)


# 1. System information
print("\nSystem Information:")

print("Python Version:", sys.version.split()[0])
print("Operating System:", platform.system())
print("Architecture:", platform.machine())
print("Processor:", platform.processor())


# 2. Library versions
print("\nLibrary Versions:")

print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("NumPy:", np.__version__)


# 3. Available devices
print("\nAvailable Physical Devices:")

devices = tf.config.list_physical_devices()

for device in devices:
    print(device)


# 4. CPU and GPU verification
cpus = tf.config.list_physical_devices("CPU")
gpus = tf.config.list_physical_devices("GPU")

print("\nCPU Devices:", len(cpus))
print("GPU Devices:", len(gpus))

if gpus:
    print("GPU acceleration available.")
else:
    print("TensorFlow will use CPU.")
    print("CPU is sufficient for this project.")


# 5. Set random seed
tf.keras.utils.set_random_seed(RANDOM_STATE)

print("\nRandom Seed:", RANDOM_STATE)


# 6. TensorFlow operation test
a = tf.constant([[1.0, 2.0], [3.0, 4.0]])

b = tf.constant([[5.0, 6.0], [7.0, 8.0]])

result = tf.matmul(a, b)

print("\nMatrix Multiplication Test:")

print(result.numpy())

expected = np.array([
    [19.0, 22.0],
    [43.0, 50.0]
])

assert np.allclose(result.numpy(), expected)

print("TensorFlow operation test passed!")


# 7. Create a small ANN for environment testing
model = tf.keras.Sequential([
    tf.keras.Input(shape=(17,)),

    tf.keras.layers.Dense(
        8,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nANN Test Architecture:")

model.summary()


# 8. Generate temporary test data
rng = np.random.default_rng(RANDOM_STATE)

X_dummy = rng.random(
    (100, 17)
).astype(np.float32)

y_dummy = rng.integers(
    0,
    2,
    size=100
).astype(np.float32)


# 9. Verify ANN training
print("\nStarting ANN Training Test...")

history = model.fit(
    X_dummy,
    y_dummy,
    epochs=2,
    batch_size=16,
    verbose=1
)

assert np.isfinite(
    history.history["loss"]
).all()

print("\nANN training test passed!")


# 10. Verify ANN prediction
predictions = model.predict(
    X_dummy[:5],
    verbose=0
)

print("\nSample ANN Predictions:")

print(predictions)

assert predictions.shape == (5, 1)

assert np.isfinite(predictions).all()

assert (
    (predictions >= 0)
    & (predictions <= 1)
).all()

print("\nANN prediction test passed!")


# 11. Completion summary
print("\n" + "=" * 65)

print("TensorFlow environment verified successfully!")

print("\nTensorFlow: READY")
print("Keras: READY")
print("Tensor Operations: PASSED")
print("ANN Training: PASSED")
print("ANN Prediction: PASSED")

print("\nTemporary test data used only.")

print("Actual project datasets remain unchanged.")

print("Test dataset remains untouched.")

print("\nReady for ANN development!")
