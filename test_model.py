import tensorflow as tf

from model import create_model

model = create_model()

model.summary()

sample_input = tf.random.uniform((1, 224, 224, 3))

prediction = model(sample_input, training=False)

print("Output shape:", prediction.shape)
print("Predicted class:", tf.argmax(prediction, axis=1).numpy())