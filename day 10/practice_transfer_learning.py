import tensorflow as tf

# MobileNetV2 load karo
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights='imagenet'
)

# Architecture dekho
base_model.summary()

# Freeze karo - taake pehle se seekha hua knowledge kharab na ho
base_model.trainable = False
print("Trainable layers:", len(base_model.trainable_weights))

# Apna classification head add karo
model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.summary()
print("Practice 1 Done!")