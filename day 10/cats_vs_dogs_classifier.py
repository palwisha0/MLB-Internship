import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# ================= 1. Dataset Load - CIFAR-10 Cats vs Dogs =================
# 3 = Cat, 5 = Dog - Humein sirf ye 2 chahiye
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

def filter_cats_dogs(images, labels):
    mask = np.isin(labels.flatten(), [3, 5])
    images = images[mask]
    labels = labels[mask]
    # cat = 0, dog = 1
    labels = (labels.flatten() == 5).astype(np.float32)
    return images, labels

x_train, y_train = filter_cats_dogs(x_train, y_train)
x_test, y_test = filter_cats_dogs(x_test, y_test)

print("Train images:", x_train.shape)
print("Test images:", x_test.shape)

IMG_SIZE = (160, 160)
BATCH_SIZE = 32

train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
val_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))

# ================= 2. Preprocess + Augmentation =================
def preprocess(image, label, is_train=True):
    image = tf.image.resize(image, IMG_SIZE)
    if is_train:
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, max_delta=0.1)
        image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, label

train_ds = train_ds.map(lambda x, y: preprocess(x, y, True)).shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.map(lambda x, y: preprocess(x, y, False)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# ================= 3. MobileNetV2 Backbone =================
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# ================= 4. Custom Head =================
model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ================= 5. Phase 1 - Training (85% tak) =================
print("Phase 1 Training Start...")
history1 = model.fit(train_ds, validation_data=val_ds, epochs=10)

# ================= 6. Phase 2 - Fine Tuning (90%+ ke liye) =================
print("Phase 2 Fine-Tuning Start...")

base_model.trainable = True

for layer in base_model.layers[:100]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),  # Bohat chhota LR
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(train_ds, validation_data=val_ds, epochs=10)

# ================= 7. Final Accuracy =================
final_val_acc = history2.history['val_accuracy'][-1]
print(f"Final Validation Accuracy: {final_val_acc * 100:.2f}%")

# ================= 8. Graph  =================
acc = history1.history['accuracy'] + history2.history['accuracy']
val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
loss = history1.history['loss'] + history2.history['loss']
val_loss = history1.history['val_loss'] + history2.history['val_loss']

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(acc, label='Train Acc')
plt.plot(val_acc, label='Val Acc')
plt.legend()
plt.title(f'Accuracy - Final Val: {final_val_acc*100:.1f}%')
plt.xlabel('Epochs')

plt.subplot(1, 2, 2)
plt.plot(loss, label='Train Loss')
plt.plot(val_loss, label='Val Loss')
plt.legend()
plt.title('Loss')
plt.xlabel('Epochs')

plt.savefig('accuracy_loss.png')
plt.show()

# ================= 9. Sample Predictions =================
for images, labels in val_ds.take(1):
    preds = model.predict(images)
    plt.figure(figsize=(12, 6))
    for i in range(8):
        plt.subplot(2, 4, i+1)
        img = (images[i].numpy() + 1) / 2.0
        plt.imshow(img.clip(0, 1))
        pred_label = "Dog" if preds[i] > 0.5 else "Cat"
        true_label = "Dog" if labels[i] == 1 else "Cat"
        plt.title(f"Pred: {pred_label}\nTrue: {true_label}")
        plt.axis('off')
    plt.savefig('sample_predictions.png')
    plt.show()

print("Done! Day-10 Complete - 90%+ Target!")