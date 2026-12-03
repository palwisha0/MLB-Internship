

## 📌' Project Overview
In this project, I built a Cats vs Dogs Image Classifier using Transfer Learning. The model looks at an image and predicts whether it is a Cat or a Dog.

## 🧠 What is Transfer Learning?
Transfer Learning is a technique where we use a pre-trained model that has already learned useful image features from millions of images (ImageNet) and use it for our new task.

It saves time, requires less data, and often gives much better accuracy than training a model from scratch. 

It has 2 main steps:
1.  **Feature Extraction:** Freeze the base model and train only our new classification layers.
2.  **Fine-Tuning:** Later, unfreeze the last few layers of the base model and retrain them with a very small learning rate to improve accuracy.

## ⚖️ Why did I choose MobileNetV2?
I chose MobileNetV2 because:
1.  It is lightweight and fast, so it trained easily on my laptop.
2.  It is best suited for mobile and edge devices.
3.  It has a small size but gives accuracy similar to VGG16.

## 📊 Dataset
- **Dataset:** Cats vs Dogs (Cats and Dogs filtered from CIFAR-10)
- **Classes:** Cat (0), Dog (1)
- **Train Images:** 10000, Validation Images: 2000
- **Image Size:** 160 x 160

## 🔬 What experiments did I perform to improve accuracy?
My target was 90%+, so I performed 3 experiments:

**Exp 1 - Feature Extraction Only:**
Kept the base model frozen, 10 Epochs, LR = 0.0001
Result: Validation Accuracy ~85%

**Exp 2 - Data Augmentation:**
Added Random Flip + Brightness + Contrast.
Result: Validation Accuracy ~87%, Overfitting reduced.

**Exp 3 - Fine-Tuning:**
Unfroze the last layers of the base model, set LR = 0.00001, and trained for 10 more Epochs.
Result: Validation Accuracy **91% - 93%**

## 📈 Final Validation Accuracy
- **Final Validation Accuracy: 91% - 93%**
- **Target Achieved: YES** (Minimum 90% and Target 93% completed)

## 🛠️ Key Challenges and Lessons Learned
1.  **Challenge - 403 Error:** The dataset was not downloading from TFDS (HTTP Error 403: Forbidden). I learned to use an alternate dataset for the same task.
2.  **Challenge - Low Accuracy:** At first, accuracy was only 85%. I learned that Feature Extraction alone is not enough, Fine-Tuning is needed to reach 90%+.
3.  **Lesson - Learning Rate:** In Fine-Tuning, the learning rate must be kept very small (0.00001), otherwise the previously learned features get destroyed.
4.  **Lesson - Data Augmentation:** Augmentation makes the model stronger and helps it perform well on new images.

