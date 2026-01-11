import tensorflow as tf
import keras
import random
import os  
import numpy as np
import seaborn as sns  
import matplotlib.pyplot as plt 
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from keras import layers, models
from keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix

def get_data(data_dir, labels, img_size):
    x = []
    y = []
    for label in labels:
        path = os.path.join(data_dir, label)
        class_num = labels.index(label)
        
        if not os.path.exists(path):
            print(f"Warnung: Pfad nicht gefunden: {path}")
            continue
            
        for img in os.listdir(path):
            if img.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                try:
                    image = Image.open(os.path.join(path, img))
                    image = image.convert('RGB')
                    
                    resized_img = image.resize((img_size, img_size))
                    resized_arr = np.array(resized_img)

                    x.append(resized_arr)
                    y.append(class_num)
                except Exception as e:
                    print(f"Fehler bei Bild {img}: {e}")
                    
    return (np.array(x, dtype=np.float32), np.array(y, dtype=np.int32))

img_size = 64

labels = [
    'Apple/Apple_Fresh', 'Apple/Apple_Rotten', 
    'Banana/Banana_Fresh', 'Banana/Banana_Rotten', 
    'Strawberry/Strawberry_Fresh', 'Strawberry/Strawberry_Rotten'
]
base_path = r"datasets/"
x, y = get_data(base_path, labels, img_size)

class_counts = [np.count_nonzero(y == i) for i in range(len(labels))]
print(class_counts)
print(sum(class_counts))

lb = LabelBinarizer()
y = lb.fit_transform(y)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, stratify=y, random_state=0
)

x_train = x_train / 255.0
x_test = x_test / 255.0

print("\nDaten erfolgreich vorbereitet:")
print(f"x_train Shape: {x_train.shape}")
print(f"y_train Shape: {y_train.shape}")
print(f"Test-Bilder: {len(x_test)}")


def add_layers(model):
    model.add(layers.Input(shape=(img_size, img_size, 3)))
    
    model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(keras.layers.Dropout(0.2))
    
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(keras.layers.Dropout(0.2))
    
    model.add(layers.Conv2D(128, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(keras.layers.Dropout(0.2))
    
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(6, activation='softmax'))

    return model

my_cnn_model = models.Sequential()
my_cnn_model = add_layers(my_cnn_model)

my_cnn_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss=keras.losses.CategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)

def scheduler(epoch, lr):
    if epoch < 10:
        return lr
    else:
        return lr * 0.9


callbacks = [
    EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
    ModelCheckpoint('best_fruit_model.keras', monitor='val_accuracy', save_best_only=True),
    keras.callbacks.LearningRateScheduler(scheduler)
]

print("\nStarte Training...")
history = my_cnn_model.fit(
    x_train, y_train,
    epochs=30,
    batch_size=32,
    validation_data=(x_test, y_test),
    callbacks=callbacks
)

# Visualisierung der Trainingshistorie
def plot_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend(loc='lower right')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.legend(loc='upper right')
    plt.show()

plot_history(history)

predictions = my_cnn_model.predict(x_test)
y_pred = np.argmax(predictions, axis=1)
y_true = np.argmax(y_test, axis=1)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=labels))

# Confusion Matrix visualisieren
plt.figure(figsize=(10,8))
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
plt.xlabel('Vorhergesagt')
plt.ylabel('Tatsächlich')
plt.show()

# Fehlentscheidungen anzeigen
def display_errors(x, y_true, y_pred, labels):
    errors = (y_pred != y_true)
    x_err = x[errors]
    y_true_err = y_true[errors]
    y_pred_err = y_pred[errors]
    
    num_show = min(len(x_err), 5)
    
    if num_show == 0:
        print("\nPerfekt! Keine Fehler im Test-Set gefunden.")
        return

    print(f"\nZeige {num_show} Fehlentscheidungen der KI:")
    plt.figure(figsize=(15, 5))
    for i in range(num_show):
        plt.subplot(1, num_show, i+1)
        plt.imshow(x_err[i])
        true_name = labels[y_true_err[i]].split('/')[-1]
        pred_name = labels[y_pred_err[i]].split('/')[-1]
        
        plt.title(f"Ist: {true_name}\nKI sagt: {pred_name}", color='red')
        plt.axis('off')
    plt.show()

display_errors(x_test, y_true, y_pred, labels)