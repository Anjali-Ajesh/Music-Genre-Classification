# train_classifier.py
import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras import layers, models

# Define paths
SPECTROGRAM_PATH = 'Data/spectrograms'
IMG_HEIGHT = 128
IMG_WIDTH = 128

def load_data(spectrogram_path):
    """
    Loads spectrogram images and their corresponding labels from the directory.
    """
    images = []
    labels = []
    genres = os.listdir(spectrogram_path)
    
    for genre in genres:
        genre_path = os.path.join(spectrogram_path, genre)
        if not os.path.isdir(genre_path):
            continue
            
        print(f"Loading images for genre: {genre}")
        for filename in os.listdir(genre_path):
            if filename.endswith('.png'):
                img_path = os.path.join(genre_path, filename)
                try:
                    img = Image.open(img_path).convert('RGB')
                    img = img.resize((IMG_WIDTH, IMG_HEIGHT))
                    images.append(np.array(img))
                    labels.append(genre)
                except Exception as e:
                    print(f"Error loading image {img_path}: {e}")
                    
    return np.array(images), np.array(labels)

def build_model(input_shape, num_classes):
    """
    Builds a CNN model for genre classification.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Rescaling(1./255),
        
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

if __name__ == '__main__':
    # 1. Load data
    print("Loading data...")
    images, labels = load_data(SPECTROGRAM_PATH)
    
    if len(images) == 0:
        print("No images loaded. Did you run preprocess_audio.py first?")
    else:
        # 2. Encode labels
        label_encoder = LabelEncoder()
        labels_encoded = label_encoder.fit_transform(labels)
        
        # 3. Split data
        X_train, X_test, y_train, y_test = train_test_split(
            images, labels_encoded, test_size=0.2, random_state=42, stratify=labels_encoded
        )
        
        print(f"Training data shape: {X_train.shape}")
        print(f"Test data shape: {X_test.shape}")
        
        # 4. Build and train model
        num_classes = len(label_encoder.classes_)
        model = build_model((IMG_HEIGHT, IMG_WIDTH, 3), num_classes)
        
        print("\n--- Model Summary ---")
        model.summary()
        
        print("\n--- Training Model ---")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=20, # Increase epochs for better performance
            batch_size=32
        )
        
        # 5. Evaluate model
        print("\n--- Evaluating Model ---")
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
        print(f'\nTest accuracy: {test_acc:.4f}')
