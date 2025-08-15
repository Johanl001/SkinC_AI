import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, Flatten, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import numpy as np

# --- Step 1: Define Your Data Directories ---
data_dir = 'C:/Users/dnitr/SkinC_Ai/dataset'  # Adjust this path to your dataset directory

# --- Step 2: Set up an ImageDataGenerator for preprocessing and augmentation ---
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# --- Step 3: Load the training and validation data from your folder ---
image_size = (224, 224)
batch_size = 32

train_generator = datagen.flow_from_directory(
    data_dir,
    target_size=image_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

validation_generator = datagen.flow_from_directory(
    data_dir,
    target_size=image_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# --- Step 4: Get class names ---
class_names = list(train_generator.class_indices.keys())
print("Found class names:", class_names)
print("Number of training images:", train_generator.samples)
print("Number of validation images:", validation_generator.samples)

# --- Step 5: Build the Model ---
base_model = ResNet50(
    include_top=False,
    weights='imagenet',
    input_shape=(224, 224, 3)
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(len(class_names), activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=predictions)

# --- Step 6: Compile and Train ---
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

epochs = 10
checkpoint_path = 'best_skinsense_model.h5'
checkpoint = ModelCheckpoint(checkpoint_path, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=validation_generator,
    callbacks=[checkpoint, early_stopping]
)

print("Model training complete.")