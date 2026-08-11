import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import requests
import time
from icrawler.builtin import BingImageCrawler
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image_dataset_from_directory

classes = ['racket', 'shuttlecock', 'badminton court', 'badminton shoes', 'badminton player']
dataset_dir = 'custom_dataset'

import shutil
from PIL import Image

def download_images():
    if os.path.exists(dataset_dir):
        shutil.rmtree(dataset_dir, ignore_errors=True)
    os.makedirs(dataset_dir)
        
    for cls in classes:
        # underscores
        cls_dir = os.path.join(dataset_dir, cls.replace(' ', '_'))
        if not os.path.exists(cls_dir):
            os.makedirs(cls_dir)
            print(f"Downloading images for '{cls}' via ICrawler...")
            try:
                bing_crawler = BingImageCrawler(downloader_threads=4, storage={'root_dir': cls_dir})
                # Add strict logging suppression if possible, or just let it crawl
                import logging
                logging.getLogger().setLevel(logging.CRITICAL)
                bing_crawler.crawl(keyword=cls, filters=None, offset=0, max_num=35)
                
                # Verify and enforce RGB conversion on all downloaded images
                from PIL import Image
                count = 0
                for filename in os.listdir(cls_dir):
                    filepath = os.path.join(cls_dir, filename)
                    try:
                        im = Image.open(filepath)
                        im = im.convert('RGB')
                        im.save(filepath, 'JPEG')
                        count += 1
                    except Exception:
                        if os.path.exists(filepath):
                            os.remove(filepath)
                print(f"Verified {count} valid images for {cls}.")
            except Exception as e:
                print(f"Warning: Failed to fetch {cls} images. {e}")

def train_model():
    print("\nLoading dataset into TensorFlow pipeline...")
    try:
        train_dataset = image_dataset_from_directory(
            dataset_dir,
            image_size=(224, 224),
            batch_size=16,
            label_mode='categorical',
            validation_split=0.2,
            subset="training",
            seed=123
        )
        val_dataset = image_dataset_from_directory(
            dataset_dir,
            image_size=(224, 224),
            batch_size=16,
            label_mode='categorical',
            validation_split=0.2,
            subset="validation",
            seed=123
        )
        
        # Display the classes loaded alphabetically
        class_names = train_dataset.class_names
        print("Indexed Custom Classes:", class_names)
        
        # Preprocessing function specific to MobileNetV2
        preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input
        
        # Apply mapping
        train_dataset = train_dataset.map(lambda x, y: (preprocess_input(x), y)).cache().prefetch(buffer_size=tf.data.AUTOTUNE)
        val_dataset = val_dataset.map(lambda x, y: (preprocess_input(x), y)).cache().prefetch(buffer_size=tf.data.AUTOTUNE)

        print("\nBuilding Transfer Learning Topology (MobileNetV2 Base)...")
        base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
        base_model.trainable = False  # Freeze base weights
        
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.2)(x)
        predictions = Dense(len(class_names), activation='softmax')(x)
        
        model = Model(inputs=base_model.input, outputs=predictions)
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        print("\nTraining Custom Neural Network...")
        model.fit(train_dataset, validation_data=val_dataset, epochs=5)
        
        model.save('custom_model.h5')
        print("\nSaved custom_model.h5 successfully! Chatbot capabilities upgraded.")
        
    except Exception as e:
        print(f"Error during training: {e}")

if __name__ == '__main__':
    download_images()
    train_model()
