from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import shutil


def balance_with_symlinks(src_dir, dest_dir):
    src_normal = Path(src_dir) / 'NORMAL'
    src_pneumonia = Path(src_dir) / 'PNEUMONIA'
    dest_normal = Path(dest_dir) / 'NORMAL'
    dest_pneumonia = Path(dest_dir) / 'PNEUMONIA'

    # Supprime les anciens liens si le dossier existe déjà
    if dest_normal.exists():
        shutil.rmtree(dest_normal)
    if dest_pneumonia.exists():
        shutil.rmtree(dest_pneumonia)

    # Recrée les dossiers vides
    dest_normal.mkdir(parents=True, exist_ok=True)
    dest_pneumonia.mkdir(parents=True, exist_ok=True)

    # Liste les images JPEG
    normal_images = list(src_normal.glob('*.jpeg'))
    pneumonia_images = list(src_pneumonia.glob('*.jpeg'))

    # Vérifie qu'on a bien des images dans les deux classes
    if len(normal_images) == 0 or len(pneumonia_images) == 0:
        raise ValueError("Un des dossiers (NORMAL ou PNEUMONIA) est vide ou introuvable.")

    # Équilibre les deux classes par duplication virtuelle
    max_samples = max(len(normal_images), len(pneumonia_images))
    extended_normal = (normal_images * ((max_samples // len(normal_images)) + 1))[:max_samples]
    extended_pneumonia = (pneumonia_images * ((max_samples // len(pneumonia_images)) + 1))[:max_samples]

    # Crée les liens symboliques
    for i, img in enumerate(extended_normal):
        os.symlink(img.resolve(), dest_normal / f'normal_{i}.jpeg')
    for i, img in enumerate(extended_pneumonia):
        os.symlink(img.resolve(), dest_pneumonia / f'pneumonia_{i}.jpeg')


def getDataGenerator(type, batch_size=32, target_size=(256, 256)):
    # Définition du chemin selon le type de dataset
    if 'train' in type:
        data_path = './chest_Xray/train_balanced'
        augment = True
    else:
        data_path = f'./chest_Xray/{type}'
        augment = False

    # Choix des options d'augmentation
    if augment:
        dataGen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=15,
            zoom_range=0.1,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
        )
    else:
        dataGen = ImageDataGenerator(rescale=1./255)

    # Générateur principal
    shuffle = False if type in ['val', 'test'] else True

    main_generator = dataGen.flow_from_directory(
        data_path,
        target_size=target_size,
        color_mode='grayscale',
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=shuffle
    )

    # Si on est en entraînement, retourne aussi la validation
    if 'train' in type:
        valGen = ImageDataGenerator(rescale=1./255)
        val_generator = valGen.flow_from_directory(
            './chest_Xray/val',
            target_size=target_size,
            color_mode='grayscale',
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
        return main_generator, val_generator
    else:
        return main_generator