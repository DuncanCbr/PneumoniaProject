import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import Precision, Recall
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import dataCenter




def berty():

    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(256, 256, 1)),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2)),

        Conv2D(64, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2)),

        Conv2D(128, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2)),

        Conv2D(256, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2)),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(2, activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=0.0001),
                                loss='categorical_crossentropy',
                                 metrics=['accuracy'])
    return model

def build_model(type):

    if type == 'train':
        dataCenter.balance_with_symlinks('./chest_Xray/train', './chest_Xray/train_balanced')
        train_gen, val_gen = dataCenter.getDataGenerator('train_balanced')
        try:
            cnn_model = tf.keras.models.load_model("save/10epoch4conv4dense.h5")
        except:
            cnn_model = berty()

        cnn_model.compile(optimizer=Adam(learning_rate=0.0001),
                            loss='categorical_crossentropy',
                            metrics=['accuracy', Precision(), Recall()])
        early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        history = cnn_model.fit(train_gen, validation_data=val_gen, epochs=10, callbacks=[early_stop])
        cnn_model.save("save/10epoch4conv4dense.h5")
        return cnn_model, history
    else:
        test_gen = dataCenter.getDataGenerator(type)
        cnn_model = tf.keras.models.load_model("save/10epoch4conv4dense.h5")

        cnn_model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy', Precision(), Recall()])
        predict =  cnn_model.predict(test_gen)
        predict_labels = np.argmax(predict, axis=1)
        true_labels = test_gen.classes 

        cm = confusion_matrix(true_labels, predict_labels)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=test_gen.class_indices.keys())
        disp.plot(cmap=plt.cm.Blues)
        plt.title('Matrice de Confusion: 10 epoch 4 conv 4 dense')
        plt.show()

        history = cnn_model.evaluate(test_gen)
        return cnn_model, predict, history




if __name__ == '__main__':
    build_model('test')


