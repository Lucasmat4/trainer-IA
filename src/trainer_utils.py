"""Shared helpers for the transfer-learning notebook.

Groups the operations that were previously copy-pasted across notebook cells:
listing/loading images, building the train/val/test tensors, assembling and
compiling models, plotting training histories and reporting test metrics.
"""

import os
import random

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras.applications.imagenet_utils import preprocess_input
from keras.layers import Activation, Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from keras.models import Model, Sequential
from keras.preprocessing import image

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')
TARGET_SIZE = (224, 224)

LOSS = 'categorical_crossentropy'
OPTIMIZER = 'adam'
METRICS = ['accuracy']
BATCH_SIZE = 128
EPOCHS = 10


def list_images(root, extensions=IMAGE_EXTENSIONS):
    """Return the paths of every image below ``root``."""
    return [
        os.path.join(dirpath, filename)
        for dirpath, _, filenames in os.walk(root)
        for filename in filenames
        if os.path.splitext(filename)[1].lower() in extensions
    ]


def list_categories(root, exclude=()):
    """Return the class directories below ``root``, skipping ``exclude`` names."""
    excluded = {os.path.join(root, name) for name in exclude}
    return [
        path for path in [entry[0] for entry in os.walk(root) if entry[0]][1:]
        if path not in excluded
    ]


def load_image(path, target_size=TARGET_SIZE):
    """Load an image and return it along with its preprocessed input vector."""
    img = image.load_img(path, target_size=target_size)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    return img, preprocess_input(x)


def load_dataset(root, exclude=(), shuffle=True):
    """Load every image below ``root`` into a list of ``{'x', 'y'}`` samples."""
    categories = list_categories(root, exclude)
    data = []
    for label, category in enumerate(categories):
        for img_path in list_images(category):
            _, x = load_image(img_path)
            data.append({'x': np.array(x[0]), 'y': label})
    if shuffle:
        random.shuffle(data)
    return data, categories


def image_strip(root, count=8, target_size=TARGET_SIZE):
    """Concatenate ``count`` random images from ``root`` side by side."""
    paths = list_images(root)
    sample = [random.choice(paths) for _ in range(count)]
    images = [image.load_img(path, target_size=target_size) for path in sample]
    return np.concatenate([np.asarray(img) for img in images], axis=1)


def split_dataset(data, train_split=0.7, val_split=0.15):
    """Split samples into train / validation / test lists."""
    idx_val = int(train_split * len(data))
    idx_test = int((train_split + val_split) * len(data))
    return data[:idx_val], data[idx_val:idx_test], data[idx_test:]


def to_tensors(samples, num_classes):
    """Turn samples into a normalized image tensor and one-hot label tensor."""
    x = np.array([sample['x'] for sample in samples]).astype('float32') / 255.
    y = keras.utils.to_categorical([sample['y'] for sample in samples], num_classes)
    return x, y


def prepare_splits(data, num_classes, train_split=0.7, val_split=0.15):
    """Split samples and convert each split into training-ready tensors."""
    splits = split_dataset(data, train_split, val_split)
    return [to_tensors(split, num_classes) for split in splits]


def describe_splits(data, num_classes, x_train, y_train, x_val, x_test):
    print("finished loading %d images from %d categories" % (len(data), num_classes))
    print("train / validation / test split: %d, %d, %d" % (len(x_train), len(x_val), len(x_test)))
    print("training data shape: ", x_train.shape)
    print("training labels shape: ", y_train.shape)


def compile_model(model, loss=LOSS, optimizer=OPTIMIZER, metrics=None):
    """Compile a model with the hyperparameters shared by both networks."""
    model.compile(loss=loss, optimizer=optimizer, metrics=metrics or list(METRICS))
    return model


def fit_model(model, x_train, y_train, x_val, y_val, batch_size=BATCH_SIZE, epochs=EPOCHS):
    """Train a model with the hyperparameters shared by both networks."""
    return model.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(x_val, y_val),
    )


def build_scratch_cnn(input_shape, num_classes, filters=32, kernel_size=(3, 3), pool_size=(2, 2)):
    """Build the baseline convolutional network trained from scratch."""
    model = Sequential()
    for block in range(4):
        conv_kwargs = {'input_shape': input_shape} if block == 0 else {}
        model.add(Conv2D(filters, kernel_size, **conv_kwargs))
        model.add(Activation('relu'))
        model.add(MaxPooling2D(pool_size=pool_size))
        if block % 2 == 1:
            model.add(Dropout(0.25))

    model.add(Flatten())
    model.add(Dense(256))
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes))
    model.add(Activation('softmax'))
    return model


def replace_classifier(base_model, num_classes):
    """Copy ``base_model`` up to its second to last layer and add a new softmax."""
    out = Dense(num_classes, activation='softmax')(base_model.layers[-2].output)
    return Model(base_model.input, out)


def freeze_all_but_last(model):
    """Freeze every layer except the final one."""
    for layer in model.layers[:-1]:
        layer.trainable = False
    model.layers[-1].trainable = True
    return model


def plot_histories(histories, figsize=(16, 4)):
    """Plot validation loss and accuracy for one or more training histories."""
    fig = plt.figure(figsize=figsize)
    loss_ax = fig.add_subplot(121)
    accuracy_ax = fig.add_subplot(122)

    for history in histories:
        loss_ax.plot(history.history["val_loss"])
        accuracy_ax.plot(history.history["val_accuracy"])

    loss_ax.set_title("validation loss")
    accuracy_ax.set_title("validation accuracy")
    accuracy_ax.set_ylim(0, 1)
    for ax in (loss_ax, accuracy_ax):
        ax.set_xlabel("epochs")

    plt.show()
    return fig


def report_test_metrics(model, x_test, y_test):
    """Evaluate a model on the test set and print loss and accuracy."""
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print('Test loss:', loss)
    print('Test accuracy:', accuracy)
    return loss, accuracy
