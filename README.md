****Pneumonia Detector (CNN Deep Learning Project)****

A deep learning project that detects pneumonia from chest X-ray images using a Convolutional Neural Network (CNN) built with TensorFlow and Keras.

The model classifies images into:

        Normal
        Pneumonia


**Project Overview**

This project uses a CNN architecture with batch normalization, dropout, and global average pooling to improve accuracy and reduce overfitting. It is trained on chest X-ray images and can predict whether a patient has pneumonia or not.

**Model Architecture**

      Conv2D (32 → 64 → 128 → 256 filters)
      Batch Normalization
      MaxPooling2D
      Dropout (regularization)
      GlobalAveragePooling2D
      Dense (128 neurons, L2 regularization)
      Output: Sigmoid (binary classification)


**Dataset Structure**

                
                chest_xray/
                │── train/
                │   ├── NORMAL/
                │   ├── PNEUMONIA/
                │
                │── test/
                │   ├── NORMAL/
                │   ├── PNEUMONIA/
                │
                │── val/
                    ├── NORMAL/
                    ├── PNEUMONIA/



** Image Preprocessing**

    Resize images to 150 × 150
    Normalize pixel values (1./255)
    Data Augmentation:
    Rotation
    Zoom
    Horizontal flip


**Evaluation**

The model is evaluated using:

    Accuracy
    Loss
    Validation accuracy

