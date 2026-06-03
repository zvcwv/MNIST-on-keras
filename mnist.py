from keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train.shape, y_train.shape, X_test.shape, y_test.shape

import matplotlib.pyplot as plt
# Покажем первые 5 картинок из обучающего набора
fig, ax = plt.subplots(1, 5, figsize=(15, 10))

for i in range(5):
    ax[i].imshow(X_train[i], cmap='gray')
    ax[i].set_title(f'Цифра: {y_train[i]}')
    ax[i].axis('off')
    
plt.show()