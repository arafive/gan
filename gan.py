
'''
Descrizione: GANs tutorial 

'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.datasets import mnist # i numeri scritti a mano
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Reshape
from tensorflow.keras.layers import Flatten
from tensorflow.keras.models import Sequential

os.chdir('/home/daniele/Ricerche/PhD_Genova')

work_dir = os.getcwd()
#%% Estraggo i dati

(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Plottiamo il primo dato
dato = 0
plt.imshow(X_train[dato])
plt.title(f'y_train[{dato}] è un {y_train[dato]}')
plt.show()
plt.close()

# Prendiamo per adesso solo un subset
soloZero = X_train[y_train==0]

# Vediamone alcuni
dato = [0,12,47]
for d in dato:
    plt.imshow(soloZero[d])
    plt.show()
    plt.close()
    
#%% Discriminatore
discriminator = Sequential()
discriminator.add(Flatten(input_shape=[28,28])) # perchè sono immagini
discriminator.add(Dense(150, activation='relu'))
discriminator.add(Dense(100, activation='relu'))
discriminator.add(Dense(1, activation='sigmoid')) # classificazione binaria

discriminator.compile(loss='binary_crossentropy', optimizer='adam')

#%% Generatore (assomiglia un po' al Decoder)
codingSize = 100 # < 28*28=784 ma non troppo

generator = Sequential()
generator.add(Dense(100, activation='relu', input_shape=[codingSize]))
generator.add(Dense(150, activation='relu'))
generator.add(Dense(784, activation='relu'))
generator.add(Reshape([28,28]))

# Non compiliamo il generatore perché è allenato solo
# attraverso il modello GAN

#%%
GAN = Sequential([generator, discriminator])
discriminator.trainable = False
# il discriminatore non deve essere allenato nella Fase 2

GAN.compile(loss='binary_crossentropy', optimizer='adam')

batch_size = 32

# my_data = X_train
my_data = soloZero

dataset = tf.data.Dataset.from_tensor_slices(my_data).shuffle(buffer_size=1000)

dataset = dataset.batch(batch_size, drop_remainder=True).prefetch(1)
epochs = 1000

#%% Training loop
generator, discriminator = GAN.layers

for epoch in range(epochs):
    print(f'Currently on Epoch {epoch+1}')
    i = 0
    
    for X_batch in dataset:
        i += 1
        
        if i%100 == 0:
            print(f'\t Currently on batch number {i} of {len(my_data)//batch_size}')
    
    # DISCRIMINATOR TRAINING PHASE
    noise = tf.random.normal(shape=[batch_size, codingSize])
    
    gen_images = generator(noise)
    
    X_fake_vs_real = tf.concat([gen_images, tf.dtypes.cast(X_batch, tf.float32)], axis=0)

    y1 = tf.constant([[0.0]]*batch_size + [[1.0]]*batch_size)

    discriminator.trainable = True
    discriminator.train_on_batch(X_fake_vs_real, y1)
    
    # GENERATOR TRAINING PHASE
    noise = tf.random.normal(shape=[batch_size, codingSize])
    y2 = tf.constant([[1.0]]*batch_size)
    discriminator.trainable = False
    GAN.train_on_batch(noise, y2)
    
#%%
noise = tf.random.normal(shape=[10, codingSize])
plt.imshow(noise)
plt.show()
plt.close()

images = generator(noise)
images.shape

plt.imshow(images[0])
plt.show()
plt.close()

# Mode Colapse
plt.imshow(images[1])
plt.show()
plt.close()


