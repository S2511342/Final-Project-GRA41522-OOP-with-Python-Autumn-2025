import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
import numpy as np

"""
Encoder and decoder networks for black and white images.
Both encoder and decoder are MLP models with one hidden
layer. The output of the encoder are the parameters
of the Gaussian distribution, while the output of the
decoder is only the mu parameter the Gaussian distribution
as we treat sigma=0.75 as known to make thigs easier
"""
# 黑白MNIST的潜在维度
latent_dim_bw = 20
input_shape_bw = (28*28,)
units_bw = 400
activation_bw = 'relu'

# Gaussian Encoder for vectorized images
encoder_mlp = Sequential([
    layers.InputLayer(input_shape=input_shape_bw),
    layers.Dense(units_bw, activation=activation_bw),
    layers.Dense(2 * latent_dim_bw),
])

# Gaussian Decoder for B&W images
decoder_mlp = Sequential([
    layers.InputLayer(input_shape=(latent_dim_bw,)),
    layers.Dense(units_bw, activation=activation_bw),
    layers.Dense(28*28),  # 输出784维
])

"""
Encoder and decoder networks for the color MNIST images. 
Both architectures are based on convolutional neural networks.
The output of the encoder are the parameters of the Gaussian 
distribution, while the output of the decoder is the mu parameter 
of the Gaussian distribution. Note that we are assuming a fixed
standard deviation of 0.75
"""
# 彩色MNIST的潜在维度（与黑白MNIST不同！）
latent_dim_color = 50
input_shape_color = (28, 28, 3)
filters_color = 32
kernel_size_color = 3
strides_color = 2
activation_color = 'relu'

# Encoder for color images
encoder_conv = Sequential([
    layers.InputLayer(input_shape=input_shape_color),
    layers.Conv2D(
        filters=filters_color, kernel_size=kernel_size_color, strides=strides_color,
        activation=activation_color, padding='same'),
    layers.Conv2D(
        filters=2*filters_color, kernel_size=kernel_size_color, strides=strides_color,
        activation=activation_color, padding='same'),
    layers.Conv2D(
        filters=4*filters_color, kernel_size=kernel_size_color, strides=strides_color,
        activation=activation_color, padding='same'),
    layers.Flatten(),
    layers.Dense(2 * latent_dim_color)  # 使用彩色MNIST的潜在维度
])

# Decoder for color images
target_shape_color = (4, 4, 128)
channel_out_color = 3
units_color = np.prod(target_shape_color)

decoder_conv = Sequential([
    layers.InputLayer(input_shape=(latent_dim_color,)),
    layers.Dense(units=units_color, activation=activation_color),
    layers.Reshape(target_shape=target_shape_color),
    layers.Conv2DTranspose(
        filters=2*filters_color, kernel_size=kernel_size_color, strides=2,
        padding='same', output_padding=0, activation=activation_color),
    layers.Conv2DTranspose(
        filters=filters_color, kernel_size=kernel_size_color, strides=2,
        padding='same', output_padding=1, activation=activation_color),
    layers.Conv2DTranspose(
        filters=channel_out_color, kernel_size=kernel_size_color, strides=2,
        padding='same', output_padding=1),
    layers.Activation('linear', dtype='float32'),
])