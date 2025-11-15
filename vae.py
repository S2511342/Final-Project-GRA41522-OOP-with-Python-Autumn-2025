import math
from abc import ABC, abstractmethod
import tensorflow as tf
from tensorflow.keras import layers
from losses import kl_divergence, log_diag_mvn


class Bicoder(layers.Layer, ABC):
    """BiCoder is the superclass for encoder and decoder。"""

    def __init__(self, name="bicoder", **kw):
        super().__init__(name=name, **kw)

    @abstractmethod
    def call(self, *args, **kw):
        raise NotImplementedError


class Encoder(Bicoder):
    """q(z|x)"""

    def __init__(self, net, latent_dim, name="encoder", **kw):
        super().__init__(name=name, **kw)
        self.net = net
        self.latent_dim = latent_dim

    def reparameterize(self, mu, log_var):
        eps = tf.random.normal(tf.shape(mu), dtype=mu.dtype)    # Gaussian noise ε ~ N(0, I)
        return mu + tf.exp(0.5 * log_var) * eps                 # z = μ + σ * ε

    @tf.function
    def call(self, x):
        out = self.net(x)
        mu, log_var = tf.split(out, 2, axis=-1)
        z = self.reparameterize(mu, log_var)
        return mu, log_var, z


class Decoder(Bicoder):
    """p(x|z)"""

    def __init__(self, net, fixed_sigma = 0.75, name="decoder", **kw):
        super().__init__(name=name, **kw)
        self.net = net
        self.fixed_sigma = fixed_sigma

    @tf.function
    def call(self, z):
        mu = self.net(z)
        return mu


class VAE(tf.keras.Model):
    """The main class of Variational Autoencoder"""

    def __init__(self, encoder, decoder, name="vae", **kw):
        super().__init__(name=name, **kw)
        self.encoder = encoder
        self.decoder = decoder

    @tf.function
    def call(self, x):
        # from x -> z -> mu
        mu_z, log_var_z, z = self.encoder(x)
        mu_x = self.decoder(z)

        # calculate the red part: log p(x|z)
        fixed_sigma = 0.75
        log_sigma = math.log(fixed_sigma)
        log_px_z = log_diag_mvn(x, mu_x, log_sigma)

        # calculate the blue part: KL
        kl = kl_divergence(mu_z, log_var_z)
        #calculate the loss
        elbo = tf.reduce_mean(log_px_z - kl)
        loss = -elbo

        return loss

# The Train function is given in utils.py
    @tf.function
    def train(self, x, optimizer):
        with tf.GradientTape() as tape:
            loss = self.call(x)
        gradients = tape.gradient(loss, self.trainable_variables)
        optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        return loss