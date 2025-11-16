# train_vae.py  —— 满足题目 f) 四条要求的版本
import os
import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from mpl_toolkits.axes_grid1 import ImageGrid

from data_loader import DataLoader
from neural_networks import encoder_mlp, decoder_mlp, encoder_conv, decoder_conv, latent_dim_bw, latent_dim_color
from vae import Encoder, Decoder, VAE


def build_vae(dset):

    if dset == "mnist_bw":
        encoder_net = encoder_mlp
        decoder_net = decoder_mlp
        latent_dim = latent_dim_bw
    elif dset == "mnist_color":
        encoder_net = encoder_conv
        decoder_net = decoder_conv
        latent_dim = latent_dim_color
    else:
        raise ValueError

    encoder = Encoder(net=encoder_net, latent_dim=latent_dim)
    decoder = Decoder(net=decoder_net, fixed_sigma=0.75)
    return VAE(encoder, decoder)

# 1） Generate the grid. Directly use the code in utils to draw the grid.
def plot_grid(images, N=10, C=10, figsize=(24., 28.), name='posterior'):
    fig = plt.figure(figsize=figsize)
    grid = ImageGrid(fig, 111,  # similar to subplot(111)
                     nrows_ncols=(N, C),
                     axes_pad=0,  # pad between Axes in inch.
                     )
    images = np.clip(images, 0, 1)
    for ax, im in zip(grid, images):
        # Iterating over the grid returns the Axes.
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.savefig('./xhat_bw_' + name + '.pdf')
    plt.close()

# 2) Generate the latent space z and visualize it using the libraries sklearn.manifold.TSNE and matplotlib.pyplot.scatter.
def visualize_latent_space(vae, test_dataset, dset_name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    # Pick the dataset as numpy
    xs = []
    ys = []
    for x, y in test_dataset:
        xs.append(x.numpy())
        ys.append(y.numpy())
    xs = np.array(xs)
    ys = np.array(ys)

    # >> encoder <<，take mu as the representative point of z
    mu, _, _ = vae.encoder(xs)     # (mu, log_var, z)
    z = mu.numpy()                 # shape: (N, latent_dim)
    # change latent_dim into 2, with t-SNE
    tsne = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto")
    z_2d = tsne.fit_transform(z)   # shape: (N, 2)

    # draw the scatter
    plt.figure(figsize=(6, 6))
    scatter = plt.scatter(
        z_2d[:, 0],                # location - x
        z_2d[:, 1],                # location - y
        c=ys,                      # the label
        s=4,                       # the point size
    )
    plt.colorbar(scatter, ticks=range(10))
    plt.title(f"Latent space (t-SNE) - {dset_name}")
    out_path = os.path.join(out_dir, f"latent_space_{dset_name}.png")
    plt.savefig(out_path)
    plt.close()

# 3) Generate new images sampling z from the prior p(z).
def generate_from_prior(vae, dset_name, out_dir, n_samples = 100):

    os.makedirs(out_dir, exist_ok=True)

    latent_dim = vae.encoder.latent_dim
    z = tf.random.normal((n_samples, latent_dim))   # Shape: (n_samples, latent_dim)
    x_gen = vae.decoder(z).numpy()

    if dset_name == "mnist_bw":
        # wb: (n, 784) -> reshape to -> (n, 28, 28, 1)
        x_gen = x_gen.reshape(-1, 28, 28)
        plot_grid(x_gen, name='prior_bw')
    else:
        # color: (n, 28, 28, 3)
        plot_grid(x_gen, name='prior_color')


# 4) Generate new images sampling z from the posterior q(z|x).
def generate_from_posterior(vae, test_dataset, dset_name, out_dir, n_samples = 100):

    os.makedirs(out_dir, exist_ok=True)

    xs = []
    for x, y in test_dataset.take(n_samples):
        xs.append(x.numpy())
    xs = np.array(xs)

    _, _, z = vae.encoder(xs)
    x_rec = vae.decoder(z).numpy()

    # same as above
    if dset_name == "mnist_bw":
        x_rec = x_rec.reshape(-1, 28, 28)
        plot_grid(x_rec, name='posterior')
    else:
        plot_grid(x_rec, name='posterior_color')



# ——————————————————————————————————————————————————————————————————————————————————————————————————————

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dset", choices=["mnist_bw", "mnist_color"], required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--version", default="m0")
    parser.add_argument("--out_dir", default="./results")

    parser.add_argument("--visualize_latent", action="store_true")
    parser.add_argument("--generate_from_prior", action="store_true")
    parser.add_argument("--generate_from_posterior", action="store_true")

    args = parser.parse_args()

    # load
    data_loader = DataLoader()
    data_loader.download_file()
    train_dataset, test_dataset = data_loader.get_dataset(
        dataset_type=args.dset,
        version=args.version
    )

    train_data = train_dataset.batch(args.batch_size)
    vae = build_vae(args.dset)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)

    for e in range(args.epochs):
        for i, tr_batch in enumerate(train_data):
            loss = vae.train(tr_batch, optimizer)

        print(f"last batch loss = {loss.numpy():.4f}")

    # f)2
    if args.visualize_latent:
        visualize_latent_space(vae, test_dataset, args.dset, args.out_dir)
    # f)3
    if args.generate_from_prior:
        generate_from_prior(vae, args.dset, args.out_dir)
    # f)4
    if args.generate_from_posterior:
        generate_from_posterior(vae, test_dataset, args.dset, args.out_dir)

if __name__ == "__main__":
    main()
