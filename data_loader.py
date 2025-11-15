import os
import numpy as np
import pickle as pkl
import tensorflow as tf
import subprocess


class DataLoader:

    def __init__(self):
        self.data_dir = "./data"
        os.makedirs(self.data_dir, exist_ok=True)
        self.dataset_urls = {
            "mnist_bw": "https://www.dropbox.com/scl/fi/fjye8km5530t9981ulrll/mnist_bw.npy?rlkey=ou7nt8t88wx1z38nodjjx6lch&st=5swdpnbr&dl=1",
            "mnist_bw_te": "https://www.dropbox.com/scl/fi/dj8vbkfpf5ey523z6ro43/mnist_bw_te.npy?rlkey=5msedqw3dhv0s8za976qlaoir&st=nmu00cvk&dl=1",
            "mnist_bw_y_te": "https://www.dropbox.com/scl/fi/8kmcsy9otcxg8dbi5cqd4/mnist_bw_y_te.npy?rlkey=atou1x07fnna5sgu6vrrgt9j1&st=m05mfkwb&dl=1",
            "mnist_color": "https://www.dropbox.com/scl/fi/w7hjg8ucehnjfv1re5wzm/mnist_color.pkl?rlkey=ya9cpgr2chxt017c4lg52yqs9&st=ev984mfc&dl=1",
            "mnist_color_te": "https://www.dropbox.com/scl/fi/w08xctj7iou6lqvdkdtzh/mnist_color_te.pkl?rlkey=xntuty30shu76kazwhb440abj&st=u0hd2nym&dl=1",
            "mnist_color_y_te": "https://www.dropbox.com/scl/fi/fkf20sjci5ojhuftc0ro0/mnist_color_y_te.npy?rlkey=fshs83hd5pvo81ag3z209tf6v&st=99z1o18q&dl=1"
        }

    def download_file(self):

        files = {
            "mnist_bw": "mnist_bw.npy",
            "mnist_bw_te": "mnist_bw_te.npy",
            "mnist_bw_y_te": "mnist_bw_y_te.npy",
            "mnist_color": "mnist_color.pkl",
            "mnist_color_te": "mnist_color_te.pkl",
            "mnist_color_y_te": "mnist_color_y_te.npy",
        }
        missing = []

        for key, fname in files.items():
            filepath = os.path.join(self.data_dir, fname)
            if os.path.exists(filepath):
                pass
            else:
                missing.append((key, filepath))

        if not missing:
            print("All files downloaded!Woo-hoo!")
            return

        for key, filepath in missing:
            url = self.dataset_urls[key]
            print(f"Start to download: {key}")
            result = subprocess.run(["wget", "-O", filepath, url])

            if result.returncode == 0:
                print(f"{filepath} download successfully!Woo-hoo-hoo!")
            else:
                raise RuntimeError(f"Download failed, this file must be something wrong:( {filepath}")

    def load_mnist_color(self, version='m0'):
        print(f"loading MNIST color dataset...")

        # load
        with open("./data/mnist_color.pkl", "rb") as f:
            color_data = pkl.load(f)
            x_train = color_data[version]

        with open("./data/mnist_color_te.pkl", "rb") as f:
            color_test = pkl.load(f)
            x_test = color_test[version]

        y_test = np.load("./data/mnist_color_y_te.npy")

        x_train = x_train.astype("float32")
        x_test = x_test.astype("float32")

        # dataset
        train_dataset = tf.data.Dataset.from_tensor_slices(x_train)
        test_dataset = tf.data.Dataset.from_tensor_slices((x_test, y_test))

        return train_dataset, test_dataset

    def load_mnist_bw(self):
        print("Loading MNIST BW dataset...")

        # load
        x_train_original = np.load(os.path.join(self.data_dir, "mnist_bw.npy"))
        x_test_original = np.load(os.path.join(self.data_dir, "mnist_bw_te.npy"))
        y_test = np.load(os.path.join(self.data_dir, "mnist_bw_y_te.npy"))

        # scaling
        x_train = x_train_original.astype("float32") / 255
        x_test = x_test_original.astype("float32") / 255

        # Vectorization
        x_train = x_train.reshape(x_train.shape[0], -1)
        x_test = x_test.reshape(x_test.shape[0], -1)

        # dataset
        train_dataset = tf.data.Dataset.from_tensor_slices(x_train)
        test_dataset = tf.data.Dataset.from_tensor_slices((x_test, y_test))

        return train_dataset, test_dataset

    def get_dataset(self, dataset_type, version = 'm0'):

        if dataset_type == "mnist_bw":
            return self.load_mnist_bw()
        elif dataset_type == "mnist_color":
            return self.load_mnist_color(version)
        else:
            raise ValueError