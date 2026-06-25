import numpy as np
import matplotlib.pyplot as plt

from cnn import convolve2d, max_pool2d, avg_pool2d, kernels

def create_synthetic_images(size=128):
    """Create three representative images: smooth, edge-rich, and textured."""
    images = {}
    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    X, Y = np.meshgrid(x, y)

    # Smooth image
    images["Smooth_Gaussian_Blob"] = np.exp(-(X**2 + Y**2) / 0.3).astype(np.float32)

    # Strong edges
    images["Strong_Edge_Circle"] = (X**2 + Y**2 < 0.5).astype(np.float32)

    # Textured image
    images["Textured_Checkerboard"] = (((np.floor(X * 6) + np.floor(Y * 6)) % 2)).astype(np.float32)

    return images


def show_image(img, title):
    plt.imshow(img, cmap="gray")
    plt.title(title)
    plt.axis("off")


def run_kernel_experiments(test_image, test_image_name):
    print("\n" + "=" * 70)
    print(f"EXPERIMENT 1: Applying Different Kernels on {test_image_name}")
    print("=" * 70)

    for name, kernel in kernels.items():
        print(f"Applying kernel: {name}")
        conv_output = convolve2d(test_image, kernel, stride=1, padding=1)
        relu_output = np.maximum(conv_output, 0)
        pooled_output = max_pool2d(relu_output, pool_size=2, stride=2)

        plt.figure(figsize=(16, 4))

        plt.subplot(1, 4, 1)
        show_image(test_image, "Original")

        plt.subplot(1, 4, 2)
        show_image(conv_output, f"Convolution\n({name})")

        plt.subplot(1, 4, 3)
        show_image(relu_output, "After ReLU")

        plt.subplot(1, 4, 4)
        show_image(pooled_output, "After MaxPool 2x2")

        plt.suptitle(f"Kernel: {name} | Image: {test_image_name}", fontsize=14)
        plt.tight_layout()
        plt.show()


def run_stride_padding_experiment(test_image, test_image_name):
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Effect of Stride and Padding (using Laplacian kernel)")
    print("=" * 70)

    kernel = kernels["Edge_Laplacian"]
    configs = [
        ("No Padding, Stride=1", 0, 1),
        ("Padding=1, Stride=1", 1, 1),
        ("Padding=1, Stride=2", 1, 2),
        ("No Padding, Stride=2", 0, 2),
    ]

    plt.figure(figsize=(15, 8))
    for i, (title, pad, stride) in enumerate(configs):
        conv_out = convolve2d(test_image, kernel, stride=stride, padding=pad)
        plt.subplot(2, 2, i + 1)
        show_image(conv_out, f"{title}\nShape: {conv_out.shape}")

    plt.suptitle(f"Effect of Padding & Stride | Image: {test_image_name}", fontsize=16)
    plt.tight_layout()
    plt.show()


def run_pooling_comparison(test_image, test_image_name):
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Max Pooling vs Average Pooling")
    print("=" * 70)

    conv_out = convolve2d(test_image, kernels["Edge_Laplacian"], stride=1, padding=1)
    relu_out = np.maximum(conv_out, 0)

    max_p = max_pool2d(relu_out, pool_size=2, stride=2)
    avg_p = avg_pool2d(relu_out, pool_size=2, stride=2)

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    show_image(relu_out, "After Conv + ReLU")

    plt.subplot(1, 3, 2)
    show_image(max_p, "Max Pooling")

    plt.subplot(1, 3, 3)
    show_image(avg_p, "Average Pooling")

    plt.suptitle(f"Max vs Avg Pooling | Image: {test_image_name}", fontsize=16)
    plt.tight_layout()
    plt.show()


def main():
    synthetic_images = create_synthetic_images(size=128)
    image_list = list(synthetic_images.keys())

    print("Available test images:")
    for name in image_list:
        print("-", name)

    test_image_name = input("\nEnter the name of the test image: ").strip()

    if test_image_name not in synthetic_images:
        print("Invalid image name. Defaulting to 'Strong_Edge_Circle'.")
        test_image_name = "Strong_Edge_Circle"

    test_image = synthetic_images[test_image_name]

    print(f"\nSelected image for experiments: {test_image_name}")
    plt.figure(figsize=(5, 5))
    show_image(test_image, f"Selected Test Image: {test_image_name}")
    plt.tight_layout()
    plt.show()

    run_kernel_experiments(test_image, test_image_name)
    run_stride_padding_experiment(test_image, test_image_name)
    run_pooling_comparison(test_image, test_image_name)


if __name__ == "__main__":
    main()
