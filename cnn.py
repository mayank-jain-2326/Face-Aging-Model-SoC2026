import numpy as np
import matplotlib.pyplot as plt

# ====================== Common Kernels ======================
kernels = {
    "Identity": np.array([[0, 0, 0],
                          [0, 1, 0],
                          [0, 0, 0]]),
    
    "Edge_Laplacian": np.array([[ 0, -1,  0],
                                [-1,  4, -1],
                                [ 0, -1,  0]]),
    
    "Sobel_Horizontal": np.array([[-1, 0, 1],
                                  [-2, 0, 2],
                                  [-1, 0, 1]]),
    
    "Sobel_Vertical": np.array([[-1,-2,-1],
                                [ 0, 0, 0],
                                [ 1, 2, 1]]),
    
    "Sharpen": np.array([[ 0, -1,  0],
                         [-1,  5, -1],
                         [ 0, -1,  0]]),
    
    "Gaussian_Blur": np.array([[1, 2, 1],
                               [2, 4, 2],
                               [1, 2, 1]]) / 16.0,
    
    "Emboss": np.array([[-2, -1, 0],
                        [-1,  1, 1],
                        [ 0,  1, 2]])
}

# ====================== YOUR IMPLEMENTATIONS ======================

def convolve2d(image, kernel, stride=1, padding=0):
    """
    Perform 2D convolution (forward pass).
    
    Parameters:
        image: 2D numpy array (H, W) or 3D (H, W, C)
        kernel: 2D or 3D kernel
        stride, padding
    
    Returns: convolved output
    """
    # TODO: Implement this function
    # Hint: Start with grayscale (2D). Then extend to 3 channels.
    image = np.asarray(image, dtype=np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)

    if stride <= 0:
        raise ValueError("stride must be a positive integer")
    if padding < 0:
        raise ValueError("padding must be >= 0")

    padded = _pad_image(image, padding)

    # -------- Case 1: Grayscale image --------
    if image.ndim == 2:
        h, w = padded.shape

        if kernel.ndim == 2:
            kh, kw = kernel.shape
            out_h = (h - kh) // stride + 1
            out_w = (w - kw) // stride + 1
            output = np.zeros((out_h, out_w), dtype=np.float32)

            for i in range(out_h):
                for j in range(out_w):
                    region = padded[i * stride:i * stride + kh, j * stride:j * stride + kw]
                    output[i, j] = np.sum(region * kernel)

            return output

        elif kernel.ndim == 3:
            kh, kw, out_channels = kernel.shape
            out_h = (h - kh) // stride + 1
            out_w = (w - kw) // stride + 1
            output = np.zeros((out_h, out_w, out_channels), dtype=np.float32)

            for c in range(out_channels):
                k = kernel[:, :, c]
                for i in range(out_h):
                    for j in range(out_w):
                        region = padded[i * stride:i * stride + kh, j * stride:j * stride + kw]
                        output[i, j, c] = np.sum(region * k)

            return output

        else:
            raise ValueError("For 2D images, kernel must be 2D or 3D.")

    # -------- Case 2: Multi-channel image --------
    elif image.ndim == 3:
        h, w, in_channels = padded.shape

        if kernel.ndim == 2:
            kh, kw = kernel.shape
            out_h = (h - kh) // stride + 1
            out_w = (w - kw) // stride + 1
            output = np.zeros((out_h, out_w, in_channels), dtype=np.float32)

            for ch in range(in_channels):
                for i in range(out_h):
                    for j in range(out_w):
                        region = padded[i * stride:i * stride + kh, j * stride:j * stride + kw, ch]
                        output[i, j, ch] = np.sum(region * kernel)

            return output

        elif kernel.ndim == 4:
            kh, kw, kernel_in_channels, out_channels = kernel.shape
            if kernel_in_channels != in_channels:
                raise ValueError("Kernel input channels must match image channels.")

            out_h = (h - kh) // stride + 1
            out_w = (w - kw) // stride + 1
            output = np.zeros((out_h, out_w, out_channels), dtype=np.float32)

            for oc in range(out_channels):
                for i in range(out_h):
                    for j in range(out_w):
                        region = padded[i * stride:i * stride + kh, j * stride:j * stride + kw, :]
                        output[i, j, oc] = np.sum(region * kernel[:, :, :, oc])

            return output

        else:
            raise ValueError("For 3D images, kernel must be 2D or 4D.")

    else:
        raise ValueError("Image must be a 2D or 3D numpy array.")

def max_pool2d(image, pool_size=2, stride=2):
    """Implement 2D max pooling"""
    # TODO: Implement this
    image = np.asarray(image, dtype=np.float32)

    if pool_size <= 0 or stride <= 0:
        raise ValueError("pool_size and stride must be positive integers")

    if image.ndim == 2:
        h, w = image.shape
        out_h = (h - pool_size) // stride + 1
        out_w = (w - pool_size) // stride + 1
        output = np.zeros((out_h, out_w), dtype=np.float32)

        for i in range(out_h):
            for j in range(out_w):
                region = image[i * stride:i * stride + pool_size, j * stride:j * stride + pool_size]
                output[i, j] = np.max(region)

        return output

    elif image.ndim == 3:
        h, w, c = image.shape
        out_h = (h - pool_size) // stride + 1
        out_w = (w - pool_size) // stride + 1
        output = np.zeros((out_h, out_w, c), dtype=np.float32)

        for ch in range(c):
            for i in range(out_h):
                for j in range(out_w):
                    region = image[i * stride:i * stride + pool_size, j * stride:j * stride + pool_size, ch]
                    output[i, j, ch] = np.max(region)

        return output

    else:
        raise ValueError("Input must be a 2D or 3D numpy array.")



def avg_pool2d(image, pool_size=2, stride=2):
    """Implement 2D average pooling"""
    # TODO: Implement this
    image = np.asarray(image, dtype=np.float32)

    if pool_size <= 0 or stride <= 0:
        raise ValueError("pool_size and stride must be positive integers")

    if image.ndim == 2:
        h, w = image.shape
        out_h = (h - pool_size) // stride + 1
        out_w = (w - pool_size) // stride + 1
        output = np.zeros((out_h, out_w), dtype=np.float32)

        for i in range(out_h):
            for j in range(out_w):
                region = image[i * stride:i * stride + pool_size, j * stride:j * stride + pool_size]
                output[i, j] = np.mean(region)

        return output

    elif image.ndim == 3:
        h, w, c = image.shape
        out_h = (h - pool_size) // stride + 1
        out_w = (w - pool_size) // stride + 1
        output = np.zeros((out_h, out_w, c), dtype=np.float32)

        for ch in range(c):
            for i in range(out_h):
                for j in range(out_w):
                    region = image[i * stride:i * stride + pool_size, j * stride:j * stride + pool_size, ch]
                    output[i, j, ch] = np.mean(region)

        return output

    else:
        raise ValueError("Input must be a 2D or 3D numpy array.")
