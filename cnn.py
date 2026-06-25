import numpy as np
import matplotlib.pyplot as plt

# ====================== Common Kernels ======================
kernels = {
    "Identity": np.array([[0, 0, 0],
                          [0, 1, 0],
                          [0, 0, 0]], dtype=np.float32),
    
    "Edge_Laplacian": np.array([[ 0, -1,  0],
                                [-1,  4, -1],
                                [ 0, -1,  0]], dtype=np.float32),
    
    "Sobel_Horizontal": np.array([[-1, 0, 1],
                                  [-2, 0, 2],
                                  [-1, 0, 1]], dtype=np.float32),
    
    "Sobel_Vertical": np.array([[-1,-2,-1],
                                [ 0, 0, 0],
                                [ 1, 2, 1]], dtype=np.float32),
    
    "Sharpen": np.array([[ 0, -1,  0],
                         [-1,  5, -1],
                         [ 0, -1,  0]], dtype=np.float32),
    
    "Gaussian_Blur": np.array([[1, 2, 1],
                               [2, 4, 2],
                               [1, 2, 1]], dtype=np.float32 / 16.0),
    
    "Emboss": np.array([[-2, -1, 0],
                        [-1,  1, 1],
                        [ 0,  1, 2]], dtype=np.float32)
}

def _pad_image(image, padding):
    """Zero-pad a 2D or 3D image."""
    if padding == 0:
        return image
    if image.ndim == 2:
        return np.pad(image, ((padding, padding), (padding, padding)),
                      mode="constant", constant_values=0)
    if image.ndim == 3:
        return np.pad(image, ((padding, padding), (padding, padding), (0, 0)),
                      mode="constant", constant_values=0)
    raise ValueError("Image must be 2D or 3D.")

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
    """
    Forward pass of convolution.

    Supports:
    - 2D image + 2D kernel -> 2D output
    - 2D image + 3D kernel -> 3D output (multiple output channels)
    - 3D image + 2D kernel -> 3D output (same kernel per channel)
    - 3D image + 4D kernel -> 3D output (standard multi-channel conv)
    """
    image = np.asarray(image, dtype=np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)

    if stride <= 0:
        raise ValueError("stride must be positive")
    if padding < 0:
        raise ValueError("padding must be non-negative")

    padded = _pad_image(image, padding)

    # Grayscale image
    if image.ndim == 2:
        H, W = padded.shape

        if kernel.ndim == 2:
            kH, kW = kernel.shape
            out_h = (H - kH) // stride + 1
            out_w = (W - kW) // stride + 1
            out = np.zeros((out_h, out_w), dtype=np.float32)

            for i in range(out_h):
                for j in range(out_w):
                    region = padded[i * stride:i * stride + kH,
                                    j * stride:j * stride + kW]
                    out[i, j] = np.sum(region * kernel)
            return out

        if kernel.ndim == 3:
            kH, kW, out_channels = kernel.shape
            out_h = (H - kH) // stride + 1
            out_w = (W - kW) // stride + 1
            out = np.zeros((out_h, out_w, out_channels), dtype=np.float32)

            for c in range(out_channels):
                k = kernel[:, :, c]
                for i in range(out_h):
                    for j in range(out_w):
                        region = padded[i * stride:i * stride + kH,
                                        j * stride:j * stride + kW]
                        out[i, j, c] = np.sum(region * k)
            return out

        raise ValueError("For 2D images, kernel must be 2D or 3D.")

    # RGB / multi-channel image
    if image.ndim == 3:
        H, W, C = padded.shape

        if kernel.ndim == 2:
            kH, kW = kernel.shape
            out_h = (H - kH) // stride + 1
            out_w = (W - kW) // stride + 1
            out = np.zeros((out_h, out_w, C), dtype=np.float32)

            for ch in range(C):
                for i in range(out_h):
                    for j in range(out_w):
                        region = padded[i * stride:i * stride + kH,
                                        j * stride:j * stride + kW, ch]
                        out[i, j, ch] = np.sum(region * kernel)
            return out

        if kernel.ndim == 4:
            kH, kW, kC, out_channels = kernel.shape
            if kC != C:
                raise ValueError("Kernel input channels must match image channels.")
            out_h = (H - kH) // stride + 1
            out_w = (W - kW) // stride + 1
            out = np.zeros((out_h, out_w, out_channels), dtype=np.float32)

            for oc in range(out_channels):
                for i in range(out_h):
                    for j in range(out_w):
                        region = padded[i * stride:i * stride + kH,
                                        j * stride:j * stride + kW, :]
                        out[i, j, oc] = np.sum(region * kernel[:, :, :, oc])
            return out

        raise ValueError("For 3D images, kernel must be 2D or 4D.")

    raise ValueError("Image must be 2D or 3D.")

def max_pool2d(image, pool_size=2, stride=2):
    """Implement 2D max pooling"""
    # TODO: Implement this
    """Max pooling on 2D or 3D input."""
    image = np.asarray(image, dtype=np.float32)

    if pool_size <= 0 or stride <= 0:
        raise ValueError("pool_size and stride must be positive")

    if image.ndim == 2:
        H, W = image.shape
        out_h = (H - pool_size) // stride + 1
        out_w = (W - pool_size) // stride + 1
        out = np.zeros((out_h, out_w), dtype=np.float32)

        for i in range(out_h):
            for j in range(out_w):
                region = image[i * stride:i * stride + pool_size,
                               j * stride:j * stride + pool_size]
                out[i, j] = np.max(region)
        return out

    if image.ndim == 3:
        H, W, C = image.shape
        out_h = (H - pool_size) // stride + 1
        out_w = (W - pool_size) // stride + 1
        out = np.zeros((out_h, out_w, C), dtype=np.float32)

        for ch in range(C):
            for i in range(out_h):
                for j in range(out_w):
                    region = image[i * stride:i * stride + pool_size,
                                   j * stride:j * stride + pool_size, ch]
                    out[i, j, ch] = np.max(region)
        return out

    raise ValueError("Input must be 2D or 3D.")



def avg_pool2d(image, pool_size=2, stride=2):
    """Implement 2D average pooling"""
    # TODO: Implement this
    """Average pooling on 2D or 3D input."""
    image = np.asarray(image, dtype=np.float32)

    if pool_size <= 0 or stride <= 0:
        raise ValueError("pool_size and stride must be positive")

    if image.ndim == 2:
        H, W = image.shape
        out_h = (H - pool_size) // stride + 1
        out_w = (W - pool_size) // stride + 1
        out = np.zeros((out_h, out_w), dtype=np.float32)

        for i in range(out_h):
            for j in range(out_w):
                region = image[i * stride:i * stride + pool_size,
                               j * stride:j * stride + pool_size]
                out[i, j] = np.mean(region)
        return out

    if image.ndim == 3:
        H, W, C = image.shape
        out_h = (H - pool_size) // stride + 1
        out_w = (W - pool_size) // stride + 1
        out = np.zeros((out_h, out_w, C), dtype=np.float32)

        for ch in range(C):
            for i in range(out_h):
                for j in range(out_w):
                    region = image[i * stride:i * stride + pool_size,
                                   j * stride:j * stride + pool_size, ch]
                    out[i, j, ch] = np.mean(region)
        return out

    raise ValueError("Input must be 2D or 3D.")
