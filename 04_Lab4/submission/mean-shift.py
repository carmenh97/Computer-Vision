import time
import os
import random
import math
import torch
import numpy as np

# run `pip install scikit-image` to install skimage, if you haven't done so.
from skimage import io, color
from skimage.transform import rescale

def distance(x, X):
    # euclidain distance per pixel
    return torch.linalg.vector_norm(X - x, dim=1)

def distance_batch(x, X):
    return torch.cdist(x, X)

def gaussian(dist, bandwidth):
    # guassian: mu.. mean, sigma... stddev
    # f(x) = a * exp(- (x-mu)**2 / (2* sigma**2))
    return torch.exp(-(dist / bandwidth).square() / 2)

def update_point(weight, X):
    # weight[:, None] -> shape (N,1) -> weight is appleid to each color channel
    return (weight[:, None] * X).sum(dim=0) / weight.sum()

def update_point_batch(weight, X):
    # weight @ X computes the weighted sums at once 
    # here weight has shape [3675, 3675] (m x n)
    # X has shape [3675, 3] (p x t)
    # (m x n)@(p x t) = (m x t) -> [3675, 3]
    return (weight @ X) / weight.sum(dim=1, keepdim=True)

def meanshift_step(X, bandwidth=2.5):
    X_ = X.clone()
    for i, x in enumerate(X):
        dist = distance(x, X)
        weight = gaussian(dist, bandwidth)
        X_[i] = update_point(weight, X)
    return X_

def meanshift_step_batch(X, bandwidth=2.5):
    dist = distance_batch(X, X)
    weight = gaussian(dist, bandwidth)
    return update_point_batch(weight, X)

def meanshift(X):
    X = X.clone()
    for _ in range(20):
        #X = meanshift_step(X)   # slow implementation
        X = meanshift_step_batch(X)   # fast implementation
    return X

scale = 0.25    # downscale the image to run faster

# Load image and convert it to CIELAB space
image = rescale(io.imread('cow.jpg'), scale, channel_axis=-1)
image_lab = color.rgb2lab(image)
shape = image_lab.shape # record image shape
image_lab = image_lab.reshape([-1, 3])  # flatten the image

# Run your mean-shift algorithm
t = time.time()
X = meanshift(torch.from_numpy(image_lab)).detach().cpu().numpy()
# X = meanshift(torch.from_numpy(image_lab).cuda()).detach().cpu().numpy()  # you can use GPU if you have one
t = time.time() - t
print ('Elapsed time for mean-shift: {}'.format(t))

# Load label colors and draw labels as an image
colors = np.load('colors.npz')['colors']
colors[colors > 1.0] = 1
colors[colors < 0.0] = 0

centroids, labels = np.unique((X / 4).round(), return_inverse=True, axis=0)

result_image = colors[labels].reshape(shape)
result_image = rescale(result_image, 1 / scale, order=0, channel_axis=-1)     # resize result image to original resolution
result_image = (result_image * 255).astype(np.uint8)
io.imsave('result.png', result_image)
