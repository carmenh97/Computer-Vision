import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def img_show(img, dpi=100):
    plt.figure(figsize=(img.shape[1] / dpi, img.shape[0] / dpi), dpi=dpi)
    plt.imshow(img, cmap='gray')
    plt.axis('off')
    plt.tight_layout(pad=0)
    plt.show()


def sobel_gradients(gray: torch.Tensor):
    H, W = gray.shape

    # TODO: Compute Sobel gradients. (10pts)

    # Define kernels manually (do not call cv2.Sobel).
    kernel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32)
    kernel_y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32)

    # Add a channel dimension for unbatched convolution, then return 2D gradients.
    gray_with_channel = gray.unsqueeze(0)
    gradient_x = F.conv2d(gray_with_channel, kernel_x.view(1, 1, 3, 3), padding=1)[0]
    gradient_y = F.conv2d(gray_with_channel, kernel_y.view(1, 1, 3, 3), padding=1)[0]

    # Compute L2 magnitude and angle (in radians):
    magnitude = torch.sqrt(gradient_x**2 + gradient_y**2)
    angle = torch.atan2(gradient_y, gradient_x)

    assert gradient_x.shape == (H, W)
    assert gradient_y.shape == (H, W)
    assert magnitude.shape == (H, W)
    assert angle.shape == (H, W)
    assert angle.min() >= -np.pi and angle.max() <= np.pi

    return gradient_x, gradient_y, magnitude, angle


def non_max_suppression(magnitude: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    H, W = magnitude.shape
    assert magnitude.shape == (H, W)
    assert angle.shape == (H, W)

    # TODO: Perform non-maximum suppression. (20pts)
    #  - Implement the variant from the Canny section of the lecture notes, which OpenCV uses too:
    #    round the gradient direction to 0, 45, 90 or 135 degrees and compare the pixel with its
    #    two neighbours along that direction (no interpolation between neighbours).
    magnitude_after_nms = torch.zeros_like(magnitude)
    angle_deg = torch.rad2deg(angle) % 180.0
    # degree and (dy, dx) for each degree bin
    bins = angle_deg.new_tensor([0.0, 45.0, 90.0, 135.0])
    offsets = ((0, 1), (1, 1), (1, 0), (1, -1))
    for y in range(1, H - 1):
        for x in range(1, W - 1):
            # round the gradient direction to 0, 45, 90 or 135 degrees
            # by finding the closest match to the bins
            distance = (angle_deg[y, x] - bins).abs()
            distance = torch.minimum(distance, 180 - distance)
            # (dy, dx) direction according to degree
            dy, dx = offsets[distance.argmin().item()]

            center = magnitude[y, x]
            neighbour_before = magnitude[y - dy, x - dx]
            neighbour_after = magnitude[y + dy, x + dx]

            # keep if magnitude exceeds its neighbours along the orientation
            if center >= neighbour_before and center >= neighbour_after:
                magnitude_after_nms[y, x] = center

    assert magnitude_after_nms.shape == (H, W)
    assert magnitude_after_nms.sum() <= magnitude.sum()

    return magnitude_after_nms


def double_threshold_and_hysteresis(nms: torch.Tensor, low: float, high: float) -> torch.Tensor:
    H, W = nms.shape
    assert nms.shape == (H, W)
    assert low >= 0
    assert high >= 0
    assert low <= high

    # TODO: Run DFS to propagate strong edges to weak edges. (20pts)
    #  - Strong edges are kept, weak edges are kept only if they are 8-connected to a strong edge.
    height, width = nms.shape
    strong_mask = nms >= high
    weak_mask = (nms >= low) & (nms < high)

    is_edge = strong_mask.clone()
    stack = strong_mask.nonzero(as_tuple=False).tolist()

    while stack:
        row, col = stack.pop()

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                # only check neighbours
                if dy == 0 and dx == 0:
                    continue

                nr, nc = row + dy, col + dx
                # for pixels around the edges of the image
                if not (0 <= nr < height and 0 <= nc < width):
                    continue

                # DFS 
                """
                EXAMPLE
                Value:    9       5       5       0       5
                Type:     strong  weak    weak    below   weak
                Position: A       B       C       D       E

                DFS starts at A because it is strong. When it checks the neighbor B, weak_mask is True and is_edge is False.
                Therefore:
                1. is_edge[nr, nc] = True keeps B in the output.
                2. stack.append((nr, nc)) tells DFS to check B’s neighbors next.

                From B, DFS reaches C and keeps it the same way. When C checks B again, is_edge is already True, so B is skipped. That check prevents the two pixels from adding each other to the stack over and over.
                
                D is below the low threshold, so DFS stops there. E stays False because there is no path of edge pixels from A to E.
                """
                if weak_mask[nr, nc] and not is_edge[nr, nc]:
                    is_edge[nr, nc] = True
                    stack.append((nr, nc))

    assert is_edge.shape == (H, W)
    assert is_edge.dtype == torch.bool

    return is_edge


def canny(gray: torch.Tensor, low: float, high: float) -> torch.Tensor:
    gradient_x, gradient_y, magnitude, angle = sobel_gradients(gray)
    nms = non_max_suppression(magnitude, angle)
    edges = double_threshold_and_hysteresis(nms, low, high)
    return edges.float()


def main(
        image_path,
        logs_dir="results",
        threshold_low=100,
        threshold_high=200,
        blur_kernelsize=5,
        blur_sigma=1.0,
        show_images=False,
):
    os.makedirs(logs_dir, exist_ok=True)

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    gray_np = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Preprocess: Gaussian blur to reduce noise
    gray_blur_numpy = cv2.GaussianBlur(gray_np, (blur_kernelsize, blur_kernelsize), sigmaX=blur_sigma)
    gray_blur_torch = torch.from_numpy(gray_blur_numpy).float()

    # Canny edge detection: our implementation vs OpenCV
    print("Running Canny edge detection...")
    edges_ours = canny(gray_blur_torch, low=threshold_low, high=threshold_high).cpu().numpy()
    edges_opencv = cv2.Canny(gray_blur_numpy.astype(np.uint8), threshold_low, threshold_high, 3, L2gradient=True)

    # Log results
    if logs_dir is not None:
        print(f"Saving results to: {os.path.abspath(logs_dir)}")
        cv2.imwrite(os.path.join(logs_dir, "edges_ours.png"), (edges_ours * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(logs_dir, "edges_opencv.png"), edges_opencv)
    if show_images:
        img_show(edges_ours, dpi=100)
        img_show(edges_opencv, dpi=100)

    # Compute IoU
    ours_bin = (edges_ours > 0).astype(np.uint8)
    cv_bin = (edges_opencv > 0).astype(np.uint8)
    inter = np.logical_and(ours_bin == 1, cv_bin == 1).sum()
    union = np.logical_or(ours_bin == 1, cv_bin == 1).sum()
    iou = inter / union if union > 0 else 0.0
    print(f"IoU: {iou * 100:>6.2f}% (low={threshold_low}, high={threshold_high}, img={image_path})\n")


if __name__ == "__main__":
    for img_file, threshold_low, threshold_high, blur_sigma in [
        ("data/lenna.png", 100, 200, 1.0),
        ("data/lenna.png", 200, 200, 1.0),
    ]:
        main(
            image_path=img_file,
            logs_dir=f"results/canny_low{threshold_low}_high{threshold_high}",
            threshold_low=threshold_low,
            threshold_high=threshold_high,
            blur_sigma=blur_sigma,
            show_images=False,
        )
