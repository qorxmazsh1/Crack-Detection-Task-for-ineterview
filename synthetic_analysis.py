"""
Synthetic crack generation and mathematical curve fitting
"""

import numpy as np
import cv2
from scipy.optimize import curve_fit
from scipy.ndimage import label
import matplotlib.pyplot as plt
from pathlib import Path


class SyntheticCrackGenerator:
    def __init__(self, image_size=256):
        self.image_size = image_size

    def circle_crack(self, center_x, center_y, radius, thickness=2):
        img = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        cv2.circle(img, (center_x, center_y), radius, 1, thickness)
        return img

    def sine_crack(self, amplitude=30, frequency=0.02, phase=0, thickness=2):
        img = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        x = np.arange(self.image_size)
        y = (amplitude * np.sin(frequency * x + phase) + self.image_size / 2).astype(int)
        y = np.clip(y, 0, self.image_size - 1)

        for i, yi in enumerate(y):
            cv2.circle(img, (i, yi), thickness, 1, -1)

        return img

    def exponential_crack(self, scale=0.01, thickness=2):
        img = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        x = np.arange(self.image_size)
        y = (np.exp(scale * x) * 10 + 50).astype(int)
        y = np.clip(y, 0, self.image_size - 1)

        for i, yi in enumerate(y):
            cv2.circle(img, (i, yi), thickness, 1, -1)

        return img

    def polynomial_crack(self, coeffs, thickness=2):
        img = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        x = np.arange(self.image_size)
        y = np.polyval(coeffs, x)
        y = (y - y.min()) / (y.max() - y.min() + 1e-5) * (self.image_size - 1)
        y = np.clip(y, 0, self.image_size - 1).astype(int)

        for i, yi in enumerate(y):
            cv2.circle(img, (i, yi), thickness, 1, -1)

        return img


class CrackAnalyzer:

    @staticmethod
    def fit_polynomial(mask, degree=3):
        y_indices, x_indices = np.where(mask > 0)

        if len(x_indices) < degree + 1:
            return None, 0

        # Remove outliers
        x_med = np.median(x_indices)
        valid_idx = np.abs(x_indices - x_med) < 100

        x = x_indices[valid_idx]
        y = y_indices[valid_idx]

        try:
            coeffs = np.polyfit(x, y, degree)
            y_fit = np.polyval(coeffs, x)
            residuals = y - y_fit
            rmse = np.sqrt(np.mean(residuals ** 2))
            return coeffs, rmse
        except Exception as e:
            print(f"Polynomial fit error: {e}")
            return None, float('inf')

    @staticmethod
    def fit_sine(mask):
        y_indices, x_indices = np.where(mask > 0)

        if len(x_indices) < 10:
            return None, 0

        x = np.unique(x_indices)
        y_mean = []
        for xi in x:
            y_vals = y_indices[x_indices == xi]
            if len(y_vals) > 0:
                y_mean.append(np.mean(y_vals))

        if len(y_mean) < 10:
            return None, 0

        x = x[:len(y_mean)]
        y_mean = np.array(y_mean)

        def sine_func(x, amp, freq, phase, offset):
            return amp * np.sin(freq * x + phase) + offset

        try:
            popt, _ = curve_fit(
                sine_func,
                x,
                y_mean,
                p0=[20, 0.02, 0, 128],
                maxfev=10000
            )
            y_fit = sine_func(x, *popt)
            rmse = np.sqrt(np.mean((y_mean - y_fit) ** 2))
            return popt, rmse
        except Exception as e:
            print(f"Sine fit error: {e}")
            return None, float('inf')

    @staticmethod
    def analyze_crack_properties(mask):
        properties = {}

        labeled, num_features = label(mask > 0)
        crack_pixels = np.sum(mask > 0)
        properties['pixel_count'] = crack_pixels

        y_indices, x_indices = np.where(mask > 0)
        if len(x_indices) > 2:
            vx, vy, x, y = cv2.fitLine(np.column_stack([x_indices, y_indices]).astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
            angle = np.arctan2(vy[0], vx[0]) * 180 / np.pi
            properties['orientation_angle'] = angle

        # Connectivity
        properties['num_components'] = num_features

        return properties


def generate_synthetic_dataset(num_images=10, image_size=256, save_dir=None):
    generator = SyntheticCrackGenerator(image_size)

    synthetic_images = []
    synthetic_masks = []
    function_descriptions = []

    for i in range(2):
        img = generator.circle_crack(
            center_x=np.random.randint(50, 200),
            center_y=np.random.randint(50, 200),
            radius=np.random.randint(30, 80),
            thickness=2
        )
        synthetic_masks.append(img)
        function_descriptions.append(f"Circle: (x-cx)² + (y-cy)² = r²")

    for i in range(3):
        img = generator.sine_crack(
            amplitude=np.random.randint(20, 50),
            frequency=np.random.uniform(0.01, 0.05),
            thickness=2
        )
        synthetic_masks.append(img)
        function_descriptions.append(f"Sine: y = A*sin(f*x + p)")

    img = generator.exponential_crack(scale=0.01, thickness=2)
    synthetic_masks.append(img)
    function_descriptions.append("Exponential: y = e^(s*x)")

    for degree in [2, 3, 4]:
        coeffs = np.random.uniform(-0.001, 0.001, degree + 1)
        img = generator.polynomial_crack(coeffs, thickness=2)
        synthetic_masks.append(img)
        function_descriptions.append(f"Polynomial degree {degree}")

    for mask in synthetic_masks:
        noise = np.random.randint(0, 50, mask.shape)
        img = cv2.blur(mask.astype(np.float32), (3, 3))
        synthetic_images.append(img)

    return synthetic_images, synthetic_masks, function_descriptions
