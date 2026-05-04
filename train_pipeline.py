import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import tensorflow as tf

from model import create_compiled_model, dice_coefficient
from data_utils import CrackDataset
from synthetic_analysis import (
    SyntheticCrackGenerator,
    CrackAnalyzer,
    generate_synthetic_dataset
)


class CrackDetectionPipeline:
    def __init__(self, data_dir, output_dir="results"):
        self.data_dir = data_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.model = None
        self.train_history = None

    def prepare_data(self, image_size=256):

        train_dir = Path(self.data_dir) / "Train"
        test_dir = Path(self.data_dir) / "Test"

        self.train_dataset = CrackDataset(train_dir, image_size=image_size, augment=True)
        self.test_dataset = CrackDataset(test_dir, image_size=image_size, augment=False)

        print(f"Training samples: {len(self.train_dataset)}")
        print(f"Test samples: {len(self.test_dataset)}")

    def visualize_data(self, num_samples=6):

        fig, axes = plt.subplots(num_samples, 2, figsize=(10, 3 * num_samples))

        for i in range(min(num_samples, len(self.train_dataset))):
            img, mask = self.train_dataset[i]

            axes[i, 0].imshow(img.squeeze(), cmap="gray")
            axes[i, 0].set_title(f"Sample {i+1} - Image")
            axes[i, 0].axis("off")

            axes[i, 1].imshow(mask, cmap="gray")
            axes[i, 1].set_title(f"Sample {i+1} - Mask")
            axes[i, 1].axis("off")

        plt.tight_layout()
        plt.savefig(self.output_dir / "01_data_visualization.png", dpi=150)
        print(f"Saved: {self.output_dir / '01_data_visualization.png'}")
        plt.close()

    def analyze_class_distribution(self):

        crack_pixels = 0
        background_pixels = 0

        for i in range(len(self.train_dataset)):
            _, mask = self.train_dataset[i]
            crack_pixels += np.sum(mask > 0)
            background_pixels += np.sum(mask == 0)

        total = crack_pixels + background_pixels

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Bar plot
        ax1.bar(["Background", "Cracks"], [background_pixels, crack_pixels], color=["blue", "red"])
        ax1.set_ylabel("Number of Pixels")
        ax1.set_title("Class Distribution (Imbalanced)")

        # Pie chart
        ax2.pie(
            [background_pixels, crack_pixels],
            labels=["Background", "Cracks"],
            autopct="%1.2f%%",
            colors=["blue", "red"]
        )
        ax2.set_title("Pixel Distribution (%)")

        plt.tight_layout()
        plt.savefig(self.output_dir / "02_class_distribution.png", dpi=150)
        print(f"Saved: {self.output_dir / '02_class_distribution.png'}")
        print(f"Imbalance ratio: {background_pixels / (crack_pixels + 1):.2f}:1")
        plt.close()

    def analyze_sample_cracks(self, num_samples=3):
        print(f"Analyzing {num_samples} real crack samples...")

        fig, axes = plt.subplots(num_samples, 3, figsize=(15, 4 * num_samples))
        analyzer = CrackAnalyzer()

        for idx in range(min(num_samples, len(self.train_dataset))):
            img, mask = self.train_dataset[idx]

            poly_coeffs, poly_rmse = analyzer.fit_polynomial(mask, degree=2)
            sine_coeffs, sine_rmse = analyzer.fit_sine(mask)
            props = analyzer.analyze_crack_properties(mask)

            axes[idx, 0].imshow(img.squeeze(), cmap="gray")
            axes[idx, 0].set_title(f"Sample {idx+1}")
            axes[idx, 0].axis("off")

            axes[idx, 1].imshow(mask, cmap="gray")
            axes[idx, 1].set_title(f"Mask - Pixels: {props['pixel_count']:.0f}")
            axes[idx, 1].axis("off")

            axes[idx, 2].text(
                0.05, 0.95,
                f"Polynomial Fit:\n"
                f"  RMSE: {poly_rmse:.2f}\n"
                f"  Coeffs: {poly_coeffs[:2] if poly_coeffs is not None else 'N/A'}\n\n"
                f"Sine Fit:\n"
                f"  RMSE: {sine_rmse:.2f}\n"
                f"  Amp: {sine_coeffs[0]:.2f if sine_coeffs is not None else 'N/A'}\n\n"
                f"Properties:\n"
                f"  Angle: {props.get('orientation_angle', 0):.1f}°\n"
                f"  Components: {props['num_components']}",
                transform=axes[idx, 2].transAxes,
                verticalalignment="top",
                fontfamily="monospace",
                fontsize=9,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5)
            )
            axes[idx, 2].axis("off")

        plt.tight_layout()
        plt.savefig(self.output_dir / "03_crack_mathematical_analysis.png", dpi=150)
        print(f"Saved: {self.output_dir / '03_crack_mathematical_analysis.png'}")
        plt.close()

    def generate_synthetic_cracks(self):

        synthetic_images, synthetic_masks, descriptions = generate_synthetic_dataset(
            num_images=10,
            image_size=256
        )

        # Visualize synthetic cracks
        fig, axes = plt.subplots(5, 2, figsize=(10, 15))
        axes = axes.flatten()

        for i, (img, mask, desc) in enumerate(zip(synthetic_images, synthetic_masks, descriptions)):
            axes[i].imshow(mask, cmap="gray")
            axes[i].set_title(f"{i+1}: {desc}", fontsize=9)
            axes[i].axis("off")

        plt.tight_layout()
        plt.savefig(self.output_dir / "04_synthetic_cracks.png", dpi=150)
        print(f"Saved: {self.output_dir / '04_synthetic_cracks.png'}")
        plt.close()

        return synthetic_images, synthetic_masks, descriptions

    def fit_functions_to_synthetic(self, synthetic_masks, descriptions):

        analyzer = CrackAnalyzer()
        results = []

        for i, mask in enumerate(synthetic_masks):
            poly_coeffs, poly_rmse = analyzer.fit_polynomial(mask, degree=2)
            sine_coeffs, sine_rmse = analyzer.fit_sine(mask)

            results.append({
                'index': i + 1,
                'original_function': descriptions[i],
                'polynomial_rmse': poly_rmse,
                'sine_rmse': sine_rmse,
                'poly_coeffs': poly_coeffs,
                'sine_coeffs': sine_coeffs
            })

        # Save results to file
        with open(self.output_dir / "05_inverse_problem_results.txt", "w") as f:
            for res in results:
                f.write(f"Sample {res['index']}: {res['original_function']}\n")
                f.write(f"  Polynomial RMSE: {res['polynomial_rmse']:.4f}\n")
                f.write(f"  Sine RMSE: {res['sine_rmse']:.4f}\n")
                if res['poly_coeffs'] is not None:
                    f.write(f"  Fitted Poly Coeffs: {res['poly_coeffs']}\n")
                if res['sine_coeffs'] is not None:
                    f.write(f"  Fitted Sine Params: A={res['sine_coeffs'][0]:.2f}, "
                           f"f={res['sine_coeffs'][1]:.4f}, p={res['sine_coeffs'][2]:.2f}\n")
                f.write("\n")

        print(f"Saved: {self.output_dir / '05_inverse_problem_results.txt'}")
        return results

    def create_tf_generators(self, batch_size=16, image_size=256):
        def train_gen():
            for i in range(len(self.train_dataset)):
                img, mask = self.train_dataset[i]
                img = np.expand_dims(img, -1)
                mask = np.expand_dims(mask, -1)
                yield img, mask

        def test_gen():
            for i in range(len(self.test_dataset)):
                img, mask = self.test_dataset[i]
                img = np.expand_dims(img, -1)
                mask = np.expand_dims(mask, -1)
                yield img, mask

        train_ds = tf.data.Dataset.from_generator(
            train_gen,
            output_types=(tf.float32, tf.float32),
            output_shapes=(tf.TensorShape([image_size, image_size, 1]),
                          tf.TensorShape([image_size, image_size, 1]))
        ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

        test_ds = tf.data.Dataset.from_generator(
            test_gen,
            output_types=(tf.float32, tf.float32),
            output_shapes=(tf.TensorShape([image_size, image_size, 1]),
                          tf.TensorShape([image_size, image_size, 1]))
        ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

        return train_ds, test_ds

    def train_model(self, epochs=50, batch_size=16):
        print("Training model...")

        self.model = create_compiled_model()
        train_ds, test_ds = self.create_tf_generators(batch_size=batch_size)

        self.train_history = self.model.fit(
            train_ds,
            epochs=epochs,
            validation_data=test_ds,
            verbose=1
        )

        self.model.save(self.output_dir / "crack_detection_model.h5")
        print(f"Model saved: {self.output_dir / 'crack_detection_model.h5'}")

    def plot_training_history(self):
        if self.train_history is None:
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 4))

        # Loss
        axes[0].plot(self.train_history.history["loss"], label="Train Loss")
        axes[0].plot(self.train_history.history["val_loss"], label="Val Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Training History - Loss")
        axes[0].legend()
        axes[0].grid(True)

        # Dice Coefficient
        axes[1].plot(self.train_history.history["dice_coefficient"], label="Train Dice")
        axes[1].plot(self.train_history.history["val_dice_coefficient"], label="Val Dice")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Dice Coefficient")
        axes[1].set_title("Training History - Dice Coefficient")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(self.output_dir / "06_training_history.png", dpi=150)
        print(f"Saved: {self.output_dir / '06_training_history.png'}")
        plt.close()

    def evaluate_model(self):
        print("Evaluating model...")

        _, test_ds = self.create_tf_generators()
        test_loss, test_dice, test_acc = self.model.evaluate(test_ds, verbose=0)

        print(f"\nTest Results:")
        print(f"  Loss: {test_loss:.4f}")
        print(f"  Dice Coefficient: {test_dice:.4f}")
        print(f"  Binary Accuracy: {test_acc:.4f}")

        # Save evaluation metrics
        with open(self.output_dir / "07_evaluation_metrics.txt", "w") as f:
            f.write("MODEL EVALUATION RESULTS\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Test Loss: {test_loss:.4f}\n")
            f.write(f"Test Dice Coefficient: {test_dice:.4f}\n")
            f.write(f"Test Binary Accuracy: {test_acc:.4f}\n\n")
        print(f"Saved: {self.output_dir / '07_evaluation_metrics.txt'}")

    def visualize_predictions(self, num_samples=6):
        print("Creating prediction visualizations...")

        fig, axes = plt.subplots(num_samples, 3, figsize=(12, 3 * num_samples))

        for i in range(min(num_samples, len(self.test_dataset))):
            img, mask = self.test_dataset[i]
            img_batch = np.expand_dims(np.expand_dims(img, 0), -1)

            pred = self.model.predict(img_batch, verbose=0)[0].squeeze()

            axes[i, 0].imshow(img.squeeze(), cmap="gray")
            axes[i, 0].set_title(f"Test Sample {i+1}")
            axes[i, 0].axis("off")

            axes[i, 1].imshow(mask, cmap="gray")
            axes[i, 1].set_title("Ground Truth")
            axes[i, 1].axis("off")

            axes[i, 2].imshow(pred, cmap="gray")
            axes[i, 2].set_title("Prediction")
            axes[i, 2].axis("off")

        plt.tight_layout()
        plt.savefig(self.output_dir / "08_predictions_comparison.png", dpi=150)
        print(f"Saved: {self.output_dir / '08_predictions_comparison.png'}")
        plt.close()


def main():
    # Configuration
    data_dir = "Conglomerate Concrete Crack Detection"
    output_dir = "results"

    # Initialize pipeline
    pipeline = CrackDetectionPipeline(data_dir, output_dir)

    # Practical tasks
    print("CRACK DETECTION - PRACTICAL IMPLEMENTATION")

    # 1. Data visualization and analysis
    pipeline.prepare_data(image_size=256)
    pipeline.visualize_data(num_samples=6)
    pipeline.analyze_class_distribution()

    # 2. Mathematical analysis of real cracks
    pipeline.analyze_sample_cracks(num_samples=3)

    # 3. Generate synthetic cracks
    synthetic_imgs, synthetic_masks, descriptions = pipeline.generate_synthetic_cracks()

    # 4. Inverse problem: fit functions to synthetic cracks
    pipeline.fit_functions_to_synthetic(synthetic_masks, descriptions)

    # 5. Train model
    pipeline.train_model(epochs=50, batch_size=16)
    pipeline.plot_training_history()

    # 6. Evaluate model
    pipeline.evaluate_model()
    pipeline.visualize_predictions(num_samples=6)

    print("All results saved to: " + output_dir)


if __name__ == "__main__":
    main()
