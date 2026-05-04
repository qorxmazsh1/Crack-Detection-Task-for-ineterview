import numpy as np
from pathlib import Path
import tensorflow as tf


class CrackDataset:
    def __init__(self, data_dir, image_size=256, augment=False):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.augment = augment

        self.image_paths = []
        self.mask_paths = []

        images_dir = self.data_dir / "images"
        masks_dir = self.data_dir / "masks"

        for img_file in sorted(images_dir.glob("*")):
            mask_file = masks_dir / img_file.name
            if mask_file.exists():
                self.image_paths.append(str(img_file))
                self.mask_paths.append(str(mask_file))

    def load_image(self, path):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Cannot load image: {path}")

        img = cv2.resize(img, (self.image_size, self.image_size))
        img = img.astype(np.float32) / 255.0
        return img

    def load_mask(self, path):
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Cannot load mask: {path}")

        mask = cv2.resize(mask, (self.image_size, self.image_size))
        mask = (mask > 127).astype(np.float32)
        return mask

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = self.load_image(self.image_paths[idx])
        mask = self.load_mask(self.mask_paths[idx])

        img = np.expand_dims(img, axis=-1)

        if self.augment:
            if np.random.random() > 0.5:
                img = np.fliplr(img)
                mask = np.fliplr(mask)

            angle = np.random.randint(-10, 10)
            img = self._rotate(img, angle)
            mask = self._rotate(mask, angle)

        return img, mask

    @staticmethod
    def _rotate(img, angle):
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(img, M, (w, h))


def create_tf_dataset(data_dir, batch_size=16, image_size=256, augment=False, split=None):
    dataset = CrackDataset(data_dir, image_size=image_size, augment=augment)

    if split:
        indices = np.arange(len(dataset))
        np.random.shuffle(indices)
        split_idx = int(len(dataset) * split)
        indices = indices[:split_idx]
        dataset.image_paths = [dataset.image_paths[i] for i in indices]
        dataset.mask_paths = [dataset.mask_paths[i] for i in indices]

    def generator():
        for i in range(len(dataset)):
            img, mask = dataset[i]
            yield img, mask

    tf_dataset = tf.data.Dataset.from_generator(
        generator,
        output_types=(tf.float32, tf.float32),
        output_shapes=(
            tf.TensorShape([image_size, image_size, 1]),
            tf.TensorShape([image_size, image_size])
        )
    )

    tf_dataset = tf_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return tf_dataset
