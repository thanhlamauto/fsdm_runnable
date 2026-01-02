"""
Download and preprocess CIFAR100 dataset for FSDM training.
Creates pickle files in FC100 format (60/20/20 class split).
"""

import os
import pickle
import numpy as np
from torchvision.datasets import CIFAR100
import argparse

# FC100 class splits (based on superclasses)
# Reference: https://github.com/ElementAI/TADAM
FC100_SPLITS = {
    'train': [
        # aquatic mammals
        'beaver', 'dolphin', 'otter', 'seal', 'whale',
        # fish
        'aquarium_fish', 'flatfish', 'ray', 'shark', 'trout',
        # flowers
        'orchid', 'poppy', 'rose', 'sunflower', 'tulip',
        # food containers
        'bottle', 'bowl', 'can', 'cup', 'plate',
        # fruit and vegetables
        'apple', 'mushroom', 'orange', 'pear', 'sweet_pepper',
        # household electrical devices
        'clock', 'keyboard', 'lamp', 'telephone', 'television',
        # household furniture
        'bed', 'chair', 'couch', 'table', 'wardrobe',
        # insects
        'bee', 'beetle', 'butterfly', 'caterpillar', 'cockroach',
        # large carnivores
        'bear', 'leopard', 'lion', 'tiger', 'wolf',
        # large man-made outdoor things
        'bridge', 'castle', 'house', 'road', 'skyscraper',
        # large natural outdoor scenes
        'cloud', 'forest', 'mountain', 'plain', 'sea',
        # large omnivores and herbivores
        'camel', 'cattle', 'chimpanzee', 'elephant', 'kangaroo',
    ],
    'val': [
        # medium-sized mammals
        'fox', 'porcupine', 'possum', 'raccoon', 'skunk',
        # non-insect invertebrates
        'crab', 'lobster', 'snail', 'spider', 'worm',
        # people
        'baby', 'boy', 'girl', 'man', 'woman',
        # reptiles
        'crocodile', 'dinosaur', 'lizard', 'snake', 'turtle',
    ],
    'test': [
        # small mammals
        'hamster', 'mouse', 'rabbit', 'shrew', 'squirrel',
        # trees
        'maple_tree', 'oak_tree', 'palm_tree', 'pine_tree', 'willow_tree',
        # vehicles 1
        'bicycle', 'bus', 'motorcycle', 'pickup_truck', 'train',
        # vehicles 2
        'lawn_mower', 'rocket', 'streetcar', 'tank', 'tractor',
    ]
}

def download_and_process(data_dir):
    """Download CIFAR100 and create pickle files for FSDM training."""

    # Create output directory
    output_dir = os.path.join(data_dir, 'cifar100')
    os.makedirs(output_dir, exist_ok=True)

    print("Downloading CIFAR100 dataset...")
    # Download train and test sets
    train_dataset = CIFAR100(root=data_dir, train=True, download=True)
    test_dataset = CIFAR100(root=data_dir, train=False, download=True)

    # Combine all data
    all_images = np.concatenate([train_dataset.data, test_dataset.data], axis=0)
    all_labels = train_dataset.targets + test_dataset.targets

    # Get class names
    class_names = train_dataset.classes

    # Create mapping from class name to indices
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    # Organize images by class
    print("Organizing images by class...")
    class_images = {name: [] for name in class_names}
    for img, label in zip(all_images, all_labels):
        class_name = class_names[label]
        class_images[class_name].append(img)

    # Convert to numpy arrays
    for name in class_images:
        class_images[name] = np.stack(class_images[name], axis=0)
        print(f"  {name}: {class_images[name].shape}")

    # Create pickle files for each split
    for split_name, split_classes in FC100_SPLITS.items():
        print(f"\nProcessing {split_name} split ({len(split_classes)} classes)...")

        split_data = {}
        for class_name in split_classes:
            if class_name in class_images:
                split_data[class_name] = class_images[class_name]
                print(f"  Added {class_name}: {split_data[class_name].shape}")
            else:
                print(f"  WARNING: {class_name} not found!")

        # Save pickle file
        output_path = os.path.join(output_dir, f'{split_name}_cifar100.pkl')
        with open(output_path, 'wb') as f:
            pickle.dump(split_data, f)
        print(f"Saved: {output_path}")

    print("\n" + "="*50)
    print("Dataset preparation complete!")
    print(f"Files saved in: {output_dir}")
    print("="*50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='/workspace/few-shot-diffusion-models/data',
                        help='Directory to save the dataset')
    args = parser.parse_args()

    download_and_process(args.data_dir)
