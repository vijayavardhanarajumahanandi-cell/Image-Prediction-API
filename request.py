"""
request.py — Test the Image Prediction API from command line
Usage: python request.py path/to/image.jpg
"""

import sys
import requests
from PIL import Image
import matplotlib.pyplot as plt

API_URL = "http://localhost:5000/predict"


def predict_image(image_path: str):
    # Show the image
    img = Image.open(image_path)
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"Image: {image_path}")
    plt.tight_layout()
    plt.show()

    # Send POST request to API
    with open(image_path, 'rb') as f:
        response = requests.post(API_URL, files={'image': f})

    if response.status_code == 200:
        result = response.json()
        print("\n=== Prediction Result ===")
        print(f"TensorFlow  → {result['tensorflow']['label']} "
              f"(confidence: {result['tensorflow']['confidence']:.2%})")
        print(f"PyTorch     → {result['pytorch']['label']} "
              f"(confidence: {result['pytorch']['confidence']:.2%})")
    else:
        print(f"Error: {response.status_code}")
        print(response.json())


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python request.py path/to/image.jpg")
        sys.exit(1)

    predict_image(sys.argv[1])
