import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

def relu(Z):
    return np.maximum(Z, 0)

def softmax(Z):
    exp_Z = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)

def forward_prop(X, W1, b1, W2, b2):
    Z1 = W1.dot(X) + b1
    A1 = relu(Z1)
    Z2 = W2.dot(A1) + b2
    return softmax(Z2)

def load_weights(path="mnist_weights.npz"):
    if not os.path.exists(path):
        print("Weights not found. Run mnist_nn.py first.")
        sys.exit(1)
    data = np.load(path)
    return data["W1"], data["b1"], data["W2"], data["b2"]

def draw_digit(pixels):
    chars = " .:-=+*#%@"
    print("\n   +" + "-" * 28 + "+")
    for r in range(28):
        row = "   |"
        for c in range(28):
            val = pixels[r, c]
            idx = min(int((val / 255.0) * len(chars)), len(chars) - 1)
            row += chars[idx]
        row += "|"
        print(row)
    print("   +" + "-" * 28 + "+\n")

def show_probabilities(probs, pred):
    print("   Probabilities:")
    for d in range(10):
        p = probs[d, 0] * 100
        bar = "█" * int(p / 4)
        marker = " <== prediction" if d == pred else ""
        print(f"     {d}: {p:5.1f}%  |{bar:<25}|{marker}")

def test_digit(digit, W1, b1, W2, b2, df):
    matches = df[df["label"] == digit]
    if len(matches) == 0:
        print(f"No samples for digit {digit}")
        return

    sample = matches.sample(1).iloc[0]
    raw_pixels = sample.iloc[1:].values.astype(np.float32)
    X = (raw_pixels / 255.0).reshape(784, 1)

    probs = forward_prop(X, W1, b1, W2, b2)
    pred = int(np.argmax(probs, axis=0)[0])
    confidence = probs[pred, 0] * 100

    print("-" * 45)
    print(f"Input: {digit} | Model Predicts: {pred} ({confidence:.1f}% confidence)")
    print("-" * 45)

    pixels_2d = raw_pixels.reshape(28, 28)
    draw_digit(pixels_2d)
    show_probabilities(probs, pred)

def test_row(idx, W1, b1, W2, b2, df):
    if idx < 0 or idx >= len(df):
        print(f"Index out of range (0 to {len(df)-1})")
        return

    row = df.iloc[idx]
    true_label = int(row.iloc[0])
    raw_pixels = row.iloc[1:].values.astype(np.float32)
    X = (raw_pixels / 255.0).reshape(784, 1)

    probs = forward_prop(X, W1, b1, W2, b2)
    pred = int(np.argmax(probs, axis=0)[0])
    confidence = probs[pred, 0] * 100

    print("-" * 45)
    print(f"Row #{idx} | True Label: {true_label} | Prediction: {pred} ({confidence:.1f}%)")
    print("-" * 45)

    pixels_2d = raw_pixels.reshape(28, 28)
    draw_digit(pixels_2d)
    show_probabilities(probs, pred)

def test_image(img_path, W1, b1, W2, b2):
    if not os.path.exists(img_path):
        print(f"File '{img_path}' not found.")
        return

    img = Image.open(img_path).convert("L")
    arr = np.array(img, dtype=np.float32)

    if np.mean(arr) > 127:
        arr = 255.0 - arr

    coords = np.argwhere(arr > 30)
    if coords.size == 0:
        print("Image is empty.")
        return

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = Image.fromarray(arr.astype(np.uint8)).crop((x0, y0, x1, y1))

    w, h = cropped.size
    ratio = 20.0 / max(w, h)
    new_w, new_h = max(1, int(w * ratio)), max(1, int(h * ratio))
    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), color=0)
    canvas.paste(resized, ((28 - new_w) // 2, (28 - new_h) // 2))

    pixels_2d = np.array(canvas, dtype=np.float32)
    X = (pixels_2d / 255.0).reshape(784, 1)

    probs = forward_prop(X, W1, b1, W2, b2)
    pred = int(np.argmax(probs, axis=0)[0])
    confidence = probs[pred, 0] * 100

    print("-" * 45)
    print(f"Image: {img_path} | Prediction: {pred} ({confidence:.1f}%)")
    print("-" * 45)

    draw_digit(pixels_2d)
    show_probabilities(probs, pred)

def main():
    W1, b1, W2, b2 = load_weights()
    print("Loaded model weights.")
    
    print("Loading dataset...")
    df = pd.read_csv("train.csv")

    if len(sys.argv) > 1:
        arg = sys.argv[1].strip()
        if arg.isdigit() and len(arg) == 1:
            test_digit(int(arg), W1, b1, W2, b2, df)
        elif arg.isdigit():
            test_row(int(arg), W1, b1, W2, b2, df)
        elif arg.lower() == "r":
            test_row(np.random.randint(0, len(df)), W1, b1, W2, b2, df)
        else:
            test_image(arg, W1, b1, W2, b2)
        return

    print("\nType a digit (0-9), 'r' for random, a filename (like digit.png), or 'q' to quit.\n")

    while True:
        try:
            cmd = input("Digit (0-9): ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not cmd:
            continue
        if cmd.lower() in ("q", "quit", "exit"):
            break

        if cmd.isdigit() and len(cmd) == 1:
            test_digit(int(cmd), W1, b1, W2, b2, df)
        elif cmd.isdigit():
            test_row(int(cmd), W1, b1, W2, b2, df)
        elif cmd.lower() == "r":
            test_row(np.random.randint(0, len(df)), W1, b1, W2, b2, df)
        else:
            test_image(cmd, W1, b1, W2, b2)

if __name__ == "__main__":
    main()
