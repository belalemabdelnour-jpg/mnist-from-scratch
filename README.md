# MNIST Neural Network from Scratch (NumPy)

A 2-layer Neural Network built from scratch using pure **NumPy** (no TensorFlow, PyTorch, or Keras), trained on the MNIST digit dataset.

---

## Performance
- **Training Accuracy**: ~85% (after 500 iterations)
- **Validation (Dev) Accuracy**: ~85% on unseen test digits

---

## Acknowledgments & What Was Changed

This project is adapted from the popular Kaggle notebook [Simple MNIST NN from scratch](https://www.kaggle.com/code/wwsalmon/simple-mnist-nn-from-scratch-numpy-no-tf-keras) by **Samson Zhang**.

### What I added and improved:
1. **VS Code & Local Setup**: Removed all Kaggle-specific environment dependencies (`/kaggle/input/...`) so it runs locally out of the box in VS Code.
2. **Interactive Testing Tool (`predict.py`)**: Built a custom command-line tool that lets you enter any digit (`0`–`9`), pick random samples, or supply custom image files, displaying ASCII art of the digit along with confidence percentages.
3. **Pre-trained Weights (`mnist_weights.npz`)**: Included saved weights so anyone cloning this repository can test the network immediately without retraining.
4. **Bug Fixes & Numerical Stability**:
   - Fixed bias gradients (`db1`, `db2`) to sum across columns instead of collapsing to a single scalar.
   - Fixed softmax to subtract the max value, preventing exponential overflow.
   - Dynamic batch sizing `m` instead of relying on a global variable.
5. **Code Cleanup**: Refactored the codebase into clean, human-readable Python without bloated comments or boilerplate.

---

## Project Structure

- **`predict.py`**: Interactive testing tool to test individual digits, random samples, or your own drawings.
- **`mnist_nn.py`**: Model architecture, training loop, and evaluation script.
- **`mnist_nn.ipynb`**: Jupyter Notebook version for VS Code's notebook editor.
- **`mnist_weights.npz`**: Saved weights and biases for instant inference.
- **`simple-mnist-nn-from-scratch-numpy-no-tf-keras.ipynb`**: The original Kaggle notebook.

---

## How to Test the Model

Clone the repository and run:

```bash
python predict.py
```

- Type any digit **`0`–`9`** (e.g. `1`, `7`, `3`) to test that number.
- Type **`r`** to test a random digit from the dataset.
- Type an image filename (e.g. **`my_digit.png`**) to test your own drawing.
- Type **`q`** to quit.

You can also test a digit directly from the command line:
```bash
python predict.py 7
```

---

## How to Train from Scratch

Place the MNIST `train.csv` (from Kaggle's [Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer/data)) in the project root, then run:

```bash
python mnist_nn.py
```
Or open **`mnist_nn.ipynb`** in VS Code and click **Run All**.
