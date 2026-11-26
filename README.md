# MNIST Neural Network from Scratch (NumPy)

A standalone 2-layer Neural Network built completely from scratch using NumPy (no TensorFlow, PyTorch, or Keras), adapted for **VS Code**.

## Project Files

- **`predict.py`**: Interactive testing tool to give the model any sample number or custom image and see the prediction with ASCII preview and confidence score.
- **`mnist_nn.py`**: Standalone Python script with `# %%` cell markers for training and evaluating in the VS Code terminal or interactive window.
- **`mnist_nn.ipynb`**: Clean Jupyter Notebook configured for VS Code's built-in notebook editor without any Kaggle paths.
- **`mnist_weights.npz`**: Saved trained model weights ($W^{[1]}, b^{[1]}, W^{[2]}, b^{[2]}$).
- **`simple-mnist-nn-from-scratch-numpy-no-tf-keras.ipynb`**: The original Kaggle notebook copy.

---

## How to Test the Model (`predict.py`)

Open the terminal in VS Code (`Ctrl + ~`) in `C:\Users\abdnour\Documents\MNIST project`:

### 1. Test by sample number directly:
```powershell
python predict.py 7
```
Output:
- Actual label vs Model prediction
- ASCII art rendering of the digit directly in your terminal
- Percentage confidence bar chart for all 10 digits
- High-resolution image saved to `test_result.png`

### 2. Interactive Mode:
```powershell
python predict.py
```
- Type any sample number (e.g. `0`, `42`, `150`) to test that sample.
- Type `r` to pick a random digit from the dataset.
- Type `q` to exit.

### 3. Test your own drawing / image:
You can draw a digit in Paint, save it as `digit.png`, and test it:
```powershell
python predict.py digit.png
```

---

## How to Retrain the Model
```powershell
python mnist_nn.py
```
Or open `mnist_nn.ipynb` in VS Code and click **Run All**.
