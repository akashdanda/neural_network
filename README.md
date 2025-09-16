# Neural Network Letter Recognition

A simple feedforward neural network built from scratch in Python to recognize pixelated letters A, B, and C.

## Overview

This project implements a basic neural network using only NumPy and Matplotlib to classify 5×6 pixel representations of letters. The network learns to distinguish between three letters (A, B, C) using backpropagation and sigmoid activation functions.

## Features

- **From-scratch implementation**: No deep learning frameworks used
- **Feedforward neural network**: Input → Hidden → Output layer architecture
- **Backpropagation training**: Learns through gradient descent
- **Visual feedback**: Training progress plots and letter visualizations
- **Performance metrics**: Accuracy and loss tracking

## Network Architecture

```
Input Layer:   30 neurons (5×6 pixel letters flattened)
Hidden Layer:  10 neurons (with sigmoid activation)
Output Layer:  3 neurons (one-hot encoded for A, B, C)
```

## Letter Patterns

The network learns to recognize these 5×6 pixel patterns:

**Letter A:**
```
  ##  
 #  # 
######
#    #
#    #
```

**Letter B:**
```
 #### 
 #  # 
 #### 
 #  # 
 #### 
```

**Letter C:**
```
 #### 
 #    
 #    
 #    
 #### 
```

## Requirements

```python
numpy
matplotlib
```

Install with:
```bash
pip install numpy matplotlib
```

## Usage

1. **Run the complete script:**
   ```bash
   python neural_network.py
   ```

2. **The program will:**
   - Initialize random weights
   - Train for 100 epochs (default)
   - Display training progress
   - Show final predictions
   - Plot accuracy and loss curves
   - Visualize the input letters

## Key Functions

### Core Neural Network Functions

- **`sigmoid(x)`**: Activation function introducing non-linearity
- **`f_forward(x, w1, w2)`**: Forward propagation through the network
- **`back_prop(x, y, w1, w2, alpha)`**: Backpropagation for weight updates
- **`loss(out, Y)`**: Mean squared error loss function

### Training and Utilities

- **`generate_wt(x, y)`**: Random weight initialization
- **`train(x, Y, w1, w2, alpha, epoch)`**: Complete training loop with progress tracking

## Parameters

You can adjust these parameters in the training call:

```python
acc, losss, w1, w2 = train(x, y, w1, w2, alpha=0.1, epoch=100)
```

- **`alpha`**: Learning rate (default: 0.1)
- **`epoch`**: Number of training iterations (default: 100)

## Output

The program provides:

1. **Training Progress**: Epoch-by-epoch accuracy updates
2. **Final Predictions**: Network output vs. expected for each letter
3. **Performance Plots**: Accuracy and loss over time
4. **Letter Visualization**: 5×6 pixel grid display of input patterns
5. **Summary Statistics**: Best accuracy, lowest loss, final metrics

## Sample Output

```
Training the neural network...
epochs: 1 ======== acc: 23.45
epochs: 2 ======== acc: 34.67
...
epochs: 100 ======== acc: 98.76

Testing the trained network:
Letter A: predicted [0.98 0.01 0.01], actual [1 0 0]
  Predicted class: 0, Actual class: 0
  Correct: Yes

Final Accuracy: 98.76%
Final Loss: 0.0124
```

## How It Works

1. **Input Encoding**: Each 5×6 letter is flattened to a 30-element vector
2. **Forward Pass**: Input → Hidden (10 neurons) → Output (3 neurons)
3. **Loss Calculation**: Mean squared error between prediction and target
4. **Backpropagation**: Compute gradients and update weights
5. **Iteration**: Repeat for specified epochs

## Educational Value

This implementation demonstrates:

- Basic neural network concepts
- Gradient descent optimization  
- Activation functions and their role
- Training loop implementation
- Performance visualization
- From-scratch deep learning fundamentals

## Customization

To add more letters or modify the network:

1. **Add new letters**: Define new 5×6 patterns and update the answer matrix
2. **Change architecture**: Modify hidden layer size in `generate_wt()` calls
3. **Adjust training**: Change learning rate, epochs, or loss function
4. **Different patterns**: Use different input sizes (update reshape accordingly)

## Limitations

- Simple pattern recognition only
- No bias terms implemented
- Fixed architecture
- Basic gradient descent (no momentum or advanced optimizers)
- Small dataset (only 3 examples)

## License

This project is for educational purposes. Feel free to modify and experiment!

---

*Built with Python, NumPy, and Matplotlib for learning neural network fundamentals.*