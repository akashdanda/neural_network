import numpy as np
import matplotlib.pyplot as plt

# Creating 3 letters: A, B, C with 0s and 1s 5 * 6
A = [0, 0, 1, 1, 0, 0,
     0, 1, 0, 0, 1, 0,
     1, 1, 1, 1, 1, 1,
     1, 0, 0, 0, 0, 1,
     1, 0, 0, 0, 0, 1]

B = [0, 1, 1, 1, 1, 0,
     0, 1, 0, 0, 1, 0,
     0, 1, 1, 1, 1, 0,
     0, 1, 0, 0, 1, 0,
     0, 1, 1, 1, 1, 0]

C = [0, 1, 1, 1, 1, 0,
     0, 1, 0, 0, 0, 0,
     0, 1, 0, 0, 0, 0,
     0, 1, 0, 0, 0, 0,
     0, 1, 1, 1, 1, 0]

ans = [[1, 0, 0], #A
       [0, 1, 0], #B
       [0, 0, 1]] #C

# Shaping the numpy array
x = [A, B, C]
for i in range(len(x)):
    x[i] = np.array(x[i]).reshape(1, 30)

y = np.array(ans)

# Activation function: introduces non-linearity, complex patterns instead of just linear
def sigmoid(x):
    return(1/(1 + np.exp(-x)))

# Feedforward: how network makes predictions, guesses answer before network checks if its right
def f_forward(x, w1, w2):
    # hidden
    z1 = x.dot(w1)    
    a1 = sigmoid(z1) 
    z2 = a1.dot(w2)  
    a2 = sigmoid(z2) 
    return(a2)

# Back-propagation: adjust the weights and biases to reduce mistakes
def generate_wt(x, y):
    li = []
    for i in range(x * y):
        li.append(np.random.randn())
    return(np.array(li).reshape(x, y))

def back_prop(x, y, w1, w2, alpha):	
    z1 = x.dot(w1)
    a1 = sigmoid(z1) 
    z2 = a1.dot(w2)
    a2 = sigmoid(z2)
    
    d2 =(a2-y)
    d1 = np.multiply((w2.dot((d2.transpose()))).transpose(), 
                                (np.multiply(a1, 1-a1)))

    w1_adj = x.transpose().dot(d1)
    w2_adj = a1.transpose().dot(d2)
    
    w1 = w1-(alpha*(w1_adj))
    w2 = w2-(alpha*(w2_adj))
    
    return(w1, w2)

# Loss function: measures how wrong network predictions are
def loss(out, Y):
    s =(np.square(out-Y))
    s = np.sum(s)/len(Y)
    return(s)

# Training function
def train(x, Y, w1, w2, alpha = 0.01, epoch = 10):
    acc = []
    losss = []
    for j in range(epoch):
        l = []
        for i in range(len(x)):
            out = f_forward(x[i], w1, w2)
            l.append((loss(out, Y[i])))
            w1, w2 = back_prop(x[i], Y[i], w1, w2, alpha)
        print("epochs:", j + 1, "======== acc:", (1-(sum(l)/len(x)))*100) 
        acc.append((1-(sum(l)/len(x)))*100)
        losss.append(sum(l)/len(x))
    return(acc, losss, w1, w2)

# Initialize weights
w1 = generate_wt(30, 10)  # Input to hidden layer (30 -> 10)
w2 = generate_wt(10, 3)   # Hidden to output layer (10 -> 3)

# Train the network
print("Training the neural network...")
acc, losss, w1, w2 = train(x, y, w1, w2, 0.1, 100)

# Test the trained network
print("\nTesting the trained network:")
for i, letter in enumerate(['A', 'B', 'C']):
    prediction = f_forward(x[i], w1, w2)
    print(f"Letter {letter}: predicted {prediction.flatten()}, actual {y[i]}")
    predicted_class = np.argmax(prediction)
    actual_class = np.argmax(y[i])
    print(f"  Predicted class: {predicted_class}, Actual class: {actual_class}")
    print(f"  Correct: {'Yes' if predicted_class == actual_class else 'No'}")
    print()

# Plotting results
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot accuracy
ax1.plot(acc, 'b-', linewidth=2)
ax1.set_ylabel('Accuracy (%)')
ax1.set_xlabel('Epochs')
ax1.set_title('Training Accuracy Over Time')
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0, 100)

# Plot loss
ax2.plot(losss, 'r-', linewidth=2)
ax2.set_ylabel('Loss')
ax2.set_xlabel('Epochs')
ax2.set_title('Training Loss Over Time')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Visualize the letters
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
letters = ['A', 'B', 'C']
original_letters = [A, B, C]
for i, letter in enumerate(letters):
    axes[i].imshow(np.array(original_letters[i]).reshape(5, 6), cmap='gray')
    axes[i].set_title(f'Letter {letter}')
    axes[i].axis('off')
plt.tight_layout()
plt.show()

# Print final results
print(f"Final Accuracy: {acc[-1]:.2f}%")
print(f"Final Loss: {losss[-1]:.4f}")
print(f"Best Accuracy: {max(acc):.2f}% at epoch {acc.index(max(acc))+1}")
print(f"Lowest Loss: {min(losss):.4f} at epoch {losss.index(min(losss))+1}")