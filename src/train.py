"""
[ ] Load MNIST and take 20 images. Get $X$ to (784, 20) with pixels divided by 255, and one-hot $Y$ to (10, 20).
[ ] Write update_params(params, grads, lr): $W^{[l]} := W^{[l]} - \alpha\, dW^{[l]}$, and the same for $b^{[l]}$
[ ] Train 784→128→10 with the normal 0.01 initialization, using all 20 images at every step. Start with $\alpha = 0.1$ and 1,000 steps.
[ ] Print the loss and accuracy every 100 steps
"""
import numpy as np
from mnist import load_mnist
from mlp import init_params, forward, backward, update_params

def checkmnist():

    rng = np.random.default_rng(1)
    # MNIST ships as two files: 60,000 train and 10,000 test images
    X_train, Y_train = load_mnist(split="train")
    X_test, Y_test = load_mnist(split="test")
    X_train, X_test = X_train / 255.0, X_test / 255.0

    num_epochs = 10
    batch_size = 64

    """
    [ ] Load all 60,000 training and 10,000 test images, and never train on the test set
    [ ] Each epoch: shuffle, then step through batches of 64. Use the same permutation for the columns of $X$ and $Y$, or the labels won't match the images.
    [ ] $\alpha = 0.1$, 10 epochs, normal 0.01 initialization
    [ ] After each epoch, print train loss, train accuracy and test accuracy
    """

    # Initialize once: the weights must carry over from batch to batch and epoch to epoch
    layer_dims = [784, 128, 10]
    params = init_params(layer_dims)
    lr = 0.1
    m = X_train.shape[1]

    for epoch in range(num_epochs):
        # One permutation for both, so each image column keeps its label column
        perm = rng.permutation(m)
        X_shuf, Y_shuf = X_train[:, perm], Y_train[:, perm]

        # One step per batch: 938 steps per epoch (937 x 64 + a final batch of 32)
        for i in range(0, m, batch_size):
            X_batch = X_shuf[:, i:i + batch_size]
            Y_batch = Y_shuf[:, i:i + batch_size]
            J, cache, dZ = forward(X_batch, Y_batch, params)
            grads = backward(dZ, cache)
            params = update_params(params, grads, lr)

        # Evaluate once per epoch, with the end-of-epoch params, on the full sets
        train_loss, train_acc = evaluate(X_train, Y_train, params)
        _, test_acc = evaluate(X_test, Y_test, params)
        print(f"Epoch {epoch + 1}/{num_epochs}: train loss={train_loss:.4f}, "
              f"train acc={train_acc:.4f}, test acc={test_acc:.4f}")


def evaluate(X, Y, params):
    """Loss and accuracy of params on (X, Y). Forward only, no update."""
    # forward returns (J, cache, dZ); predictions are A_L, stored in the last cache entry
    J, cache, _ = forward(X, Y, params)
    predictions = np.argmax(cache[-1][2], axis=0)
    accuracy = np.mean(predictions == np.argmax(Y, axis=0))
    return J, accuracy

if __name__ == "__main__":
    checkmnist()