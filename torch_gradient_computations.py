import torch
import numpy as np
import matplotlib.pyplot as plt
import pickle
def ComputeGradsWithTorch(X, y, network_params):

    # torch requires arrays to be torch tensors
    Xt = torch.from_numpy(X).float()

    # will be computing the gradient w.r.t. these parameters
    W = torch.tensor(network_params['W'], dtype=torch.float32, requires_grad=True)
    b = torch.tensor(network_params['b'], dtype=torch.float32, requires_grad=True)
    
    N = X.shape[1]
    
    scores = torch.matmul(W, Xt)  + b

    ## give an informative name to this torch class
    apply_softmax = torch.nn.Softmax(dim=0)

    # apply softmax to each column of scores
    P = apply_softmax(scores)
    
    ## compute the loss
    loss = torch.mean(-torch.log(P[y, np.arange(N)]))    

    # compute the backward pass relative to the loss and the named parameters 
    #loss.backward()
    lam = 0
    cost = loss + lam * torch.sum(torch.multiply(W, W))
    cost.backward()

    # extract the computed gradients and make them numpy arrays 
    grads = {}
    grads['W'] = W.grad.numpy()
    grads['b'] = b.grad.numpy()

    return grads

# load a batch of training data
"""cifar_dir = 'Datasets/cifar-10-batches-py/'
with open(cifar_dir + 'data_batch_2', 'rb') as fo:
    dict = pickle.load(fo, encoding='bytes')

# extract the image data med cast to float from the dict dictionary.
# dict[b'data'] and we store it as X. It has size 10000 × 3072
X = dict[b'data'].astype(np.float64) / 255.0
X = X.transpose()
nn = X.shape[1]

# Reshape each image from a column vector to a 3D array
# an image of size 32 × 32 × 3
X_im = X.reshape((32, 32, 3, nn), order='F')
X_im = np.transpose(X_im, (1, 0, 2, 3))

# display the first 5 images
ni = 5
fig, axs = plt.subplots(1, ni, figsize=(10, 5))
for i in range(ni):
    axs[i].imshow(X_im[:, :, :, i])
    axs[i].axis('off')

plt.show()
# run from terminal
#plt.pause(1.0)"""


