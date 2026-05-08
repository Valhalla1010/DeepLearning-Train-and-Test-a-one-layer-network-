Deep Learning

This program will train and test a one layer network with multiple outputs to classify images from the CIFAR-10 dataset. You will train the network using mini-batch gradient descent applied to a cost function that computes the cross-entropy loss of the classifier applied to the labelled training data and an L2 regularization term on the weight matrix.


Mathematical background

$$
s = Wx + b
$$

$$
p = SOFTMAX(s)
$$

where the matrix W has size K x d, the vector b is K x 1 and SOFTMAX is defined as

$$    
SOFTMAX(s) = \frac{exp(s)}{{1}^T exp(s)}
$$

The predicted class corresponds to the label with the highest probability:

$$
{k}^∗ = \arg max_{(1≤k≤K)}  {p_{1}, . . . , p_{k}}  
$$

a classification function

    -----     Wx        -----     z + b         -----    softmax(s)     -----
    | X | ---------->   | z |  ---------->      | s |   ---------->     | p |
    -----               -----                   -----                   -----
                          |                       |  
                          |                       |
                          |                       |
                          |                       |
                        -----                   -----
                        | W |                   | b |
                        -----                   -----


$$
J(D, \lambda, W, b) = \frac{1}{|D|}  \sum_{(x,y)\in D}  \ell_{\text{cross}} (x, y, W, b) + \lambda \sum_{i,j} W_{ij}^2
$$


Set up your environment

Create a new directory to hold all the Python files you will write for this
course:

    $ mkdir DirName
    $ cd DirName
    $ mkdir Datasets

Download the CIFAR-10 dataset stored in its Python format from this link.
Move the cifar-10-python.tar.gz file to the Datasets directory you have

just created, untarthe file and then move up to the parent directory.

    $ mv cifar-10-python.tar.gz DirName/Datasets
    $ cd DirName/Datasets
    $ tar xvfz cifar-10-python.tar.gz
    $ cd ..
