from sklearn.metrics import recall_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader, random_split
from torchvision.transforms import v2
from torchvision import datasets
from PIL import Image

import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch.nn as nn
import seaborn as sns
import pandas as pd
import numpy as np

import torch
import warnings
import time
import csv
import os
import re





class my_little_perceptron(nn.Module):
    """
    This perceptron takes a Linear input layer, two equally sized hidden layers, and a final output layer.
    In init, we define how large they are while in forward we see how they are effectively combined.
    """
    
    def __init__(self, n_input, hidden_size, n_classes):
        super(my_little_perceptron, self).__init__()
        self.fc1 = nn.Linear(n_input, hidden_size) 
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)  
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_size, n_classes)
    
    def forward(self, x):
        # Flatten the input tensor while keeping the batch size
        x = x.view(x.size(0), -1)
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.fc3(out)
        return out


class deepermlp(nn.Module):
    def __init__(self, n_input, hidden_size, n_classes):
        super(deepermlp, self).__init__()
        self.fc1 = nn.Linear(n_input, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.relu3 = nn.ReLU()
        self.fc4 = nn.Linear(hidden_size, n_classes)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.fc3(out)
        out = self.relu3(out)
        out = self.fc4(out)
        return out


class small_cnn(nn.Module):
    def __init__(self, hidden_size, n_classes):
        super(small_cnn, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.fc1 = nn.Linear(64 * 69 * 69, hidden_size)
        self.fc2 = nn.Linear(hidden_size, n_classes)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 69 * 69)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class large_cnn(nn.Module):
    def __init__(self, hidden_size, n_classes):
        super(large_cnn, self).__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.fc1 = nn.Linear(256 * 17 * 17, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, n_classes)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # Output: 139x139x32
        x = self.pool(F.relu(self.conv2(x)))  # Output: 69x69x64
        x = self.pool(F.relu(self.conv3(x)))  # Output: 34x34x128
        x = self.pool(F.relu(self.conv4(x)))  # Output: 17x17x256
        x = x.view(-1, 256 * 17 * 17)  # Flatten the tensor
        x = F.relu(self.fc1(x))  # Apply first fully connected layer with ReLU activation
        x = F.relu(self.fc2(x))  # Apply second fully connected layer with ReLU activation
        x = self.fc3(x)  # Apply third fully connected layer to get the final output
        return x


def load_data_cyrillic(path="/home/students/grosse/neural/project/Cyrillic", batch_size=32):
    """
    This function will load the cyrillic handwriting dataset from either the default path
    or a given path parameter or the relative path if the execution folder is "project".
    The batch_size used for the DataLoader can be given as a parameter as well.

    :Param path: String
    :Param batch_size: Int

    Returns: DataLoader, ImageFolder
    """

    transform = v2.Compose([
        v2.Resize((278, 278)),
        v2.ConvertImageDtype(torch.float32),
        v2.ToTensor()
    ])

    cwd = os.getcwd()
    root_path = cwd + "/Cyrillic"

    # Load datasets
    try:
        train_data = datasets.ImageFolder(root=root_path, transform=transform, loader=pil_loader_with_alpha)
    except FileNotFoundError:
        train_data = datasets.ImageFolder(root=path, transform=transform, loader=pil_loader_with_alpha)

    train_size = int(0.8 * len(train_data))
    val_size = int(0.1 * len(train_data))
    test_size = len(train_data) - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(train_data, [train_size, val_size, test_size])

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    for images, labels in train_loader:
        cwd = os.getcwd()

        with open(cwd + "/output.txt", "a") as f:
            print(images.shape, labels.shape, file=f)
        break

    return train_loader, train_data, test_loader, val_loader


def train_mlp(train_loader, train_data, val_loader, n_input=3*278*278, input_shape=(3, 278*278), n_classes=34, batch_size=32, n_epochs=10,
            summary_freq_batches=10, learning_rate = 0.01, hidden_size=500, criterion=torch.nn.CrossEntropyLoss()):
    """
    This is the training function for the Multi-Layer-Perceptron. 
    It takes a DataLoader and ImageFolder object as parameter to verify that the data is loaded correctly und afterwards 
    uses these objects to start the training.
    The other parameters give more fine controll to the specific training process. 
    The n_input gives the user the option to define the image dimensions on their own. (RGB, Height, Width)
    The input_shape defines the shape that the image as input has, default 3, 278*278. (RGB, Height*Width)
    The n_classes is dependant on the amount of letters the alphabet uses. (Here default is 34 because Russian uses 34)
    The batch_size *has* to be the same as the DataLoader has used, default is 32 as is in the Dataloader function.
    The n_epochs define the amount of epochs used for training.
    The summary_freq_batches describes how often we summarize during training. 
    The learning rate can be adjusted as one wants, default is 0.01.
    The hidden_size correlates to the amount of neurons per hidden layer, default is 500.
    The criterion is the loss function used, default Cross Entropy.
    Returns the model.dict for the best model.

    :Param train_loader: DataLoader
    :Param train_data: ImageFolder
    :Param n_input: Image Dimensions/Int
    :Param inut_shape: Tuple
    :Param n_classes: Int
    :Param batch_size: Int
    :Param n_epochs: Int
    :Param summary_freq_batches: Int
    :Param learning_rate: Int
    :Param hidden_size: Int
    :Param criterion: Torch_Loss

    :Returns: Dict
    """

    # Verify the number of samples in datasets
    num_train_samples = len(train_data)
    cwd = os.getcwd()

    with open(cwd + "/main_output.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size
    with open(cwd + "/main_output.txt", "a") as f:
        print(f'Number of training batches: {num_batches_train}', file=f)
        print(f'Estimated number of training samples: {num_samples_train}', file=f)

    MLP = my_little_perceptron(n_input, hidden_size, n_classes)

    optimizer = torch.optim.Adam(MLP.parameters(), lr=learning_rate)

    total_count = 0
    rgb = input_shape[0]
    dimensions = input_shape[1]
    best_model = None
    best_loss = np.inf  # initialize with infinity so that first loss will definitely be better
    list_o_train_losses = []
    list_o_val_losses = []
    for epoch_no in range(n_epochs):
        loss_sum = 0
        loss_val_sum = 0
        start_timer = time.time()
        for batch_no, (batch_inputs, batch_labels) in enumerate(train_loader):
            total_count += batch_size
            images = batch_inputs.view(batch_size, rgb, dimensions)
            MLP.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = MLP(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function

            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()

            loss_sum+=loss.item()
            list_o_train_losses.append(loss_sum)

        for batch_no, (batch_inputs, batch_labels) in enumerate(val_loader):
            images = batch_inputs.view(batch_size, rgb, dimensions)
            MLP.eval()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = MLP(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function
            loss_val_sum+=loss.item()
            list_o_val_losses.append(loss_val_sum)

        if loss < best_loss:
            best_model = MLP.state_dict()
        
        if epoch_no % 1==0:
            end_timer = time.time()
            time_elapsed = end_timer - start_timer
            with open(cwd + "/main_output.txt", "a") as f:
                print(f'Epoch [{epoch_no} / {n_epochs}], TrainLoss: {loss_sum:.4f}, ValLoss: {loss_val_sum:.4f}, Time: {time_elapsed}', file=f)

    return best_model


def train_deeper_mlp(train_loader, train_data, val_loader, n_input=3*278*278, input_shape=(3, 278*278), n_classes=34, batch_size=32, n_epochs=10,
            summary_freq_batches=10, learning_rate = 0.01, hidden_size=500, criterion=torch.nn.CrossEntropyLoss()):
    """
    This is the training function for the Multi-Layer-Perceptron. 
    It takes a DataLoader and ImageFolder object as parameter to verify that the data is loaded correctly und afterwards 
    uses these objects to start the training.
    The other parameters give more fine controll to the specific training process. 
    The n_input gives the user the option to define the image dimensions on their own. (RGB, Height, Width)
    The input_shape defines the shape that the image as input has, default 3, 278*278. (RGB, Height*Width)
    The n_classes is dependant on the amount of letters the alphabet uses. (Here default is 34 because Russian uses 34)
    The batch_size *has* to be the same as the DataLoader has used, default is 32 as is in the Dataloader function.
    The n_epochs define the amount of epochs used for training.
    The summary_freq_batches describes how often we summarize during training. 
    The learning rate can be adjusted as one wants, default is 0.01.
    The hidden_size correlates to the amount of neurons per hidden layer, default is 500.
    The criterion is the loss function used, default Cross Entropy.
    Returns the model.dict for the best model.

    :Param train_loader: DataLoader
    :Param train_data: ImageFolder
    :Param n_input: Image Dimensions/Int
    :Param inut_shape: Tuple
    :Param n_classes: Int
    :Param batch_size: Int
    :Param n_epochs: Int
    :Param summary_freq_batches: Int
    :Param learning_rate: Int
    :Param hidden_size: Int
    :Param criterion: Torch_Loss

    :Returns: Dict

    """

    # Verify the number of samples in datasets
    num_train_samples = len(train_data)
    # num_test_samples = len(test_data)
    cwd = os.getcwd()

    with open(cwd + "/main_output.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)
    # print(f'Number of test samples: {num_test_samples}')

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size
    with open(cwd + "/main_output.txt", "a") as f:
        print(f'Number of training batches: {num_batches_train}', file=f)
        print(f'Estimated number of training samples: {num_samples_train}', file=f)

    n_samples = num_train_samples  # Number of examples in training set 

    MLP = deepermlp(n_input, hidden_size, n_classes)

    optimizer = torch.optim.Adam(MLP.parameters(), lr=learning_rate)

    total_count = 0
    rgb = input_shape[0]
    dimensions = input_shape[1]
    best_model = None
    best_loss = np.inf  # initialize with infinity so that first loss will definitely be better
    list_o_train_losses = []
    list_o_val_losses = []
    for epoch_no in range(n_epochs):
        loss_sum = 0
        loss_val_sum = 0
        start_timer = time.time()
        for batch_no, (batch_inputs, batch_labels) in enumerate(train_loader):
            total_count += batch_size
            images = batch_inputs.view(batch_size, rgb, dimensions)
            MLP.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = MLP(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function

            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()

            loss_sum+=loss.item()
            list_o_train_losses.append(loss_sum)

        for batch_no, (batch_inputs, batch_labels) in enumerate(val_loader):
            images = batch_inputs.view(batch_size, rgb, dimensions)
            MLP.eval()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = MLP(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function
            loss_val_sum+=loss.item()
            list_o_val_losses.append(loss_val_sum)

        if loss < best_loss:
            best_model = MLP.state_dict()
        
        if epoch_no % 1==0:
            end_timer = time.time()
            time_elapsed = end_timer - start_timer
            with open(cwd + "/main_output.txt", "a") as f:
                print(f'Epoch [{epoch_no} / {n_epochs}], TrainLoss: {loss_sum:.4f}, ValLoss: {loss_val_sum:.4f}, Time: {time_elapsed}', file=f)

    return best_model


def train_small_cnn(train_loader, train_data, val_loader, n_input=3*278*278, input_shape=(3, 278, 278), n_classes=34, batch_size=32, n_epochs=10,
            summary_freq_batches=10, learning_rate = 0.01, hidden_size=500, criterion=torch.nn.CrossEntropyLoss()):
    """
    This is the training function for the Convolutional Neural Network. 
    It takes a DataLoader and ImageFolder object as parameter to verify that the data is loaded correctly und afterwards 
    uses these objects to start the training.
    The other parameters give more fine controll to the specific training process. 
    The n_input gives the user the option to define the image dimensions on their own. (RGB, Height, Width)
    The input_shape defines the shape that the image as input has, default 3, 278, 278. (RGB, Height, Width)
    The n_classes is dependant on the amount of letters the alphabet uses. (Here default is 34 because Russian uses 34)
    The batch_size *has* to be the same as the DataLoader has used, default is 32 as is in the Dataloader function.
    The n_epochs define the amount of epochs used for training.
    The summary_freq_batches describes how often we summarize during training. 
    The learning rate can be adjusted as one wants, default is 0.01.
    The hidden_size correlates to the amount of neurons per hidden layer, default is 500.
    The criterion is the loss function used, default Cross Entropy.
    Returns the model.dict for the best model.

    :Param train_loader: DataLoader
    :Param train_data: ImageFolder
    :Param n_input: Image Dimensions/Int
    :Param inut_shape: Tuple
    :Param n_classes: Int
    :Param batch_size: Int
    :Param n_epochs: Int
    :Param summary_freq_batches: Int
    :Param learning_rate: Int
    :Param hidden_size: Int
    :Param criterion: Torch_Loss

    :Returns: Dict

    """

    # Verify the number of samples in datasets
    num_train_samples = len(train_data)
    # num_test_samples = len(test_data)
    cwd = os.getcwd()

    with open(cwd + "/main_output.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)
    # print(f'Number of test samples: {num_test_samples}')

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size

    with open(cwd + "/main_output.txt", "a") as f:
        print(f'Number of training batches: {num_batches_train}', file=f)
        print(f'Estimated number of training samples: {num_samples_train}', file=f)

    n_samples = num_train_samples  # Number of examples in training set 

    scnn = small_cnn(hidden_size, n_classes)

    optimizer = torch.optim.Adam(scnn.parameters(), lr=learning_rate)

    total_count = 0
    rgb = input_shape[0]
    height = input_shape[1]
    width = input_shape[2]
    best_model = None
    best_loss = np.inf  # initialize with infinity so that first loss will definitely be better
    list_o_train_losses = []
    list_o_val_losses = []
    for epoch_no in range(n_epochs):
        loss_sum = 0
        loss_val_sum = 0
        start_timer = time.time()
        for batch_no, (batch_inputs, batch_labels) in enumerate(train_loader):
            total_count += batch_size
            images = batch_inputs.view(batch_size, rgb, height, width)
            scnn.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = scnn(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function

            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()

            loss_sum+=loss.item()
            list_o_train_losses.append(loss_sum)

        for batch_no, (batch_inputs, batch_labels) in enumerate(val_loader):
            images = batch_inputs.view(batch_size, rgb, height, width)
            scnn.eval()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = scnn(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function
            loss_val_sum+=loss.item()
            list_o_val_losses.append(loss_val_sum)

        if loss < best_loss:
            best_model = scnn.state_dict()
        
        if epoch_no % 1==0:
            end_timer = time.time()
            time_elapsed = end_timer - start_timer
            with open(cwd + "/main_output.txt", "a") as f:
                print(f'Epoch [{epoch_no} / {n_epochs}], TrainLoss: {loss_sum/len(list_o_train_losses):.4f}, ValLoss: {loss_val_sum/len(list_o_val_losses):.4f}, Time: {time_elapsed}', file=f)

    return best_model


def train_large_cnn(train_loader, train_data, val_loader, n_input=3*278*278, input_shape=(3, 278, 278), n_classes=34, batch_size=32, n_epochs=10,
            learning_rate = 0.01, hidden_size=500, criterion=torch.nn.CrossEntropyLoss()):
    """
    This is the training function for the Convolutional Neural Network. 
    It takes a DataLoader and ImageFolder object as parameter to verify that the data is loaded correctly und afterwards 
    uses these objects to start the training.
    The other parameters give more fine controll to the specific training process. 
    The n_input gives the user the option to define the image dimensions on their own. (RGB, Height, Width)
    The input_shape defines the shape that the image as input has, default 3, 278, 278. (RGB, Height, Width)
    The n_classes is dependant on the amount of letters the alphabet uses. (Here default is 34 because Russian uses 34)
    The batch_size *has* to be the same as the DataLoader has used, default is 32 as is in the Dataloader function.
    The n_epochs define the amount of epochs used for training.
    The summary_freq_batches describes how often we summarize during training. 
    The learning rate can be adjusted as one wants, default is 0.01.
    The hidden_size correlates to the amount of neurons per hidden layer, default is 500.
    The criterion is the loss function used, default Cross Entropy.
    Returns the model.dict for the best model.

    :Param train_loader: DataLoader
    :Param train_data: ImageFolder
    :Param n_input: Image Dimensions/Int
    :Param inut_shape: Tuple
    :Param n_classes: Int
    :Param batch_size: Int
    :Param n_epochs: Int
    :Param summary_freq_batches: Int
    :Param learning_rate: Int
    :Param hidden_size: Int
    :Param criterion: Torch_Loss

    :Returns: Dict

    """

    # Verify the number of samples in datasets
    num_train_samples = len(train_data)
    # num_test_samples = len(test_data)
    cwd = os.getcwd()

    with open(cwd + "/main_output.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)
    # print(f'Number of test samples: {num_test_samples}')

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size

    with open(cwd + "/main_output.txt", "a") as f:
        print(f'Number of training batches: {num_batches_train}', file=f)
        print(f'Estimated number of training samples: {num_samples_train}', file=f)

    lcnn = large_cnn(hidden_size, n_classes)

    optimizer = torch.optim.Adam(lcnn.parameters(), lr=learning_rate)

    total_count = 0
    rgb = input_shape[0]
    height = input_shape[1]
    width = input_shape[2]
    best_model = None
    best_loss = np.inf  # initialize with infinity so that first loss will definitely be better
    list_o_train_losses = []
    list_o_val_losses = []
    for epoch_no in range(n_epochs):
        loss_sum = 0
        loss_val_sum = 0
        start_timer = time.time()
        for batch_no, (batch_inputs, batch_labels) in enumerate(train_loader):
            total_count += batch_size
            images = batch_inputs.view(batch_size, rgb, height, width)
            lcnn.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = lcnn(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function

            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()

            loss_sum+=loss.item()
            list_o_train_losses.append(loss_sum)

        for batch_no, (batch_inputs, batch_labels) in enumerate(val_loader):
            images = batch_inputs.view(batch_size, rgb, height, width)
            lcnn.eval()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = lcnn(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function
            loss_val_sum+=loss.item()
            list_o_val_losses.append(loss_val_sum)

        if loss < best_loss:
            best_model = lcnn.state_dict()
        
        if epoch_no % 1==0:
            end_timer = time.time()
            time_elapsed = end_timer - start_timer
            with open(cwd + "/main_output.txt", "a") as f:
                print(f'Epoch [{epoch_no} / {n_epochs}], TrainLoss: {loss_sum/len(list_o_train_losses):.4f}, ValLoss: {loss_val_sum/len(list_o_val_losses):.4f}, Time: {time_elapsed}', file=f)

    return best_model


def save_model(best_model, model_type, hidden_size=500, n_epochs=10, batch_size=32, learning_rate=0.01):
    """
    This function will save a given model in the "model_strage" folder.
    The parameter best_model is the model to be saved.
    The parameter mdoel_type is the type of the model you want saved.
    The parameter hidden_size informs about how large the hidden layer size was, default is 500.
    The parameter n_epochs informs about the amount of epochs used during training, default is 10.

    :Param best_model: PyTorch Model
    :Param model_type: Str
    :Param hidden_size: Int
    :Param n_epochs: Int

    :Returns: None
    """

    try:
        torch.save(best_model, os.getcwd() + "/model_storage/" + model_type + str(hidden_size) + "_epochs" + str(n_epochs) + "_batch_size" + str(batch_size) + "_lr" + str(learning_rate) + ".pth")  # save best model
        
    except RuntimeError:
        torch.save(best_model, "/home/students/grosse/neural/model_storage/" + model_type + str(hidden_size) + "_epochs" + str(n_epochs) + "_batch_size" + str(batch_size) + "_lr" + str(learning_rate) + ".pth")  # save best model

    cwd = os.getcwd()

    with open(cwd + "/main_output.txt", "a") as f:
        print("File has been saved.", file=f)


def plot_image_from_imagefolder(images, name="image_imagefolder"):
    """
    This function will convert an image tensor into a matplotlib plotted image 
    and save it in the current directory with it's chosen name.

    :Param images: Tensor
    :Param name: String
    """

    # Assuming the images tensor has the shape (batch_size, 3, H, W)
    # We will plot the first image in the batch
    image = images[0]  # Select the first image from the batch
    
    # Convert the tensor image back to a numpy array for plotting
    image = image.permute(1, 2, 0).numpy()
    
    path = name + ".png"

    # Plot the image
    plt.imshow(image)
    plt.axis('off')
    plt.savefig(path, dpi=900, bbox_inches='tight')


def alpha_to_colour(image, colour=(255, 255, 255)):
    """
    This function gets an image with transparency and makes the transparency into the given colour, per default white.

    :Param image: png
    :param colour: List
    """
    image.load()  # Ensure image is loaded

    if image.mode == 'RGBA':
        # Replace transparency with given colour and return as 'RGB'
        background = Image.new('RGB', image.size, colour)
        background.paste(image, mask=image.split()[3])  # 3 is the alpha channel
        return background
    else:
        return image


def pil_loader_with_alpha(path):
    """
    This function removes transparent backgrounds via the alpha_to_colour function.
    Takes a path.

    :Param path: String

    :Returns: png
    """
    with open(path, 'rb') as f:
        img = Image.open(f)
        return alpha_to_colour(img)


def big_training_arc(type):
    """
    THIS IS A MOSTLY DEPRECATED LEGACY FUNCTION.
    This function will automatically train all four types of models with different predetermined hyperparamters.

    :Params: String

    :Returns: None
    
    """

    warnings.warn("This function is deprecated, please use manual training for faster results.", DeprecationWarning, stacklevel=2)

    hidden_sizes = (100, 250, 300, 400, 500, 1000)
    epoch_numbers = (10, 20, 100)
    batch_sizes = (16, 32, 64)
    learning_rates = (0.1, 0.01, 0.001, 0.0001)

    for hs in hidden_sizes:
        for en in epoch_numbers:
            for bs in batch_sizes:
                    for lr in learning_rates:
                        train_loader, train_data, test_loader, val_loader = load_data_cyrillic(batch_size=bs)

                        if type == "mlp":
                            best_model = train_mlp(train_loader=train_loader, train_data=train_data, val_loader=val_loader, hidden_size=hs, n_epochs=en, batch_size=bs)
                            save_model(best_model=best_model, model_type="smlp", hidden_size=hs, n_epochs=en, batch_size=bs)

                        elif type == "lmlp":
                            best_model = train_deeper_mlp(train_loader=train_loader, train_data=train_data, val_loader=val_loader, hidden_size=hs, n_epochs=en, batch_size=bs)
                            save_model(best_model=best_model, model_type="lmlp", hidden_size=hs, n_epochs=en, batch_size=bs)

                        elif type == "scnn":    
                            best_model = train_small_cnn(train_loader=train_loader, train_data=train_data, val_loader=val_loader, hidden_size=hs, n_epochs=en, batch_size=bs)
                            save_model(best_model=best_model, model_type="scnn", hidden_size=hs, n_epochs=en, batch_size=bs)

                        elif type == "lcnn":
                            best_model = train_large_cnn(train_loader=train_loader, train_data=train_data, val_loader=val_loader, hidden_size=hs, n_epochs=en, batch_size=bs)
                            save_model(best_model=best_model, model_type="lcnn", hidden_size=hs, n_epochs=en, batch_size=bs)


def evaluate_model(model, data_loader, device):
    """
    This function is used in the evaluation of the models and automatically runs all saved model dicts through every metric.

    :Param model: Model_Dict
    :Param data_loader: data_loader
    :Param device: String

    :Returns: int, int
    """

    model.eval()
    correct = 0
    total = 0
    loss = 0.0
    all_labels = []
    all_preds = []
    criterion = torch.nn.CrossEntropyLoss()

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss += criterion(outputs, labels).item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    accuracy = 100 * correct / total
    average_loss = loss / len(data_loader)
    recall = recall_score(all_labels, all_preds, average='macro')
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    return accuracy, average_loss, recall, f1


def run_evaluations(model_folder="/home/students/grosse/neural/project/model_storage", device='cpu', 
                    n_input=3*278*278, n_classes=34):
    """
    This function loads all models in the folder, runs the evaluation, and saves the results in the corresponding file.
    Takes a data_loader object for data_loader.
    Takes a String for the model_folder path.
    Takes a string for device specification.
    Takes an int for n_input amount.
    Takes an int for n_classes amount.

    :Param data_loader: data_loader
    :Param model_folder: String
    :Param device: String
    :Param n_input: int
    :Param n_classes: int

    :Returns: None
    """

    model_files = [f for f in os.listdir(model_folder) if f.endswith('.pth')]
    
    for model_file in model_files:
        # Load the model
        model_path = os.path.join(model_folder, model_file)

        hidden_size = extract_hidden_size(model_path)
        batch_size = extract_batch_size(model_path)

        if "lmlp" in model_path:
            model = deepermlp(n_input, hidden_size, n_classes)
        elif "mlp" in model_path:
            model = my_little_perceptron(n_input, hidden_size, n_classes)
        elif "scnn" in model_path:
            model = small_cnn(hidden_size, n_classes)
        elif "lcnn" in model_path:
            model = large_cnn(hidden_size, n_classes)
        else:
            print("Whoops, something went wrong :(")
        
        model.load_state_dict(torch.load(model_path, weights_only=True))
        model.to(device)
        
        # Run evaluation
        data_loader = load_test_data_cyrillic(batch_size=batch_size)
        accuracy, average_loss, recall, f1 = evaluate_model(model, data_loader, device)
        result_filename = model_file.replace('.pth', '_results.txt')

        try:
            result_path = os.getcwd() + "/model_results_storage/" + result_filename
            with open(result_path, 'w') as result_file:
                result_file.write(f'Model: {model_file}\n')
                result_file.write(f'Accuracy: {accuracy:.2f}%\n')
                result_file.write(f'Average Loss: {average_loss:.4f}\n')
                result_file.write(f'Recall: {recall:.4f}\n')
                result_file.write(f'F1-Score: {f1:.4f}\n')

            csv_file_path = os.path.join(os.getcwd(), "model_results_storage", "model_results.csv")
            file_exists = os.path.isfile(csv_file_path)

            with open(csv_file_path, 'a', newline='') as csv_file:
                writer = csv.writer(csv_file)
                if not file_exists:
                    writer.writerow(['Model', 'Accuracy', 'Average Loss', 'Recall', 'F1-Score'])
                writer.writerow([model_file, f'{accuracy:.2f}%', f'{average_loss:.4f}', f'{recall:.4f}', f'{f1:.4f}'])

        except FileNotFoundError:
            result_path = "/home/students/grosse/neural/project/model_results_storage/" + result_filename
            with open(result_path, 'w') as result_file:
                result_file.write(f'Model: {model_file}\n')
                result_file.write(f'Accuracy: {accuracy:.2f}%\n')
                result_file.write(f'Average Loss: {average_loss:.4f}\n')
                result_file.write(f'Recall: {recall:.4f}\n')
                result_file.write(f'F1-Score: {f1:.4f}\n')

            csv_file_path = "/home/students/grosse/neural/project/model_results_storage/model_results.csv"
            file_exists = os.path.isfile(csv_file_path)
            with open(csv_file_path, 'a', newline='') as csv_file:
                writer = csv.writer(csv_file)
                if not file_exists:
                    writer.writerow(['Model', 'Accuracy', 'Average Loss', 'Recall', 'F1-Score'])
                writer.writerow([model_file, f'{accuracy:.2f}%', f'{average_loss:.4f}', f'{recall:.4f}', f'{f1:.4f}'])


        print(f'Results saved for {model_file}.')


def extract_hidden_size(model_name):
    """
    This function automatically identifies the hidden_size factor of a given model using regex.
    Takes the model_name from a String.

    :Param model_name: String

    :Returns: int
    """

    pattern = r"[a-zA-Z]+(\d+)_epochs" # Define a regex pattern that captures the number after the model name and before "_epochs"
    
    match = re.search(pattern, model_name)
    
    if match:
        hidden_size = match.group(1)
        return int(hidden_size)  # Convert the hidden size to an integer
    else:
        raise ValueError("Hidden size not found in the model name")


def extract_batch_size(model_name):
    """
    This function automatically identifies the batch_size factor of a given model using regex.
    Takes the model_name from a String.

    :Param model_name: String

    :Returns: int
    """

    pattern = r"[a-zA-Z]+(\d+)_lr" # Define a regex pattern that captures the number after the model name and before "_epochs"
    
    match = re.search(pattern, model_name)
    
    if match:
        batch_size = match.group(1)
        return int(batch_size)  # Convert the batch size to an integer
    else:
        raise ValueError("batch size not found in the model name")


def load_test_data_cyrillic(batch_size):
    """
    This function is meant as an intermediary function to clean up the test_loader procurement.
    Takes a batch_size via integer.

    :Param batch_size: int

    :returns: data_loader    
    """
    
    train_loader, train_data, test_loader, val_loader = load_data_cyrillic(batch_size=batch_size)

    return test_loader


def plot_confusion_matrix(model, data_loader, device, class_names, 
                        path="/home/students/grosse/neural/project/model_results_storage/", name="conmat"):
    """
    Plots the confusion matrix for a given model and data_loader.
    """
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.savefig(path + name, dpi=900, bbox_inches='tight')


def plot_model_comparison(csv_file_path, metric='Accuracy', color_by=None, 
                        path="/home/students/grosse/neural/project/model_results_storage/"):
    # Read the CSV file into a DataFrame
    df = pd.read_csv(csv_file_path)
    
    # Create a scatter plot
    plt.figure(figsize=(10, 6))
    
    if color_by and color_by in df.columns:
        # Color points by a specific column (e.g., model type)
        groups = df.groupby(color_by)
        for name, group in groups:
            plt.scatter(group[metric], group.index, label=name)
    else:
        # Single color for all points
        plt.scatter(df[metric], df.index)
    
    # Add labels to each point
    for i, row in df.iterrows():
        plt.text(row[metric], i, row['Model'], fontsize=8, ha='right')
    
    plt.xlabel(metric)
    plt.ylabel('Models')
    plt.title(f'Model Comparison by {metric}')
    if color_by:
        plt.legend(title=color_by)
    plt.savefig(path + metric, dpi=900, bbox_inches='tight')



def compare_train_mlp(train_loader, train_data, val_loader, n_input=3*278*278, input_shape=(3, 278*278), n_classes=34, batch_size=32, n_epochs=10,
            summary_freq_batches=10, learning_rate = 0.01, hidden_size=500, criterion=torch.nn.CrossEntropyLoss()):
    """
    This is the training function for the Multi-Layer-Perceptron. 
    It takes a DataLoader and ImageFolder object as parameter to verify that the data is loaded correctly und afterwards 
    uses these objects to start the training.
    The other parameters give more fine controll to the specific training process. 
    The n_input gives the user the option to define the image dimensions on their own. (RGB, Height, Width)
    The input_shape defines the shape that the image as input has, default 3, 278*278. (RGB, Height*Width)
    The n_classes is dependant on the amount of letters the alphabet uses. (Here default is 34 because Russian uses 34)
    The batch_size *has* to be the same as the DataLoader has used, default is 32 as is in the Dataloader function.
    The n_epochs define the amount of epochs used for training.
    The summary_freq_batches describes how often we summarize during training. 
    The learning rate can be adjusted as one wants, default is 0.01.
    The hidden_size correlates to the amount of neurons per hidden layer, default is 500.
    The criterion is the loss function used, default Cross Entropy.
    Returns the model.dict for the best model.

    :Param train_loader: DataLoader
    :Param train_data: ImageFolder
    :Param n_input: Image Dimensions/Int
    :Param inut_shape: Tuple
    :Param n_classes: Int
    :Param batch_size: Int
    :Param n_epochs: Int
    :Param summary_freq_batches: Int
    :Param learning_rate: Int
    :Param hidden_size: Int
    :Param criterion: Torch_Loss

    :Returns: Dict
    """

    # Verify the number of samples in datasets
    num_train_samples = len(train_data)
    cwd = os.getcwd()

    with open(cwd + "/compare_smlp.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size
    with open(cwd + "/compare_smlp.txt", "a") as f:
        print(f'Number of training batches: {num_batches_train}', file=f)
        print(f'Estimated number of training samples: {num_samples_train}', file=f)

    MLP = my_little_perceptron(n_input, hidden_size, n_classes)

    optimizer = torch.optim.Adam(MLP.parameters(), lr=learning_rate)

    total_count = 0
    rgb = input_shape[0]
    dimensions = input_shape[1]
    best_model = None
    best_loss = np.inf  # initialize with infinity so that first loss will definitely be better
    list_o_train_losses = []
    list_o_val_losses = []
    for epoch_no in range(n_epochs):
        loss_sum = 0
        loss_val_sum = 0
        start_timer = time.time()
        for batch_no, (batch_inputs, batch_labels) in enumerate(train_loader):
            total_count += batch_size
            images = batch_inputs.view(batch_size, rgb, dimensions)
            MLP.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = MLP(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function

            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()

            loss_sum+=loss.item()
            list_o_train_losses.append(loss_sum)

        for batch_no, (batch_inputs, batch_labels) in enumerate(val_loader):
            images = batch_inputs.view(batch_size, rgb, dimensions)
            MLP.eval()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = MLP(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function
            loss_val_sum+=loss.item()
            list_o_val_losses.append(loss_val_sum)

        if loss < best_loss:
            best_model = MLP.state_dict()
        
        if epoch_no % 1==0:
            end_timer = time.time()
            time_elapsed = end_timer - start_timer
            with open(cwd + "/compare_smlp.txt", "a") as f:
                print(f'Epoch [{epoch_no} / {n_epochs}], TrainLoss: {loss_sum:.4f}, ValLoss: {loss_val_sum:.4f}, Time: {time_elapsed}', file=f)

    return best_model


def compare_train_deeper_mlp(train_loader, train_data, val_loader, n_input=3*278*278, input_shape=(3, 278*278), n_classes=34, batch_size=32, n_epochs=10,
            summary_freq_batches=10, learning_rate = 0.01, hidden_size=500, criterion=torch.nn.CrossEntropyLoss()):
    """
    This is the training function for the Multi-Layer-Perceptron. 
    It takes a DataLoader and ImageFolder object as parameter to verify that the data is loaded correctly und afterwards 
    uses these objects to start the training.
    The other parameters give more fine controll to the specific training process. 
    The n_input gives the user the option to define the image dimensions on their own. (RGB, Height, Width)
    The input_shape defines the shape that the image as input has, default 3, 278*278. (RGB, Height*Width)
    The n_classes is dependant on the amount of letters the alphabet uses. (Here default is 34 because Russian uses 34)
    The batch_size *has* to be the same as the DataLoader has used, default is 32 as is in the Dataloader function.
    The n_epochs define the amount of epochs used for training.
    The summary_freq_batches describes how often we summarize during training. 
    The learning rate can be adjusted as one wants, default is 0.01.
    The hidden_size correlates to the amount of neurons per hidden layer, default is 500.
    The criterion is the loss function used, default Cross Entropy.
    Returns the model.dict for the best model.

    :Param train_loader: DataLoader
    :Param train_data: ImageFolder
    :Param n_input: Image Dimensions/Int
    :Param inut_shape: Tuple
    :Param n_classes: Int
    :Param batch_size: Int
    :Param n_epochs: Int
    :Param summary_freq_batches: Int
    :Param learning_rate: Int
    :Param hidden_size: Int
    :Param criterion: Torch_Loss

    :Returns: Dict

    """

    # Verify the number of samples in datasets
    num_train_samples = len(train_data)
    # num_test_samples = len(test_data)
    cwd = os.getcwd()

    with open(cwd + "/compare_lmlp.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)
    # print(f'Number of test samples: {num_test_samples}')

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size
    with open(cwd + "/compare_lmlp.txt", "a") as f:
        print(f'Number of training batches: {num_batches_train}', file=f)
        print(f'Estimated number of training samples: {num_samples_train}', file=f)

    n_samples = num_train_samples  # Number of examples in training set 

    MLP = deepermlp(n_input, hidden_size, n_classes)

    optimizer = torch.optim.Adam(MLP.parameters(), lr=learning_rate)

    total_count = 0
    rgb = input_shape[0]
    dimensions = input_shape[1]
    best_model = None
    best_loss = np.inf  # initialize with infinity so that first loss will definitely be better
    list_o_train_losses = []
    list_o_val_losses = []
    for epoch_no in range(n_epochs):
        loss_sum = 0
        loss_val_sum = 0
        start_timer = time.time()
        for batch_no, (batch_inputs, batch_labels) in enumerate(train_loader):
            total_count += batch_size
            images = batch_inputs.view(batch_size, rgb, dimensions)
            MLP.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = MLP(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function

            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()

            loss_sum+=loss.item()
            list_o_train_losses.append(loss_sum)

        for batch_no, (batch_inputs, batch_labels) in enumerate(val_loader):
            images = batch_inputs.view(batch_size, rgb, dimensions)
            MLP.eval()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = MLP(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function
            loss_val_sum+=loss.item()
            list_o_val_losses.append(loss_val_sum)

        if loss < best_loss:
            best_model = MLP.state_dict()
        
        if epoch_no % 1==0:
            end_timer = time.time()
            time_elapsed = end_timer - start_timer
            with open(cwd + "/compare_lmlp.txt", "a") as f:
                print(f'Epoch [{epoch_no} / {n_epochs}], TrainLoss: {loss_sum:.4f}, ValLoss: {loss_val_sum:.4f}, Time: {time_elapsed}', file=f)

    return best_model


def compare_train_small_cnn(train_loader, train_data, val_loader, n_input=3*278*278, input_shape=(3, 278, 278), n_classes=34, batch_size=32, n_epochs=10,
            summary_freq_batches=10, learning_rate = 0.01, hidden_size=500, criterion=torch.nn.CrossEntropyLoss()):
    """
    This is the training function for the Convolutional Neural Network. 
    It takes a DataLoader and ImageFolder object as parameter to verify that the data is loaded correctly und afterwards 
    uses these objects to start the training.
    The other parameters give more fine controll to the specific training process. 
    The n_input gives the user the option to define the image dimensions on their own. (RGB, Height, Width)
    The input_shape defines the shape that the image as input has, default 3, 278, 278. (RGB, Height, Width)
    The n_classes is dependant on the amount of letters the alphabet uses. (Here default is 34 because Russian uses 34)
    The batch_size *has* to be the same as the DataLoader has used, default is 32 as is in the Dataloader function.
    The n_epochs define the amount of epochs used for training.
    The summary_freq_batches describes how often we summarize during training. 
    The learning rate can be adjusted as one wants, default is 0.01.
    The hidden_size correlates to the amount of neurons per hidden layer, default is 500.
    The criterion is the loss function used, default Cross Entropy.
    Returns the model.dict for the best model.

    :Param train_loader: DataLoader
    :Param train_data: ImageFolder
    :Param n_input: Image Dimensions/Int
    :Param inut_shape: Tuple
    :Param n_classes: Int
    :Param batch_size: Int
    :Param n_epochs: Int
    :Param summary_freq_batches: Int
    :Param learning_rate: Int
    :Param hidden_size: Int
    :Param criterion: Torch_Loss

    :Returns: Dict

    """

    # Verify the number of samples in datasets
    num_train_samples = len(train_data)
    # num_test_samples = len(test_data)
    cwd = os.getcwd()

    with open(cwd + "/compare_scnn.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)
    # print(f'Number of test samples: {num_test_samples}')

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size

    with open(cwd + "/compare_scnn.txt", "a") as f:
        print(f'Number of training batches: {num_batches_train}', file=f)
        print(f'Estimated number of training samples: {num_samples_train}', file=f)

    n_samples = num_train_samples  # Number of examples in training set 

    scnn = small_cnn(hidden_size, n_classes)

    optimizer = torch.optim.Adam(scnn.parameters(), lr=learning_rate)

    total_count = 0
    rgb = input_shape[0]
    height = input_shape[1]
    width = input_shape[2]
    best_model = None
    best_loss = np.inf  # initialize with infinity so that first loss will definitely be better
    list_o_train_losses = []
    list_o_val_losses = []
    for epoch_no in range(n_epochs):
        loss_sum = 0
        loss_val_sum = 0
        start_timer = time.time()
        for batch_no, (batch_inputs, batch_labels) in enumerate(train_loader):
            total_count += batch_size
            images = batch_inputs.view(batch_size, rgb, height, width)
            scnn.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = scnn(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function

            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()

            loss_sum+=loss.item()
            list_o_train_losses.append(loss_sum)

        for batch_no, (batch_inputs, batch_labels) in enumerate(val_loader):
            images = batch_inputs.view(batch_size, rgb, height, width)
            scnn.eval()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = scnn(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function
            loss_val_sum+=loss.item()
            list_o_val_losses.append(loss_val_sum)

        if loss < best_loss:
            best_model = scnn.state_dict()
        
        if epoch_no % 1==0:
            end_timer = time.time()
            time_elapsed = end_timer - start_timer
            with open(cwd + "/compare_scnn.txt", "a") as f:
                print(f'Epoch [{epoch_no} / {n_epochs}], TrainLoss: {loss_sum/len(list_o_train_losses):.4f}, ValLoss: {loss_val_sum/len(list_o_val_losses):.4f}, Time: {time_elapsed}', file=f)

    return best_model


def compare_train_large_cnn(train_loader, train_data, val_loader, n_input=3*278*278, input_shape=(3, 278, 278), n_classes=34, batch_size=32, n_epochs=10,
            learning_rate = 0.01, hidden_size=500, criterion=torch.nn.CrossEntropyLoss()):
    """
    This is the training function for the Convolutional Neural Network. 
    It takes a DataLoader and ImageFolder object as parameter to verify that the data is loaded correctly und afterwards 
    uses these objects to start the training.
    The other parameters give more fine controll to the specific training process. 
    The n_input gives the user the option to define the image dimensions on their own. (RGB, Height, Width)
    The input_shape defines the shape that the image as input has, default 3, 278, 278. (RGB, Height, Width)
    The n_classes is dependant on the amount of letters the alphabet uses. (Here default is 34 because Russian uses 34)
    The batch_size *has* to be the same as the DataLoader has used, default is 32 as is in the Dataloader function.
    The n_epochs define the amount of epochs used for training.
    The summary_freq_batches describes how often we summarize during training. 
    The learning rate can be adjusted as one wants, default is 0.01.
    The hidden_size correlates to the amount of neurons per hidden layer, default is 500.
    The criterion is the loss function used, default Cross Entropy.
    Returns the model.dict for the best model.

    :Param train_loader: DataLoader
    :Param train_data: ImageFolder
    :Param n_input: Image Dimensions/Int
    :Param inut_shape: Tuple
    :Param n_classes: Int
    :Param batch_size: Int
    :Param n_epochs: Int
    :Param summary_freq_batches: Int
    :Param learning_rate: Int
    :Param hidden_size: Int
    :Param criterion: Torch_Loss

    :Returns: Dict

    """

    # Verify the number of samples in datasets
    num_train_samples = len(train_data)
    # num_test_samples = len(test_data)
    cwd = os.getcwd()

    with open(cwd + "/compare_lcnn_output.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)
    # print(f'Number of test samples: {num_test_samples}')

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size

    with open(cwd + "/compare_lcnn__output.txt", "a") as f:
        print(f'Number of training batches: {num_batches_train}', file=f)
        print(f'Estimated number of training samples: {num_samples_train}', file=f)

    lcnn = large_cnn(hidden_size, n_classes)

    optimizer = torch.optim.Adam(lcnn.parameters(), lr=learning_rate)

    total_count = 0
    rgb = input_shape[0]
    height = input_shape[1]
    width = input_shape[2]
    best_model = None
    best_loss = np.inf  # initialize with infinity so that first loss will definitely be better
    list_o_train_losses = []
    list_o_val_losses = []
    for epoch_no in range(n_epochs):
        loss_sum = 0
        loss_val_sum = 0
        start_timer = time.time()
        for batch_no, (batch_inputs, batch_labels) in enumerate(train_loader):
            total_count += batch_size
            images = batch_inputs.view(batch_size, rgb, height, width)
            lcnn.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = lcnn(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function

            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()

            loss_sum+=loss.item()
            list_o_train_losses.append(loss_sum)

        for batch_no, (batch_inputs, batch_labels) in enumerate(val_loader):
            images = batch_inputs.view(batch_size, rgb, height, width)
            lcnn.eval()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = lcnn(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function
            loss_val_sum+=loss.item()
            list_o_val_losses.append(loss_val_sum)

        if loss < best_loss:
            best_model = lcnn.state_dict()
        
        if epoch_no % 1==0:
            end_timer = time.time()
            time_elapsed = end_timer - start_timer
            with open(cwd + "/compare_lcnn_output.txt", "a") as f:
                print(f'Epoch [{epoch_no} / {n_epochs}], TrainLoss: {loss_sum/len(list_o_train_losses):.4f}, ValLoss: {loss_val_sum/len(list_o_val_losses):.4f}, Time: {time_elapsed}', file=f)

    return best_model



if __name__ == "__main__":

    # run_evaluations()

    # big_training_arc(type="mlp")

    # csv_file_path = "/home/students/grosse/neural/project/model_results_storage/model_results.csv"

    # print("Hello :)")
    # plot_model_comparison(csv_file_path, metric='Accuracy', color_by="Model")

    train_loader, train_data, test_loader, val_loader = load_data_cyrillic()

    best_smlp = compare_train_mlp(train_loader, train_data, val_loader)
    best_lmlp = compare_train_deeper_mlp(train_loader, train_data, val_loader)
    best_scnn = compare_train_small_cnn(train_loader, train_data, val_loader)
    best_lcnn = compare_train_large_cnn(train_loader, train_data, val_loader)
