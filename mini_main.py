from torchvision import datasets, transforms
from torchvision.transforms import v2
from torch.utils.data import DataLoader, random_split
from PIL import Image
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import time
import numpy as np
import os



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

    # Define transforms
    """
    transform = transforms.Compose([
        transforms.Resize((278, 278)),  # Adjust to your image size
        transforms.ToTensor(),
        # transforms.Normalize()
    ])
    """

    """    transform = v2.Compose([
        v2.Resize((278, 278)),
        v2.ToTensor()
    ])"""
    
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

        # plot_image_from_imagefolder(images, "load_data_image_2")

        with open(cwd + "/output.txt", "a") as f:
            print(images.shape, labels.shape, file=f)
        break

    return train_loader, train_data, test_loader, val_loader


def train_mlp(train_loader, train_data, n_input=3*278*278, input_shape=(3, 278*278), n_classes=34, batch_size=32, n_epochs=10,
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

    with open(cwd + "/output.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)
    # print(f'Number of test samples: {num_test_samples}')

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size
    with open(cwd + "/output.txt", "a") as f:
        print(f'Number of training batches: {num_batches_train}', file=f)
        print(f'Estimated number of training samples: {num_samples_train}', file=f)

    n_samples = num_train_samples  # Number of examples in training set 

    MLP = my_little_perceptron(n_input, hidden_size, n_classes)

    criterion = torch.nn.CrossEntropyLoss()  
    optimizer = torch.optim.SGD(MLP.parameters(), lr=learning_rate)

    total_count = 0
    rgb = input_shape[0]
    dimensions = input_shape[1]
    best_model = None
    best_loss = np.inf  # initialize with infinity so that first loss will definitely be better
    for epoch_no in range(n_epochs):
        for batch_no, (batch_inputs, batch_labels) in enumerate(train_loader):
            batch_inputs.size()
            start_timer = time.time()
            total_count += batch_size
            images = batch_inputs.view(batch_size, rgb, dimensions)
            MLP.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = MLP(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function

            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()

            if loss < best_loss:
                best_model = MLP.state_dict()
            
            if batch_no % summary_freq_batches==0:
                end_timer = time.time()
                time_elapsed = end_timer - start_timer
                with open(cwd + "/output.txt", "a") as f:
                    print(f'Epoch [{epoch_no+1}/{n_epochs}], Step [{batch_no+1}/{len(train_loader)}], Loss: {loss.item():.4f}, Time: {time_elapsed}', file=f)

    return best_model


def train_deepermlp_michi_augmented(train_loader, train_data, val_loader, n_input=3*278*278,
                                    input_shape=(3, 278*278), n_classes=34, batch_size=32, n_epochs=10, summary_freq_batches=10,
                                    learning_rate = 0.0001, hidden_size=500, criterion=torch.nn.CrossEntropyLoss()):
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

    with open(cwd + "/output.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)
    # print(f'Number of test samples: {num_test_samples}')

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size
    with open(cwd + "/output.txt", "a") as f:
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
            with open(cwd + "/output.txt", "a") as f:
                print(f'Epoch [{epoch_no} / {n_epochs}], TrainLoss: {loss_sum:.4f}, ValLoss: {loss_val_sum:.4f}, Time: {time_elapsed}', file=f)

    # Plotting the losses
    plt.figure(figsize=(10, 6))
    plt.plot(list_o_train_losses, label='Train Loss')
    plt.plot(list_o_val_losses, label='Eval Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Train and Eval Loss Over Epochs')
    plt.legend()
    plt.grid(True)
    plt.savefig('train_eval_loss_plot_mlp_' + n_epochs + 'epochs.png', dpi=900, bbox_inches='tight')

    return best_model


def train_large_cnn_michi_augmented(train_loader, train_data, val_loader, n_input=3*278*278,
                                    input_shape=(3, 278, 278), n_classes=34, batch_size=32, n_epochs=10, 
                                    learning_rate = 0.0001, hidden_size=500, criterion=torch.nn.CrossEntropyLoss()):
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

    with open(cwd + "/output.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)
    # print(f'Number of test samples: {num_test_samples}')

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size
    with open(cwd + "/output.txt", "a") as f:
        print(f'Number of training batches: {num_batches_train}', file=f)
        print(f'Estimated number of training samples: {num_samples_train}', file=f)

    n_samples = num_train_samples  # Number of examples in training set

    MLP = large_cnn(hidden_size, n_classes)

    optimizer = torch.optim.Adam(MLP.parameters(), lr=learning_rate)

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
            plot_image_from_imagefolder(images, "cnn_png_2")
            MLP.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = MLP(images)  # put data through model
            ######################################################
            # Debug Stuff Starts
            predictions = []
            confidences = []
            pred = outputs.data.max(1)[1]
            probs = F.softmax(outputs, dim=1)
            predictions.extend(pred.data.cpu().numpy())
            confidences.extend(probs.data.cpu().numpy())
            # Debug Stuff Ends
            ######################################################
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function
            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()
            loss_sum+=loss.item()
            list_o_train_losses.append(loss_sum)
        for batch_no, (batch_inputs, batch_labels) in enumerate(val_loader):
            images = batch_inputs.view(batch_size, rgb, height, width)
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
            with open(cwd + "/output.txt", "a") as f:
                print(f'Epoch [{epoch_no} / {n_epochs}], TrainLoss: {loss_sum/len(list_o_train_losses):.4f}, ValLoss: {loss_val_sum/len(list_o_val_losses):.4f}, Time: {time_elapsed}', file=f)

    # Plotting the losses
    plt.figure(figsize=(10, 6))
    plt.plot(list_o_train_losses, label='Train Loss')
    plt.plot(list_o_val_losses, label='Eval Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Train and Eval Loss Over Epochs')
    plt.legend()
    plt.grid(True)
    plt.savefig('train_eval_loss_plot_lcnn_1000epochs.png', dpi=900, bbox_inches='tight')

    return best_model


def train_deepermlp(train_loader, train_data, n_input=3*278*278, input_shape=(3, 278*278), n_classes=34, batch_size=32, n_epochs=10,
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

    with open(cwd + "/output.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)
    # print(f'Number of test samples: {num_test_samples}')

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size
    with open(cwd + "/output.txt", "a") as f:
        print(f'Number of training batches: {num_batches_train}', file=f)
        print(f'Estimated number of training samples: {num_samples_train}', file=f)

    n_samples = num_train_samples  # Number of examples in training set 

    MLP = deepermlp(n_input, hidden_size, n_classes)

    criterion = torch.nn.CrossEntropyLoss()  
    optimizer = torch.optim.SGD(MLP.parameters(), lr=learning_rate)

    total_count = 0
    rgb = input_shape[0]
    dimensions = input_shape[1]
    best_model = None
    best_loss = np.inf  # initialize with infinity so that first loss will definitely be better
    for epoch_no in range(n_epochs):
        for batch_no, (batch_inputs, batch_labels) in enumerate(train_loader):
            start_timer = time.time()
            total_count += batch_size
            images = batch_inputs.view(batch_size, rgb, dimensions)
            MLP.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = MLP(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function

            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()

            if loss < best_loss:
                best_model = MLP.state_dict()
            
            if batch_no % summary_freq_batches==0:
                end_timer = time.time()
                time_elapsed = end_timer - start_timer
                with open(cwd + "/output.txt", "a") as f:
                    print(f'Epoch [{epoch_no+1}/{n_epochs}], Step [{batch_no+1}/{len(train_loader)}], Loss: {loss.item():.4f}, Time: {time_elapsed}', file=f)

    return best_model


def train_small_cnn(train_loader, train_data, n_input=3*278*278, input_shape=(3, 278, 278), n_classes=34, batch_size=32, n_epochs=10,
            summary_freq_batches=10, learning_rate = 0.01, hidden_size=500, criterion=torch.nn.CrossEntropyLoss()):
    """
    This is the training function for the Multi-Layer-Perceptron. 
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

    with open(cwd + "/output.txt", "a") as f:
        print(f'Number of training samples: {num_train_samples}', file=f)
    # print(f'Number of test samples: {num_test_samples}')

    # Verify the number of batches and estimated samples in DataLoader
    num_batches_train = len(train_loader)
    num_samples_train = num_batches_train * train_loader.batch_size

    with open(cwd + "/output.txt", "a") as f:
        print(f'Number of training batches: {num_batches_train}', file=f)
        print(f'Estimated number of training samples: {num_samples_train}', file=f)

    n_samples = num_train_samples  # Number of examples in training set 

    scnn = small_cnn(hidden_size, n_classes)

    criterion = torch.nn.CrossEntropyLoss()  
    # optimizer = torch.optim.SGD(scnn.parameters(), lr=learning_rate)
    optimizer = torch.optim.Adam(scnn.parameters(), lr=learning_rate)

    total_count = 0
    rgb = input_shape[0]
    height = input_shape[1]
    width = input_shape[2]
    best_model = None
    best_loss = np.inf  # initialize with infinity so that first loss will definitely be better
    for epoch_no in range(n_epochs):
        for batch_no, (batch_inputs, batch_labels) in enumerate(train_loader):
            start_timer = time.time()
            total_count += batch_size
            images = batch_inputs.view(batch_size, rgb, height, width)
            scnn.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = scnn(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function

            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()

            if loss < best_loss:
                best_model = scnn.state_dict()
            
            if batch_no % summary_freq_batches==0:
                end_timer = time.time()
                time_elapsed = end_timer - start_timer
                with open(cwd + "/output.txt", "a") as f:
                    print(f'Epoch [{epoch_no+1}/{n_epochs}], Step [{batch_no+1}/{len(train_loader)}], Loss: {loss.item():.4f}, Time: {time_elapsed}', file=f)

    return best_model


def train_large_cnn(train_loader, train_data, n_input=3*278*278, input_shape=(3, 278*278), n_classes=34, batch_size=32, n_epochs=10,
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

    lcnn = large_cnn(hidden_size, n_classes)
    optimizer = torch.optim.SGD(lcnn.parameters(), lr=learning_rate)

    total_count = 0
    rgb = input_shape[0]
    height = input_shape[1]
    width = input_shape[2]
    best_model = None
    best_loss = np.inf  # initialize with infinity so that first loss will definitely be better
    for epoch_no in range(n_epochs):
        for batch_no, (batch_inputs, batch_labels) in enumerate(train_loader):
            start_timer = time.time()
            total_count += batch_size
            images = batch_inputs.view(batch_size, rgb, height, width)
            lcnn.train()  # put model into training mode
            optimizer.zero_grad()  # zero the gradient buffer
            outputs = lcnn(images)  # put data through model
            loss = criterion(outputs, batch_labels)  # calculate loss as predefined in loss function

            optimizer.zero_grad()  # put output through optimization
            loss.backward()
            optimizer.step()

            if loss < best_loss:
                best_model = lcnn.state_dict()
            
            if batch_no % summary_freq_batches==0:
                end_timer = time.time()
                time_elapsed = end_timer - start_timer
                with open(cwd + "/output.txt", "a") as f:
                    print(f'Epoch [{epoch_no+1}/{n_epochs}], Step [{batch_no+1}/{len(train_loader)}], Loss: {loss.item():.4f}, Time: {time_elapsed}', file=f)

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
        torch.save(best_model, os.getcwd() + "/model_storage/" + model_type + str(hidden_size) + "_epochs" + str(n_epochs) + "_batch_size" + str(batch_size) + "_lr" + learning_rate + ".pth")  # save best model
        
    except RuntimeError:
        torch.save(best_model, "/home/students/grosse/neural/model_storage/" + model_type + str(hidden_size) + "_epochs" + str(n_epochs) + "_batch_size" + str(batch_size) + "_lr" + learning_rate + ".pth")  # save best model

    cwd = os.getcwd()

    with open(cwd + "/output.txt", "a") as f:
        print("File has been saved.", file=f)


def plot_image_from_imagefolder(images, name="image_imagefolder"):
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


def alpha_to_color(image, color=(255, 255, 255)):
    image.load()  # Ensure image is loaded

    if image.mode == 'RGBA':
        # Replace transparency with given color and return as 'RGB'
        background = Image.new('RGB', image.size, color)
        background.paste(image, mask=image.split()[3])  # 3 is the alpha channel
        return background
    else:
        return image


def pil_loader_with_alpha(path):
    with open(path, 'rb') as f:
        img = Image.open(f)
        return alpha_to_color(img)


if __name__ == "__main__":
    train_loader, train_data, test_loader, val_loader = load_data_cyrillic(batch_size=64)

    # best_model = train_mlp(train_loader=train_loader, train_data=train_data, learning_rate=0.001)

    # save_model(best_model=best_model, model_type="mlp")

    # best_model = train_deepermlp(train_loader=train_loader, train_data=train_data)

    # save_model(best_model=best_model, model_type="lmlp")

    # best_model = train_small_cnn(train_loader=train_loader, train_data=train_data)

    # save_model(best_model=best_model, model_type="scnn")

    # best_model = train_large_cnn(train_loader=train_loader, train_data=train_data)

    # save_model(best_model=best_model, model_type="lcnn")

    # best_model = train_large_cnn_michi_augmented(train_loader=train_loader, train_data=train_data, learning_rate=0.001, val_loader=val_loader, n_epochs=100)
    
    # save_model(best_model=best_model, model_type="lcnn", n_epochs=100)

    # best_model = train_deepermlp_michi_augmented(train_loader=train_loader, train_data=train_data, learning_rate=0.001, val_loader=val_loader, n_epochs=100)

    # save_model(best_model=best_model, model_type="michilmlp", n_epochs=100)

    # best_model = train_large_cnn_michi_augmented(train_loader=train_loader, train_data=train_data, learning_rate=0.0001, val_loader=val_loader, n_epochs=100, hidden_size=250)
    
    # save_model(best_model=best_model, model_type="lcnn", n_epochs=100, hidden_size=250, learning_rate=0.0001)

    # best_model = train_deepermlp_michi_augmented(train_loader=train_loader, train_data=train_data, learning_rate=0.0001, val_loader=val_loader, n_epochs=100, hidden_size=250)

    # save_model(best_model=best_model, model_type="michilmlp", n_epochs=100, hidden_size=250, learning_rate=0.0001)
    
    # best_model = train_large_cnn_michi_augmented(train_loader=train_loader, train_data=train_data, learning_rate=0.01, val_loader=val_loader, n_epochs=100, hidden_size=250)
    
    # save_model(best_model=best_model, model_type="lcnn", n_epochs=100, hidden_size=250, learning_rate=0.01)

    # best_model = train_deepermlp_michi_augmented(train_loader=train_loader, train_data=train_data, learning_rate=0.01, val_loader=val_loader, n_epochs=100, hidden_size=250)

    # save_model(best_model=best_model, model_type="michilmlp", n_epochs=100, hidden_size=250, learning_rate=0.01)

    # best_model = train_large_cnn_michi_augmented(train_loader=train_loader, train_data=train_data, learning_rate=0.0001, val_loader=val_loader, n_epochs=100, hidden_size=250, batch_size=64)
    
    # save_model(best_model=best_model, model_type="lcnn", n_epochs=100, hidden_size=250, learning_rate=0.0001, batch_size=64)

    # best_model = train_deepermlp_michi_augmented(train_loader=train_loader, train_data=train_data, learning_rate=0.0001, val_loader=val_loader, n_epochs=100, hidden_size=250, batch_size=64)

    # save_model(best_model=best_model, model_type="michilmlp", n_epochs=100, hidden_size=250, learning_rate=0.0001, batch_size=64)

    # best_model = train_deepermlp_michi_augmented(train_loader=train_loader, train_data=train_data, learning_rate=0.0001, val_loader=val_loader, n_epochs=100, hidden_size=250, batch_size=64)

    # save_model(best_model=best_model, model_type="michilmlpCTC", n_epochs=100, hidden_size=250, learning_rate=0.0001, batch_size=64)
    
    # best_model = train_large_cnn_michi_augmented(train_loader=train_loader, train_data=train_data, learning_rate=0.0001, val_loader=val_loader, n_epochs=100, hidden_size=250, batch_size=64)
    
    # save_model(best_model=best_model, model_type="michilcnn", n_epochs=100, hidden_size=250, learning_rate=0.0001, batch_size=64)
