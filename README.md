# NNAA Russian Handwriting


## Preamble

This is a copy of the original repository created as a seminar project and migrated to Github.  


## Getting started

This is the offical README for the "Russian Handwriting Optical Deconstruction Entitiy System" for the Seminar "Introduction to Neural Networks and Sequence to Sequence Learning" by Michael Staniek.  
In the following lines we will look at how to run the code properly.  


## Add your files

The models themselves will have to be either trained again or requested from the owner of this repository due to the nature of GitLab procedure.  
The Data used for this can be accessed [here](https://github.com/GregVial/CoMNIST). (Last checked 28.09.2024)


## Integrate with your tools

For historical accuracy the files ['mini_main.py'](mini_main.py) and ['testing_grounds.py'](testing_grounds.py) were kept since these were mainly used to test out new potential features as well as act as a secondary main function to keep any newly produced bugs from entering the ['main.py'](main.py) file.  
Due to them being essentially bug testing and fixing files, the owner of this repistory does not recommend using the files for anything but legacy code specific purposes. For anything related to proper code function please refer to ['main.py'](main.py).


## Collaborate with your team

This repository was created and maintained by [Dominik Grosse](https://github.com/Tumble3). 
Other maintainers include but are not limited to:
- [Michael Staniek](https://gitlab.cl.uni-heidelberg.de/staniek)


## Test and Deploy

To recreate the data and models used in the paper the file ['main.py'](main.py) should be used. In there one can find the four defined neural network structures at the top of the file. After these the main functions for loading, preprocessing and applying the data can be found as well as different functions for saving and loading mdoels or evaluating given models.  
At line 1057 the executable part of the code can be accessed. 
A few example code lines have been provided so that one can easily find out how to work and adapt the code for different tasks.  
Please note that the paths will need to be adapted since most of the default paths are absolute paths used for ease of debugging.  


## Installation

This project runs independently in it's own ecosystem.  
A ['requirements.txt'](requirements.txt) file has been provided to recreate the pip virtual environment.  
The project has been created using a python 3.7 version. Other python versions might work but are not guaranteed to. If you choose a different version you work at your own peril.


## Usage

Examples can be found in the last lines of ['main.py'](main.py).  
All of the performances can be found in ['model_results_storage/model_results.csv'](model_results_storage/model_results.csv).


## Project status

The project is finished as far as the seminar is concerned but maybe in the future it will recieve some updates concerning reading whole sentences. 

