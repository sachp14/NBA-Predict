# NBA-Predict: A points prediction TensorFlow Machine Learning Model
### Overview
NBA-Predict is a machine learning project using Google's machine learning framework TensorFlow. It's main goal as a model is to accurately predict an NBA player's points using a wide range of statistics, including but not limited to, recent points per game, usage percentage, opponent defensive rating, recent minutes trends, and more.
This project contains all files necessary to build the model on your own machine, from pulling the data from the nba_api, the largest community-maintained NBA statistic database, through to cleaning and processing data, and feature engineering, finally finishing with training and building the model.
Below will be overviews of all files and their intended purposes.

### data_collect.py
This python script does exactly what the title suggests: collects data from the nba_api. This script pulls from two endpoints in the nba_api. 
These two endpoints are the player-game logs, and the team-game logs. Player-game logs contains statistics of individual players for the games that they participated in, and team-game logs contains statistics of the entire team for games that they participated in. This python script forms 2 new csv files containing the necessary data for the model to train on.

### clean_data.py
This python script cleans the data and gets rid of invalid records that we do not want our final model to be trained on. The script gets rid of rows that contain missing data that is relevant to the training of the model, and gets rid of duplicate rows as well.

### features.py
This python scripts sets the features that we want to pass into our machine learning model. It handles calculating recent points-per-game, recent assists-per-game, and other complex data from the original data that was pulled. 

### train.py
This is the final python script and is the script that involves training the model and saving the model to the project. This script handles splitting the data into training, validation and testing data, and handles building the model and training it.


### Run Instructions
In order to run this project, the process is quite simple. First, you should set up a Python virtual environment. To do so first execute the following in your project directory terminal:
```bash
python -m venv venv
```
Then to activate your virtual environment, execute the following in your project directory terminal:

Windows:
```bash
.\venv\Scripts\Activate.ps1
```

MacOS/Linux:
```bash
./venv/bin/activate
```

Finally, we can install the required packages, which are outlined in the requirements.txt file. In your project directory terminal, execute the following:

```bash
pip install -r requirements.txt
```

From here, you're good to go! You should run the files in the order that they were described above, but for brevity, the order will be listed below:

data_collect.py > clean_data.py > features.py > train.py