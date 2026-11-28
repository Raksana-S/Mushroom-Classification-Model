This project uses H2O AutoML in R to classify mushrooms as edible or poisonous based on their characteristics. Data preparation includes cleaning column names, handling missing values, and converting categorical variables into factors.

The dataset is divided into training, validation, and test sets. AutoML trains and compares classification models using 5-fold cross-validation, and the leading model is selected based on AUC. The classification threshold is chosen by maximizing the F1 score on the validation set.

The final model is evaluated on the test set using Accuracy, AUC, and Gini. A confusion matrix is also displayed to compare actual and predicted classes. This project demonstrates a complete workflow from data preparation to classification and model evaluation
