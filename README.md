# decodelab_task2
basic data classification model (KNN + iris dataset) using sklearn, decode lab ai internship task


# Project 2 - Data Classification Using AI

part of my decode lab ai internship tasks

## what it is

a basic classification model trained on a small dataset. used the iris dataset which comes built into sklearn already so no need to download any csv file separately, made things easier

## what it does
1. loads the dataset and prints some basic info (how many samples, features, checks if classes are balanced)
2. splits data into training and testing sets (80/20 split, stratified so each class is represented fairly in both)
3. scales the features and trains a KNN (k nearest neighbors) classifier
4. evaluates the model - prints accuracy, classification report, and confusion matrix
5. bonus thing i added - tests a few different values of k to see which works best
6. also runs one made up sample through the trained model at the end just to show it actually working on new data

## how to run

install the required library first:
```
pip install scikit-learn
```

then just run:
```
python proj2_classification.py
```

## results

got around 93% accuracy on the test set, it does change slightly depending on which value of k is used and how the data gets split

## notes

only tried KNN here since it was simple to understand and reason about (task said "simple classification algorithm"). would be worth comparing against other models like decision tree or SVM if i get time later
