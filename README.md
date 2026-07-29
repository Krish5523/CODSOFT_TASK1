# 🎬 Movie Genre Classification

This project is a machine learning-based movie genre classification system. The model takes a movie's title and plot description as input and predicts the most likely genre.

This project was completed as **Task 1 of my CODSOFT Machine Learning Internship**.

The main goal of this project was to understand how machine learning and natural language processing (NLP) techniques can be used to classify text data.

## 📌 Project Overview

Movie descriptions contain useful information that can help identify the type or genre of a movie. In this project, I used the movie's title and plot description as textual input and trained machine learning classification models to predict the genre.

The text data was converted into numerical features using **TF-IDF (Term Frequency-Inverse Document Frequency)**, which was then used to train different classification algorithms.

After comparing the models, **Linear Support Vector Machine (Linear SVM)** performed the best among the tested models.

The final model was also integrated into a simple **Streamlit web application**, where users can enter a movie title and plot description to get a predicted genre.

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* TF-IDF Vectorization
* Logistic Regression
* Multinomial Naive Bayes
* Linear SVM
* Streamlit
* Joblib
* Jupyter Notebook

## 📂 Dataset

The dataset contains movie information including:

* Movie ID
* Movie Title
* Movie Genre
* Movie Plot / Description

The dataset was provided as part of the CODSOFT internship task.

The main files used in the project were:

* `train_data.txt`
* `test_data.txt`
* `test_data_solution.txt`
* `description.txt`

The training dataset contains **54,214 movie records**, while the test dataset contains **54,200 movie records**.

There are **27 different movie genres** in the dataset.

## 🔄 Project Workflow

The project follows these main steps:

1. Load the movie dataset.
2. Parse the text files using the `:::` separator.
3. Check the dataset structure and missing values.
4. Combine the movie title and plot description.
5. Split the training data into training and validation sets.
6. Convert the text into numerical features using TF-IDF.
7. Train multiple machine learning classification models.
8. Compare the performance of the models.
9. Select the best-performing model.
10. Save the trained model and TF-IDF vectorizer.
11. Build a Streamlit application for making predictions.

## 🧠 Text Vectorization

Since machine learning models cannot directly understand raw text, I used **TF-IDF Vectorization** to convert the movie text into numerical features.

The TF-IDF vectorizer was configured using:

* Lowercase conversion
* English stop-word removal
* Unigrams and bigrams
* Maximum of 100,000 features
* Sublinear TF scaling

The movie title and description were combined before applying TF-IDF.

## 🤖 Models Tested

I tested three different machine learning algorithms:

| Model                   | Accuracy |
| ----------------------- | -------: |
| Logistic Regression     |   58.25% |
| Multinomial Naive Bayes |   46.89% |
| Linear SVM              |   58.49% |

Based on the validation results, **Linear SVM** was selected as the final model.

## 📊 Model Performance

The best-performing model achieved an accuracy of approximately:

**58.49%**

The task involves predicting one of **27 different genres**, so the model has to distinguish between several genres that can sometimes have similar plot descriptions.

The accuracy can potentially be improved further through additional feature engineering, hyperparameter tuning, data cleaning, or experimenting with other NLP techniques.

## 🌐 Streamlit Web Application

A simple Streamlit interface was created to make the model easier to use.

The user can:

1. Enter a movie title.
2. Enter the movie plot or description.
3. Click the **Predict Genre** button.
4. Get the predicted movie genre.

The application uses the saved TF-IDF vectorizer to transform the user's input and then passes it to the trained Linear SVM model.

## 📁 Project Structure

```text
CODSOFT_TASK1/
│
├── app.py
├── CODSOFT_Task1_Movie_Genre_Classification.ipynb
├── movie_genre_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
└── README.md
```

## ⚙️ How to Run the Project

### 1. Clone the repository

```bash
git clone <https://github.com/Krish5523/CODSOFT_TASK1>
```

### 2. Open the project folder

```bash
cd CODSOFT_TASK1
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🎯 Example

**Movie Title:**

```text
The Haunted House
```

**Movie Description:**

```text
A young family moves into an abandoned house in the countryside.
Strange noises begin during the night, and the family soon discovers
that the house is haunted by the ghost of a woman who disappeared
many years ago.
```

The application will then provide the model's predicted genre.

## 📚 What I Learned

Through this project, I learned how to:

* Work with text-based datasets.
* Parse custom formatted text files.
* Perform basic text preprocessing.
* Use TF-IDF for feature extraction.
* Train machine learning classification models.
* Compare different classification algorithms.
* Evaluate a multi-class classification problem.
* Save and load trained machine learning models.
* Build a basic Streamlit application for an ML project.

## 🚀 Future Improvements

Some possible improvements for this project include:

* Hyperparameter tuning for the classification models.
* Trying more advanced NLP techniques and word embeddings.
* Experimenting with transformer-based models.
* Improving the handling of genres with fewer training examples.
* Adding prediction confidence or probability information.
* Deploying the Streamlit application online.

## 👨‍💻 Author

**Krish Bhutka**

This project was created as part of my **CODSOFT Machine Learning Internship**.

---

⭐ If you found this project interesting, feel free to explore the code and notebook.
