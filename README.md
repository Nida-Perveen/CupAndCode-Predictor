# CupAndCode Predictor

## Project Overview
CupAndCode Predictor is a Machine Learning web app for coffee shop customer analysis. It predicts **customer loyalty, spending and visit frequency** using Decision Tree models trained on a Starbucks customer survey.

## Problem Statement
Coffee shops often do not know which customers will return, how much they will spend or how often they will visit. This makes it hard to plan offers and services. This project uses customer survey data to support these decisions.

## Dataset
The project uses a Starbucks customer survey dataset in CSV format with 122 responses and 21 columns, containing customers' answers about their profile and buying habits.

**Dataset Source:** [Starbucks Customer Survey (Kaggle, Mahira Hamzah)](https://www.kaggle.com/datasets/mahirahmzh/starbucks-customer-retention-malaysia-survey)

## Technologies Used
- Python
- Pandas for data handling
- Scikit-learn for Machine Learning
- Streamlit for the web app
- Streamlit Community Cloud for live hosting
- GitHub for project hosting

## Project Workflow
1. **Data Loading:** The survey CSV file is loaded.
2. **Data Preprocessing:** The data is cleaned and text answers are converted into numbers.
3. **Model Building:** Three Decision Tree models are created.
4. **Model Training:** The data is split into training, testing and validation sets.
5. **Model Evaluation:** Each model is checked on the test data.
6. **Deployment:** The app is deployed on Streamlit Community Cloud.

## Models Used
| Model | What it predicts |
|---|---|
| Decision Tree 1 | Customer loyalty |
| Decision Tree 2 | Customer spending |
| Decision Tree 3 | Visit frequency |

Decision Trees were used because they are simple, easy to explain and work well with survey data.

## App Features
**Live App Link:** [Click here to try the app](https://cupandcode-predictor.streamlit.app/)

The app has five tabs:

1. **Home:** Introduction to the app.
2. **Forecast:** Shows expected trends.
3. **Predict:** The user enters customer details and gets predictions for loyalty, spending and visits.
4. **Inventory:** Helps to view and plan stock.
5. **Insights:** Shows patterns found in the customer data.

## Results
| Model | Testing Accuracy |
|---|---|
| Loyalty | 79.17% |
| Spending | 62.50% |
| Visit Frequency | 54.17% |

The data was split into 70% training, 20% testing and 10% validation. Each Decision Tree uses a maximum depth of 4.

**Note:** The dataset is small (122 responses, 24 used for testing) and 94 customers answered "Yes" for loyalty. The loyalty model's test accuracy is the same as always predicting "Yes" (19 of 24), so the results should be read with care.

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Conclusion
This project shows how Machine Learning can help a coffee shop understand its customers and plan better offers.

## Future Work
- Collect a larger and more recent dataset
- Try Random Forest and other models to improve accuracy
- Add Urdu language support
- Add offer suggestions for each customer type

## Disclaimer
This project is for educational purposes only. It is not affiliated with Starbucks.

## Author
Nida Perveen
