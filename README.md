# Product Backorder Prediction using Machine Learning

## Project Overview
This project uses Machine Learning to predict whether a product is likely to go into backorder based on inventory levels, sales history, demand forecasts, supplier lead time, and other product-related attributes.

The objective is to help supply chain companies identify potential stock shortages and make better inventory management decisions.

## Business Problem
Product backorders can lead to delayed deliveries, customer dissatisfaction, and operational challenges.

This project develops a classification model to identify products at risk of backorder.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Jupyter Notebook
- Joblib

## Machine Learning Workflow
1. Data loading and understanding
2. Data cleaning and preprocessing
3. Exploratory Data Analysis
4. Categorical feature encoding using OneHotEncoder
5. Train-test split
6. Decision Tree Classification
7. Model evaluation
8. Hyperparameter tuning using RandomizedSearchCV
9. Feature importance analysis
10. Permutation importance
11. Model saving and prediction

## Model Performance

**Algorithm:** Tuned Decision Tree Classifier

| Metric | Score |
|---|---:|
| Accuracy | 88.59% |
| Precision | 63.96% |
| Recall | 86.59% |
| F1-score | 73.58% |

## Important Features
- National Inventory
- Three-month Demand Forecast
- Recent Monthly Sales
- Six-month Sales
- Nine-month Sales
- Supplier Lead Time

## Business Insights
- National inventory is an important predictor of backorder risk.
- Future demand forecasts contribute significantly to predictions.
- Recent sales patterns provide useful information about product demand.
- Inventory planning can benefit from early identification of potential backorders.

## Model Deployment
The trained preprocessing and classification pipeline was saved using Joblib for reuse and future predictions.

## Future Improvements
- Experiment with Random Forest and Gradient Boosting.
- Perform threshold optimization.
- Build an interactive prediction application.
- Monitor model performance on new data.

## Author
Prajakta Waghamare