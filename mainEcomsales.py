import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.model_selection import cross_val_score

df = pd.read_csv("ecommerce_sales_analytics_5000.csv")

print(df.head())
print(df.shape)
print(df.info())

print(df.isnull().sum())

df["order_date"] = pd.to_datetime(df["order_date"])
print(df.info())

print(df.duplicated().sum())

print(df.describe())

print(df.nunique())
print(df["product_category"].unique())
print(df["region"].unique())

print(df.select_dtypes(include = "object").columns)
print(df.select_dtypes(include = "number").columns)

print(df["customer_rating"].describe())
print(df["customer_rating"].unique())

print(df["product_category"].value_counts())
print(df["region"].value_counts())

print(df.groupby(["region" , "product_category"])["revenue"].sum())
print(df.groupby(["region" , "product_category"])["revenue"].max())
print(df.groupby(["region" , "product_category"])["revenue"].min())

print(df.groupby("product_category")["revenue"].sum())
print(df.groupby("region")["revenue"].sum())

print(df["revenue"].describe())

q1 = df["revenue"].quantile(0.25)
q2 = df["revenue"].quantile(0.50)
q3 = df["revenue"].quantile(0.75)

iqr = q3 - q1

print("Q1:" , q1)
print("Q2:" , q2)
print("Q3:" , q3)
print("IQR:" , iqr)

Upperbound = q3 + 1.5 * iqr
Lowerbound = q1 - 1.5 * iqr
print("Upper bound:" , Upperbound)
print("Lower bound:" , Lowerbound)

print(df[df["revenue"] > Upperbound])
print(df[df["revenue"] < Lowerbound])

print(df[df["revenue"] > Upperbound][["order_id" , "product_category" , "quantity" , "unit_price" , "discount" , "revenue"]])

print(df[["quantity" , "unit_price" , "discount" , "delivery_days" , "customer_rating" , "revenue"]].describe())

print(df[["quantity" , "unit_price" , "discount" , "delivery_days" , "customer_rating" , "revenue"]].corr())

y = df["delivery_days"]
print(y.head())
print(y.shape)

df["order_year"] = df["order_date"].dt.year
df["order_month"] = df["order_date"].dt.month
df["order_dayofweek"] = df["order_date"].dt.dayofweek

print(df[["order_date" , "order_year" , "order_month" , "order_dayofweek"]].head())

df = df.drop(columns = ["order_date"])
print(df.head())

x = df[["product_category" , "region" , "quantity" , "unit_price" , "discount" , "payment_method" , "order_year" , "order_month" , "order_dayofweek"]]

print(x.head())
print(x.shape)

X_train , X_test , Y_train , Y_test = train_test_split(x , y , test_size = 0.2 , random_state = 42)

print(X_train.shape)
print(X_test.shape)
print(Y_train.shape)
print(Y_test.shape)

categorical_columns = ["product_category"  , "region" , "payment_method"] 

preprocessor = ColumnTransformer(transformers=[("cat" , OneHotEncoder(handle_unknown = "ignore") , categorical_columns)] , remainder = "passthrough")

X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

print(X_train_encoded.shape)
print(X_test_encoded.shape)

model = DecisionTreeRegressor(random_state = 42)

model.fit(X_train_encoded , Y_train)

prediction = model.predict(X_test_encoded)
print(prediction[:10])
print("predicted:" , prediction[:10])
print("actual:" , Y_test.iloc[:10].values)

mae = mean_absolute_error(Y_test , prediction)
print("MAE:" , mae)

rmse = np.sqrt(mean_squared_error(Y_test , prediction))
print("RMSE:" , rmse)

r2 = r2_score(Y_test , prediction)
print("R2 score:" , r2)

train_prediction = model.predict(X_train_encoded)
train_r2 = r2_score(Y_train , train_prediction)
print("Train R2:" , train_r2)

print("Tree Depth:" , model.get_depth())

model2 = DecisionTreeRegressor(max_depth = 5 , random_state = 42)
model2.fit(X_train_encoded , Y_train)
print("Tree Depth:" , model2.get_depth())

prediction2 = model2.predict(X_test_encoded)
print(prediction2[:10])
print("predicted:" , prediction2[:10])
print("actual:" , Y_test.iloc[:10].values)

mae2 = mean_absolute_error(Y_test , prediction2)
print("MAE:" , mae2)
r2_2 = r2_score(Y_test , prediction2)
print("R2 Model 2 :" , r2_2)

depths = [3,5,7,10,15]

for depth in depths:
    model = DecisionTreeRegressor(max_depth = depth , random_state = 42)
    scores = cross_val_score( model, X_train_encoded , Y_train , cv= 5 , scoring = "r2")
    print("Depth:" , depth)  
    print("Mean CV R2:" , scores.mean())

final_model = DecisionTreeRegressor(max_depth = 3 , random_state = 42)
final_model.fit(X_train_encoded , Y_train)
final_prediction = final_model.predict(X_test_encoded)
print("Final predictions:" , final_prediction[:10])

final_mae = mean_absolute_error(Y_test, final_prediction)
final_rmse = np.sqrt(mean_squared_error(Y_test, final_prediction))
final_r2 = r2_score(Y_test, final_prediction)

print("Final MAE:", final_mae)
print("Final RMSE:", final_rmse)
print("Final R²:", final_r2)


