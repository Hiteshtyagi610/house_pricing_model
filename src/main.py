import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score


#read the data
df=pd.read_csv('housing.csv')

#make categories of data for train-test split
df["income_cat"]=pd.cut(df['median_income'], bins=[0,1.5,3.0,4.5,6,np.inf], labels=[1,2,3,4,5])

# train-test splitting
split=StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(df, df['income_cat']):
    strat_train= df.loc[train_index].drop("income_cat",axis=1)
    strat_test=df.loc[test_index].drop("income_cat",axis=1)


housing=strat_train.copy()

# separating features and labels
housing_label=housing["median_house_value"].copy()
housing=housing.drop("median_house_value",axis=1)

# separating attributes in nums and categories
num_attrib=housing.drop("ocean_proximity",axis=1).columns.tolist()
cat_attrib=["ocean_proximity"]

#making pipelines
num_pipeline= Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline=Pipeline([
    ("encoder",OneHotEncoder(handle_unknown="ignore"))
])

# making final pipeline for all attributes
full_pipeline=ColumnTransformer([
     ("num", num_pipeline, num_attrib),
    ("cat", cat_pipeline, cat_attrib)
])

#transforming data
housing_prepared=full_pipeline.fit_transform(housing)

#training data

# Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared, housing_label)
lin_preds = lin_reg.predict(housing_prepared)
lin_rmse = root_mean_squared_error(housing_label, lin_preds)

lin_rmses = -cross_val_score(
    lin_reg,
    housing_prepared,
    housing_label,
    scoring="neg_root_mean_squared_error",
    cv=10
)
print("Linear Regression CV RMSE:", lin_rmse)
print("Linear Regression CV RMSEs:", lin_rmses)
print("\nCross-Validation Performance (Linear Regression):")
print(pd.Series(lin_rmses).describe())

 
# Decision Tree
tree_reg = DecisionTreeRegressor(random_state=42)
tree_reg.fit(housing_prepared, housing_label)
tree_preds = tree_reg.predict(housing_prepared)
tree_rmse =root_mean_squared_error(housing_label, tree_preds)

tree_rmses = -cross_val_score(
    tree_reg,
    housing_prepared,
    housing_label,
    scoring="neg_root_mean_squared_error",
    cv=10
)
print("Decision Tree CV RMSE:", tree_rmse)
print("Linear Regression CV RMSEs:", tree_rmses)
print("\nCross-Validation Performance (Decision Tree):")
print(pd.Series(tree_rmses).describe())

 
# Random Forest
forest_reg = RandomForestRegressor(random_state=42)
forest_reg.fit(housing_prepared, housing_label)
forest_preds = forest_reg.predict(housing_prepared)
forest_rmse = root_mean_squared_error(housing_label, forest_preds,)

forest_rmses = -cross_val_score(
    forest_reg,
    housing_prepared,
    housing_label,
    scoring="neg_root_mean_squared_error",
    cv=10
)
print("Random Forest CV RMSE:", forest_rmse)
print("Random Forest CV RMSEs:", forest_rmses)
print("\nCross-Validation Performance (forest ):")
print(pd.Series(forest_rmses).describe())
 