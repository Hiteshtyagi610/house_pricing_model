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