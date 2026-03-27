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