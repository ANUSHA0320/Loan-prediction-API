# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

# 1️ Load the training dataset
train_df = pd.read_csv(r"C:\Users\z0052ztp\Desktop\RAG\Loan prediction API\data\Train_data.csv")

# 2️ Handle missing values (simple approach)
train_df = train_df.dropna()  # you can also fillna() if needed

# 3️ Encode categorical variables
categorical_cols = ['Gender','Married','Dependents','Education','Self_Employed','Property_Area','Loan_Status']
le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col].astype(str))
    le_dict[col] = le

# 4️ Split features and target
X = train_df.drop(['Loan_ID', 'Loan_Status'], axis=1)
y = train_df['Loan_Status']

# 5️ Split into training & validation set (optional)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️ Train RandomForest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7️ Evaluate on validation set (optional)
val_acc = model.score(X_val, y_val)
print(f"Validation Accuracy: {val_acc:.4f}")

# 8️ Save the trained model and encoders
pickle.dump(model, open("loan_model.pkl", "wb"))
pickle.dump(le_dict, open("label_encoders.pkl", "wb"))

print("Model trained and saved successfully!")
