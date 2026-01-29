import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import numpy as np
df = pd.read_csv(r"C:\Users\vaishu\OneDrive\Desktop\data science\movie rating prediction\pd.csv", encoding="latin1")
print("Dataset loaded successfully")
print(df.head())
df = df[['Genre', 'Director', 'Actor 1', 'Rating']]
df.dropna(inplace=True)
le_genre = LabelEncoder()
le_director = LabelEncoder()
le_actor1 = LabelEncoder()
df['Genre'] = le_genre.fit_transform(df['Genre'])
df['Director'] = le_director.fit_transform(df['Director'])
df['Actor 1'] = le_actor1.fit_transform(df['Actor 1'])
print("\nAfter encoding:")
print(df.head())
X = df[['Genre', 'Director', 'Actor 1']]
y = df['Rating']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
print("\nModel trained successfully!")
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print("Mean Absolute Error:", mae)
new_movie = pd.DataFrame({
    'Genre': [df['Genre'].iloc[0]],
    'Director': [df['Director'].iloc[0]],
    'Actor 1': [df['Actor 1'].iloc[0]]
})
predicted_rating = model.predict(new_movie)
print("Predicted Rating:", predicted_rating[0])
