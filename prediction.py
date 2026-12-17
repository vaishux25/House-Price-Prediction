
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("cleaned_houses.csv")

# Prepare features and target
X = df[['Area_sqft', 'Bedrooms', 'Bathrooms',
        'Age_years', 'Distance_to_city_km']]
y = df['Price_lakhs']

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Take user input
print("HOUSE PRICE PREDICTION")
print("----------------------")

area = float(input("Enter house area (sqft): "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of bathrooms: "))
age = int(input("Enter house age (years): "))
distance = float(input("Enter distance from city (km): "))

new_house = pd.DataFrame([{
    'Area_sqft': area,
    'Bedrooms': bedrooms,
    'Bathrooms': bathrooms,
    'Age_years': age,
    'Distance_to_city_km': distance
}])

predicted_price = model.predict(new_house)

print("\nEstimated House Price:",
      round(predicted_price[0], 2), "Lakhs")
