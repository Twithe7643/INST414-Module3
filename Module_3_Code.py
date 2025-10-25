import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

#Loads Data
cities_df = pd.read_csv(r"C:\Users\Twith\OneDrive\414INST Work\Module 3\us-cities-demographics.csv",
sep=';')
print(cities_df)
print(cities_df.shape)
print(cities_df.columns)
print(cities_df.head())

#Columns chosen 
city_features = ['Median Age',
                 'Total Population',
                 'Number of Veterans',
                 'Female Population',
                 'Male Population',
                 'Average Household Size'
]

city_feature_df = cities_df.groupby(['City', 'State'])[city_features].mean(numeric_only=True).reset_index()
print(city_feature_df)


city_df_clean = city_feature_df.dropna(subset=city_features) # Drop rows with missing numeric features
print(city_df_clean[city_features].isna().sum()) # Confirm no missing values remain

city_df_clean['City_State'] = city_df_clean['City'] + ", " + city_df_clean['State']

# Scale and compute similarity
scaler = StandardScaler()
X_scaled = scaler.fit_transform(city_df_clean[city_features])

similarity = cosine_similarity(X_scaled)
similarity_df = pd.DataFrame(similarity, index=city_df_clean['City_State'], columns=city_df_clean['City_State'])
print(similarity_df) #Prints Dataframe with similarity values

query_cities = ['Seattle, Washington', 'Boston, Massachusetts', 'Miami, Florida'] #Chosen Cities

for city in query_cities:
    top_10 = similarity_df[city].sort_values(ascending=False)[1:11]  #Skips self
    print(f"\nTop 10 cities similar to {city}:")
    print(top_10)


for city in query_cities:
    top_10 = similarity_df[city].sort_values(ascending=False)[1:11]  #Skips Self
    
    plt.figure(figsize=(10,6))
    sns.barplot(x=top_10.values, y=top_10.index, palette="viridis") #Barchart
    plt.title(f"Top 10 Cities Similar to {city}")
    plt.xlabel("Cosine Similarity")
    plt.ylabel("City, State")
    plt.xlim(0,1)  # Cosine similarity ranges from 0 to 1
    plt.tight_layout()
    plt.show()
