import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, render_template, request
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.cluster import KMeans
import kagglehub

# Configuration
DATASET_PATH = 'data/Crop_recommendation.csv'
MODEL_PATH = 'model/model.pkl'
SCALER_PATH = 'model/scaler.pkl'
K_TRANSFORM = True  # apply log transform to K

os.makedirs('data', exist_ok=True)
os.makedirs('model', exist_ok=True)

def download_dataset():
    if not os.path.exists(DATASET_PATH):
        print('Downloading dataset...')
        path = kagglehub.dataset_download('chitrakumari25/smart-agricultural-production-optimizing-engine')
        import shutil
        shutil.copy(os.path.join(path, 'Crop_recommendation.csv'), DATASET_PATH)
    else:
        print('Dataset already exists.')

def train_and_save_model():
    print('Training model...')
    download_dataset()
    df = pd.read_csv(DATASET_PATH)
    if K_TRANSFORM:
        df['K'] = np.log(df['K'] + 1)
    X = df.drop('label', axis=1)
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    best_model, best_acc, best_name = None, 0, ''
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        acc = accuracy_score(y_test, model.predict(X_test_scaled))
        print(f'{name} Accuracy: {acc:.4f}')
        if acc > best_acc:
            best_acc, best_model, best_name = acc, model, name
    print(f'Best: {best_name} ({best_acc:.4f})')
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(best_model, f)
    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)
    # Elbow plot
    wcss = [KMeans(n_clusters=i, random_state=42).fit(X_train_scaled).inertia_ for i in range(1,11)]
    plt.figure(figsize=(8,5))
    plt.plot(range(1,11), wcss, marker='o')
    plt.title('Elbow Method')
    plt.xlabel('Clusters')
    plt.ylabel('WCSS')
    plt.savefig('static/elbow_plot.png')
    plt.close()

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    train_and_save_model()

with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/findyourcrop', methods=['GET', 'POST'])
def find_your_crop():
    prediction = None
    if request.method == 'POST':
        try:
            N = float(request.form['N'])
            P = float(request.form['P'])
            K = float(request.form['K'])
            temperature = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            ph = float(request.form['ph'])
            rainfall = float(request.form['rainfall'])
            if K_TRANSFORM:
                K = np.log(K + 1)
            features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
            features_scaled = scaler.transform(features)
            prediction = model.predict(features_scaled)[0]
        except Exception as e:
            prediction = f'Error: {str(e)}'
    return render_template('findyourcrop.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
