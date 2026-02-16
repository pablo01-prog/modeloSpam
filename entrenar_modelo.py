import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle
df = pd.read_csv("datos_spam.csv",sep = ",")

x = df["texto"]
y = df["etiqueta"]

x_train,x_test,y_train,y_test = train_test_split(
    x,y,test_size=0.2,random_state=42
)

vectorizador = CountVectorizer()

x_train_vec = vectorizador.fit_transform(x_train)
x_test_vec = vectorizador.transform(x_test)

modelo = MultinomialNB()

modelo.fit(x_train_vec,y_train)

predict = modelo.predict(x_test_vec)

with open ("modelo_spam.pkl","wb") as f:
    pickle.dump((vectorizador,modelo),f)

print("modelo_spam.pkl creado correctamente")
