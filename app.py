import pickle
import os
from flask import Flask,request,jsonify

with open ("modelo_spam.pkl","rb") as f:
    vectorizador,modelo = pickle.load(f)

app = Flask(__name__)

@app.route("/", methods = ["GET"])
def inicio():
    return jsonify ({
        "servicio":"Detector de Spam",
        "metodo":"Post",
        "ruta":"/predict"
    })

@app.route("/health",methods = ["GET"])
def health():
    return jsonify ({
        "status":"ok"
    })

@app.route("/predict", methods = ["POST"])
def predict():
    datos = request.get_json()
    if not datos or "texto" not in datos:
        return jsonify({
            "error":"debes enviar un json con formato texto"
        }),400
    
    texto = str[datos["texto"]]
    texto_vec = vectorizador.transform([texto])

    predict = modelo.predict(texto_vec)[0]
    return jsonify({
        "texto":texto,
        "predict":predict,
        "es-spam":True if predict == "spam" else False
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT",5000))
    app.run(host="0.0.0.0",port=port)