#
# En este dataset se desea pronosticar el precio de vhiculos usados. El dataset
# original contiene las siguientes columnas:
#
# - Car_Name: Nombre del vehiculo.
# - Year: Año de fabricación.
# - Selling_Price: Precio de venta.
# - Present_Price: Precio actual.
# - Driven_Kms: Kilometraje recorrido.
# - Fuel_type: Tipo de combustible.
# - Selling_Type: Tipo de vendedor.
# - Transmission: Tipo de transmisión.
# - Owner: Número de propietarios.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# pronostico están descritos a continuación.
#
#
# Paso 1.
# Preprocese los datos.
# - Cree la columna 'Age' a partir de la columna 'Year'.
#   Asuma que el año actual es 2021.
# - Elimine las columnas 'Year' y 'Car_Name'.
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Escala las variables numéricas al intervalo [0, 1].
# - Selecciona las K mejores entradas.
# - Ajusta un modelo de regresion lineal.
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use el error medio absoluto
# para medir el desempeño modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas r2, error cuadratico medio, y error absoluto medio
# para los conjuntos de entrenamiento y prueba. Guardelas en el archivo
# files/output/metrics.json. Cada fila del archivo es un diccionario con
# las metricas de un modelo. Este diccionario tiene un campo para indicar
# si es el conjunto de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'metrics', 'dataset': 'train', 'r2': 0.8, 'mse': 0.7, 'mad': 0.9}
# {'type': 'metrics', 'dataset': 'test', 'r2': 0.7, 'mse': 0.6, 'mad': 0.8}
#

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    median_absolute_error,
)

import pickle
import gzip
import json
import os
import pandas as pd


def load_data(csv_file: str) -> pd.DataFrame:
    """
    Carga un archivo CSV comprimido en ZIP.
    """
    df = pd.read_csv(csv_file, compression="zip")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Age"] = 2021 - df["Year"]

    df = df.drop(columns=["Year", "Car_Name"])

    df = df.dropna()

    return df


def split_data(
    data_train: pd.DataFrame, data_test: pd.DataFrame
):
    x_train = data_train.drop(columns="Present_Price")
    y_train = data_train["Present_Price"]

    x_test = data_test.drop(columns="Present_Price")
    y_test = data_test["Present_Price"]

    return x_train, y_train, x_test, y_test


def build_model() -> Pipeline:

    categoricas = ["Fuel_Type", "Selling_type", "Transmission"]

    numericas = [
        "Selling_Price",
        "Driven_kms",
        "Age",
        "Owner",
    ]

    preprocesador = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categoricas),
            ("scaler", MinMaxScaler(), numericas),
        ],
        remainder="passthrough",
    )

    seleccionar_mejores = SelectKBest(score_func=f_regression)

    pipe = Pipeline(
        steps=[
            ("preprocesador", preprocesador),
            ("seleccionar_mejores", seleccionar_mejores),
            ("clasificador", LinearRegression()),
        ]
    )

    return pipe


def hyperparameters(
    modelo: Pipeline,
    n_divisiones: int,
    x_entrenamiento: pd.DataFrame,
    y_entrenamiento: pd.Series,
    puntuacion: str,
):

    estimador = GridSearchCV(
        estimator=modelo,
        param_grid={
            "seleccionar_mejores__k": range(1, 13),
        },
        cv=n_divisiones,
        refit=True,
        scoring=puntuacion,
    )

    estimador.fit(x_entrenamiento, y_entrenamiento)
    return estimador



def calc_metrics(
    modelo,
    x_entrenamiento,
    y_entrenamiento,
    x_prueba,
    y_prueba,
):

    y_entrenamiento_pred = modelo.predict(x_entrenamiento)
    y_prueba_pred = modelo.predict(x_prueba)

    metricas_entrenamiento = {
        "type": "metrics",
        "dataset": "train",
        "r2": r2_score(y_entrenamiento, y_entrenamiento_pred),
        "mse": mean_squared_error(y_entrenamiento, y_entrenamiento_pred),
        "mad": median_absolute_error(y_entrenamiento, y_entrenamiento_pred),
    }

    metricas_prueba = {
        "type": "metrics",
        "dataset": "test",
        "r2": r2_score(y_prueba, y_prueba_pred),
        "mse": mean_squared_error(y_prueba, y_prueba_pred),
        "mad": median_absolute_error(y_prueba, y_prueba_pred),
    }

    return metricas_entrenamiento, metricas_prueba


def save_model(modelo, path: str = "files/models/model.pkl.gz") -> None:

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with gzip.open(path, "wb") as f:
        pickle.dump(modelo, f)


def save_metrics(
    metricas_lista, path: str = "files/output/metrics.json"
) -> None:

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w") as f:
        for metrica in metricas_lista:
            json_line = json.dumps(metrica)
            f.write(json_line + "\n")


def main() -> None:
    df_prueba = load_data("files/input/test_data.csv.zip")
    df_entrenamiento = load_data("files/input/train_data.csv.zip")

    df_prueba = clean_data(df_prueba)
    df_entrenamiento = clean_data(df_entrenamiento)

    x_entrenamiento, y_entrenamiento, x_prueba, y_prueba = split_data(
        df_entrenamiento, df_prueba
    )

    pipe = build_model()

    estimador = hyperparameters(
        pipe,
        n_divisiones=10,
        x_entrenamiento=x_entrenamiento,
        y_entrenamiento=y_entrenamiento,
        puntuacion="neg_mean_absolute_error",
    )

    save_model(estimador, "files/models/model.pkl.gz")

    metricas_entrenamiento, metricas_prueba = calc_metrics(
        estimador,
        x_entrenamiento,
        y_entrenamiento,
        x_prueba,
        y_prueba,
    )

    save_metrics(
        [metricas_entrenamiento, metricas_prueba],
        "files/output/metrics.json",
    )


if __name__ == "__main__":
    main()