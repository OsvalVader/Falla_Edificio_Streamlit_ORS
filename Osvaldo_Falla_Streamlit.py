
# Paso 1 Generamos la base datos con datos aleatorios de sensores
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt


# Configuración de la pagina

st.set_page_config(page_title="Estimación de falla en edificio",
                   layout="wide",
                   initial_sidebar_state= "expanded"
                   )
st.title("Detección de fallas en Edificios con ML")
st.markdown("Carga datos de sensores desde **CSV, Excel** y predice fallas.")


# --- Sidebar: Carga de Datos ---
st.sidebar.header("📤 Cargar Datos")
opcion_carga = st.sidebar.radio(
    "Selecciona el origen de los datos:",
    ["CSV", "Excel"],
    index=0
)

df = None

# Si no se cargan datos, se genera datos sintéticos con random y distribición normal y uniforme#
# Configuración de semilla para reproducibilidad para repetir los mismo datos random en cada corrida

def generar_datos_sinteticos():
    np.random.seed(42)

    # Generar datos sintéticos
    num_muestras = 1000

    data ={ "Vibracion_X": np.random.normal(0.5, 0.2, num_muestras),
           "Vibracion_Y": np.random.normal(0.4,0.5,num_muestras),
           "Humedad": np.random.uniform(30,80,num_muestras),
           "Temperatura": np.random.uniform(10,40,num_muestras),
           "Grietas_mm": np.random.uniform(0,5,num_muestras),
           "Carga_kg": np.random.uniform(1000, 5000, num_muestras),
           }

    # Crear una columna con la condición de falla, 0 sin falla, 1 con falla
    data["Falla"] = np.where((data["Vibracion_X"] > 0.3) & (data["Grietas_mm"] > 0.7) & (data["Humedad"] > 60),
                         1,  # Falla detectada
                         0  ) # Sin falla



    # Creamos la base de datos
    return pd.DataFrame(data)

#Convertimos la base de datos en un archivo csv
#df.to_csv("datos_edificio_fallas.csv", index=False)
#print("Dataset generado y guardado como 'datos_edificio_fallas.csv'")


# Selección de los archivos a cargar / Lógica de carga por formato
if opcion_carga == "CSV":
    archivo_csv = st.sidebar.file_uploader("Sube un archivo CSV", type=["csv"])
    if archivo_csv:
        df = pd.read_csv(archivo_csv)
        st.sidebar.success("CSV cargado correctamente!")

elif opcion_carga == "Excel":
    archivo_excel = st.sidebar.file_uploader("Sube un archivo Excel", type=["xlsx", "xls"])
    if archivo_excel:
        df = pd.read_excel(archivo_excel)
        st.sidebar.success("Excel cargado correctamente!")

# Si no se cargó nada, usar datos sintéticos
if df is None:
    st.warning("Usando datos sintéticos de ejemplo. Sube tus datos arriba.")
    df = generar_datos_sinteticos()
    
       
#Colocamos las variables de la dF en variables individuales

vibracion_x = df['Vibracion_X']
vibración_y =df['Vibracion_Y']
humedad = df['Humedad']
temperatura =df['Temperatura']
grieta =df['Grietas_mm']
carga = df['Carga_kg']
falla = df['Falla']

# Vista previa de los 5 primeros dato con df.head()
st.subheader("📊 Datos Cargados - Vista previa de los datos")
st.write(f"Filas: {df.shape[0]}, Columnas: {df.shape[1]}")
st.write(df.head())
print(df.head())


# --- Análisis Exploratorio ---
st.subheader("🔍 Análisis Exploratorio")
if st.checkbox("Mostrar estadísticas descriptivas"):
    st.write(df.describe())

if st.checkbox("Mostrar correlaciones"):
    fig, ax = plt.subplots()
    sns.heatmap(df.corr(), annot=True, ax=ax)
    st.pyplot(fig)



# Paso 2. Creamos el modelo de entrenamiento
df = pd.read_csv("datos_edificio_fallas.csv")

# --- Entrenamiento del Modelo ---Preparar variables para el modelo X(Independiente), y(Dependiente)
st.subheader("🤖 Modelo de Detección de Fallas")
if st.button("Entrenar Modelo"):
    #x= ['vibración_x', 'humedad','temperatura', 'grieta', 'carga']
    #y = ['falla']
    x = df.drop("Falla", axis=1)
    y= df["Falla"]

    # Dividir datos en entrenamiento y prueba

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size =0.3, random_state=42)

    # Entrenar el modelo
    modelo = RandomForestClassifier(n_estimators=100, random_state=0)
    modelo.fit(x_train, y_train)
    score = modelo.score(x_test, y_test)
    

    # Evaluar el modelo
    y_pred = modelo.predict(x_test)

    st.success("Modelo entrenado!")
    st.write(f"**Precisión:** {score:.2f}")
    st.write("**Reporte de Clasificación:**")
    st.code(classification_report(y_test, y_pred))
    print(f"Precision del modelo: {score:.2f}")
    
    # Matriz de confusion
    mc = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(mc, annot=True, cmap="coldwarm", ax=ax)
    st.pyplot(fig)
    print("Matriz de confusión:")
    print(mc)

    # Visualización: Pairplot (Crear gráficos de dispersión y barras relacionado entre todas las variables del df )
    st.subheader("Relaciones entre variables")
    fig1 = sns.pairplot(df)
    st.pyplot(fig1)
    sns.pairplot(df, hue="Falla", vars=["Vibracion_X", "Grietas_mm", "Humedad", "Carga_kg", "Temperatura"])
    plt.show()

    # Evaluación
    st.subheader("Evaluación del Modelo")
    print("Error Cuadrático Medio (MSE):", round(mean_squared_error(y_test, y_pred), 2))
    print("Coeficiente de Determinación (R²):", round(r2_score(y_test, y_pred), 2))
    st.write("Error Cuadrático Medio (MSE):", round(mean_squared_error(y_test, y_pred), 2))
    st.write("Coeficiente de Determinación (R²):", round(r2_score(y_test, y_pred), 2))

    # Matriz de correlación
    st.subheader("Matriz de correlación")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax2)
    st.pyplot(fig2)
    
    
# --- Predicción en Tiempo Real ---
st.subheader("🔮 Predecir con Nuevos Datos")
with st.expander("Ingresar datos manualmente"):
    with st.form("Formulario de Predicción"):
        inputs = {}
        for col in df.columns:
            if col != falla:
                inputs[col] = st.number_input(f"{col}", value=float(df[col].mean()))
        submit = st.form_submit_button("Predecir")
        
        if submit:
            try:
                X_usuario = pd.DataFrame([inputs])
                if "model" in globals():
                    prediccion = modelo.predict(X_usuario)[0]
                    st.success(f"**Predicción:** {'🚨 FALLA' if prediccion == 1 else '✅ Seguro'}")
                else:
                    st.error("Entrena el modelo primero!")
            except Exception as e:
                st.error(f"Error: {e}")

# --- Descargar Datos Procesados ---
st.subheader("📥 Exportar Datos")
if st.button("Generar CSV de Resultados"):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Descargar CSV",
        data=csv,
        file_name="datos_fallas_procesados.csv",
        mime="text/csv"
    )
