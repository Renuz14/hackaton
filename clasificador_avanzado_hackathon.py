# -*- coding: utf-8 -*-
"""
Este notebook implementa un sistema completo de reconocimiento de emociones en la voz,
siguiendo los 3 pasos clave del análisis de audio y machine learning.
"""

# =============================================================================
# PASO 0: CONFIGURACIÓN DEL ENTORNO E IMPORTACIONES
# =============================================================================

# Importamos las librerías necesarias para nuestro proyecto.
import os  # Para interactuar con el sistema de archivos (navegar por carpetas y archivos).
import numpy as np  # Para realizar cálculos numéricos eficientes, especialmente con arrays.
import librosa  # La librería principal para el análisis y procesamiento de audio en Python.
from sklearn.svm import SVC  # El modelo de Machine Learning que usaremos (Support Vector Classifier).
from sklearn.model_selection import train_test_split  # Para dividir nuestro dataset en entrenamiento y prueba.
from sklearn.preprocessing import LabelEncoder, StandardScaler  # Para preprocesar nuestros datos antes del entrenamiento.
from sklearn.metrics import classification_report  # Para evaluar el rendimiento de nuestro modelo.
from google.colab import drive # Para conectar nuestro notebook con Google Drive y acceder a los archivos.

# Montamos Google Drive en el entorno de Colab.
# Esto nos permite acceder a los archivos almacenados en nuestro Drive como si estuvieran en una carpeta local.
drive.mount('/content/drive')

# Definimos la ruta a la carpeta que contiene nuestro dataset de audios.
# Es importante asegurarse de que esta ruta sea correcta.
dataset_path = r'/content/drive/MyDrive/Mexican Emotional Speech Database (MESD)'


# =============================================================================
# PASO 2: EXTRACCIÓN DE CARACTERÍSTICAS ("HUELLAS DIGITALES")
# =============================================================================

def extract_features(y_audio, sr):
    """
    Esta función toma una señal de audio y extrae un conjunto de características clave,
    siguiendo las recomendaciones avanzadas de las clases del INAOE.
    
    CARACTERÍSTICAS ESTÁTICAS (Una "foto" del audio):
    - Pitch (Frecuencia Fundamental F0): Captura la entonación (qué tan aguda o grave es la voz), 
      siendo el parámetro más sensible para la percepción humana.
    - MFCCs (Coeficientes Cepstrales en la Frecuencia Mel): La "huella digital" del timbre de la voz.
    - Energía (RMS): Mide la "fuerza" de la señal.
    - Tasa de Cruce por Cero (ZCR): Mide la "textura" del sonido.
    
    CARACTERÍSTICAS DINÁMICAS (La "película" del audio):
    - Deltas y Doble-Deltas: Se calculan para TODAS las características estáticas.
      - Delta (1ra derivada): Mide la VELOCIDAD de cambio en el tiempo.
      - Doble-Delta (2da derivada): Mide la ACELERACIÓN de cambio.
      Esto le da al modelo información crucial sobre la evolución de la emoción.
    
    Args:
        y_audio (np.array): La serie de tiempo del audio.
        sr (int): La tasa de muestreo del audio.

    Returns:
        np.array: Un array 1D que concatena todas las características extraídas.
    """
    # --- Características Estáticas ---
    # 1. Pitch (Frecuencia Fundamental)
    f0, voiced_flag, voiced_probs = librosa.pyin(y_audio, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
    # Tomamos solo los valores donde se detectó voz para evitar ruido
    f0_voiced = f0[voiced_flag]
    # En caso de que no se detecte F0 (ej. un audio muy corto o silencioso), usamos 0
    pitch_mean = np.mean(f0_voiced) if len(f0_voiced) > 0 else 0
    pitch_std = np.std(f0_voiced) if len(f0_voiced) > 0 else 0

    # 2. Tasa de Cruce por Cero (ZCR)
    zcr = librosa.feature.zero_crossing_rate(y=y_audio)
    
    # 3. Energía (RMS)
    rms = librosa.feature.rms(y=y_audio)
    
    # 4. Coeficientes Cepstrales en la Frecuencia Mel (MFCCs)
    mfccs = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=13)
    
    # --- Características Dinámicas (Deltas y Doble-Deltas para TODO) ---
    # Se calcula la velocidad (delta) y aceleración (delta de delta) para cada característica base
    zcr_delta = librosa.feature.delta(zcr)
    zcr_delta2 = librosa.feature.delta(zcr, order=2)
    
    rms_delta = librosa.feature.delta(rms)
    rms_delta2 = librosa.feature.delta(rms, order=2)
    
    mfccs_delta = librosa.feature.delta(mfccs)
    mfccs_delta2 = librosa.feature.delta(mfccs, order=2)
    
    # --- Resumen y concatenación de todas las características ---
    # Para cada set de características (ej. ZCR, ZCR Delta, etc.), calculamos su media y desviación estándar
    # y las juntamos en un único vector.
    feature_vector = np.concatenate((
        [pitch_mean, pitch_std],
        np.mean(zcr, axis=1), np.std(zcr, axis=1),
        np.mean(rms, axis=1), np.std(rms, axis=1),
        np.mean(mfccs, axis=1), np.std(mfccs, axis=1),
        np.mean(zcr_delta, axis=1), np.std(zcr_delta, axis=1),
        np.mean(rms_delta, axis=1), np.std(rms_delta, axis=1),
        np.mean(mfccs_delta, axis=1), np.std(mfccs_delta, axis=1),
        np.mean(zcr_delta2, axis=1), np.std(zcr_delta2, axis=1),
        np.mean(rms_delta2, axis=1), np.std(rms_delta2, axis=1),
        np.mean(mfccs_delta2, axis=1), np.std(mfccs_delta2, axis=1)
    ))
    
    return feature_vector

def procesar_dataset(dataset_path):
    """
    Esta función recorre una carpeta de audios, extrae características de cada uno
    y devuelve los datos listos para el entrenamiento.
    
    Args:
        dataset_path (str): La ruta a la carpeta que contiene los archivos de audio.

    Returns:
        tuple: Una tupla conteniendo las listas de características (X) y etiquetas (y).
    """
    # Inicializamos listas vacías para almacenar nuestras características (X) y etiquetas (y).
    X = []
    y = []

    # Iteramos sobre cada archivo en la carpeta del dataset.
    print("Iniciando procesamiento del dataset...")
    for file_name in os.listdir(dataset_path):
        # Nos aseguramos de procesar solo archivos de audio (.wav o .mp3).
        if not (file_name.lower().endswith('.wav') or file_name.lower().endswith('.mp3')):
            continue
        
        # Construimos la ruta completa al archivo de audio.
        file_path = os.path.join(dataset_path, file_name)
        
        # Extraemos la etiqueta de la emoción del nombre del archivo.
        # Ej: "Happiness_F_A_nunca.wav" -> "Happiness"
        emotion = file_name.split('_')[0]
        
        # --- PASO 1: Cargar el audio ---
        # Usamos librosa para cargar el audio. Obtenemos la serie de tiempo (y_audio) y la tasa de muestreo (sr).
        y_audio, sr = librosa.load(file_path, sr=None)
        
        # --- PASO 2 (actualizado): Extraer el vector completo de características ---
        features = extract_features(y_audio, sr)
        
        # Añadimos el vector de características a nuestra lista X.
        X.append(features)
        # Añadimos la etiqueta de la emoción a nuestra lista y.
        y.append(emotion)

    print(f'Procesamiento finalizado. Total audios procesados: {len(X)}')
    return X, y

# Ahora llamamos a nuestra nueva función para obtener los datos.
X, y = procesar_dataset(dataset_path)


# =============================================================================
# PASO 3: PREPARACIÓN DE DATOS, ENTRENAMIENTO Y EVALUACIÓN DEL MODELO
# =============================================================================

# --- Preparación de Datos ---

# Convertimos las listas de Python a arrays de NumPy para que scikit-learn pueda trabajar con ellos.
X = np.array(X)
y = np.array(y)

# Codificamos las etiquetas de texto (ej. "Happiness") a números (ej. 3).
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Escalamos las características. Esto normaliza los datos para que tengan media 0 y desviación estándar 1,
# lo cual es crucial para el buen rendimiento de modelos como SVC.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Dividimos el dataset. 80% para entrenar el modelo y 20% para probar su rendimiento.
# 'stratify=y_encoded' asegura que la proporción de cada emoción sea la misma en ambos conjuntos.
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# --- Entrenamiento del Modelo ---

# Creamos una instancia del modelo Support Vector Classifier (SVC) con un kernel lineal.
model = SVC(kernel='linear', probability=True)

# Entrenamos el modelo con nuestros datos de entrenamiento. Aquí es donde ocurre el "aprendizaje".
model.fit(X_train, y_train)

# --- Evaluación del Modelo ---

# Usamos el modelo entrenado para hacer predicciones sobre los datos de prueba (que nunca ha visto).
y_pred = model.predict(X_test)

# Imprimimos un reporte detallado para ver qué tan bien funcionó el modelo.
print("\nReporte de clasificación:\n")
# 'target_names' nos ayuda a ver los resultados con los nombres originales de las emociones.
print(classification_report(y_test, y_pred, target_names=le.classes_))


# =============================================================================
# BONUS: FUNCIÓN PARA PROBAR EL MODELO CON UN NUEVO AUDIO
# =============================================================================

def predict_emotion(audio_path, model, scaler, label_encoder):
    """
    Esta función toma la ruta de un nuevo archivo de audio y predice su emoción
    utilizando el pipeline completo (cargar, extraer, escalar, predecir).
    """
    # 1. Cargar el audio
    y_audio, sr = librosa.load(audio_path, sr=None)
    
    # 2. Extraer el vector completo de características
    # .reshape(1, -1) es necesario porque el scaler espera un array 2D.
    features = extract_features(y_audio, sr).reshape(1, -1)
    
    # 3. Escalar las características (IMPORTANTE: usar el mismo scaler con el que se entrenó)
    features_scaled = scaler.transform(features)
    
    # 4. Predecir la clase (el resultado es un número)
    pred_encoded = model.predict(features_scaled)[0]
    
    # 5. Convertir el número de vuelta a la etiqueta de texto original
    pred_label = label_encoder.inverse_transform([pred_encoded])[0]
    
    return pred_label

# --- Ejemplo de uso de la función de predicción ---
audio_test_path = '/content/drive/MyDrive/Mexican Emotional Speech Database (MESD)/Happiness_F_A_nunca.wav'
prediccion = predict_emotion(audio_test_path, model, scaler, le)
print(f'\nEmoción predicha para el archivo de prueba: {prediccion}')