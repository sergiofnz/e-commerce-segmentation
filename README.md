# Segmentación de Ventas en Comercio Electrónico
## Sistema Completo: Notebook + Sistema Recomendador + Interfaz Web

**Autor:** Sergio Fernández | Universidad de Los Andes | Ingeniería de Sistemas

---

## Estructura del Proyecto

```
proyecto_final/
├── data/
│   └── ecommerce_sales_34500.csv          # Dataset original
├── models/                                # Generados al ejecutar el notebook
│   ├── kmeans_k5.pkl                      # Modelo K-Means (K=5)
│   ├── dbscan.pkl                         # Modelo DBSCAN (eps=0.50, ms=5)
│   ├── scaler_kmeans.pkl                  # StandardScaler para K-Means
│   ├── scaler_dbscan.pkl                  # StandardScaler para DBSCAN
│   ├── km_profiles.json                   # Perfiles de clusters K-Means
│   ├── db_profiles.json                   # Perfiles de clusters DBSCAN
│   └── metadata.json                      # Parámetros y métricas del modelo
├── app/
│   └── app.py                             # Interfaz web Flask
└── segmentacion_rfm_completo.ipynb        # Notebook principal (23 secciones)
```

---

## Instalación de Dependencias

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib flask
```

---

## Paso 1 — Ejecutar el Notebook

```bash
jupyter notebook segmentacion_rfm_completo.ipynb
```

Ejecutar todas las celdas en orden. Al finalizar la **Sección 22**, los modelos
se guardarán automáticamente en la carpeta `models/`.

**Resumen de lo que hace el notebook:**
- Carga, limpieza y construcción del modelo RFM
- Análisis exploratorio de las variables Recency, Frequency, Monetary
- Preprocesamiento: outliers IQR, transformación log1p, estandarización z-score
- Reducción PCA para visualización
- K-Means con K=5 (5 segmentos comerciales diferenciados)
- DBSCAN con eps=0.50, min_samples=5 (4 clusters + detección de anomalías)
- Sistema recomendador integrado en el notebook
- Comparación de métricas y conclusiones

---

## Paso 2 — Lanzar la Interfaz Web

```bash
cd app
python app.py
```

Abrir el navegador en: **http://localhost:5000**

---

## Segmentos K-Means (K=5)

| Cluster | Perfil | Recency | Frequency | Monetary | % Clientes | Estrategia |
|---------|--------|---------|-----------|----------|------------|------------|
| 3 | 🏆 VIP Reciente | 18 días | 5,50 | $811 | 14,3% | Fidelización premium |
| 0 | ⭐ Activo Alto Valor | 140 días | 5,43 | $837 | 30,9% | Retención activa |
| 1 | 🔄 Activo Emergente | 49 días | 3,35 | $247 | 14,6% | Desarrollo de cliente |
| 2 | ⚠️ En Riesgo | 247 días | 3,06 | $454 | 26,8% | Reactivación |
| 4 | 😴 Inactivo/Dormido | 249 días | 1,77 | $69 | 13,3% | Win-back |

## Segmentos DBSCAN (eps=0,50, min_samples=5)

| Cluster | Perfil | Recency | Frequency | Monetary | Clientes |
|---------|--------|---------|-----------|----------|----------|
| 1 | ⭐ Alta Actividad | 116 días | 5,43 | $905 | 4.609 |
| 2 | 🔄 Frecuencia Media | 185 días | 3,00 | $493 | 1.521 |
| 0 | ⚠️ Bicompra Inactivos | 250 días | 2,00 | $313 | 1.141 |
| 3 | 🔴 Compradores Únicos | 366 días | 1,00 | $170 | 564 |
| Ruido | Anomalías | — | — | — | 42 (0,5%) |

---

## Métricas de Validación

| Métrica | K-Means (K=5) | DBSCAN |
|---------|---------------|--------|
| Silhouette ↑ | 0,2730 | 0,1526 |
| Davies-Bouldin ↓ | 1,1038 | 2,0360 |
| Calinski-Harabász ↑ | 3.423 | — |
| Clusters | 5 | 4 (+42 ruido) |

---

## Sistema Recomendador (uso desde Python)

```python
import joblib, numpy as np

# Cargar modelos
km_model  = joblib.load('models/kmeans_k5.pkl')
scaler_km = joblib.load('models/scaler_kmeans.pkl')

def recomendar(recency_dias, frequency_ordenes, monetary_usd):
    x = scaler_km.transform([[
        np.log1p(recency_dias),
        np.log1p(frequency_ordenes),
        np.log1p(monetary_usd)
    ]])
    return int(km_model.predict(x)[0])

# Ejemplo
cluster = recomendar(recency_dias=10, frequency_ordenes=6, monetary_usd=950)
print(f"Cluster asignado: {cluster}")  # → 3 (VIP Reciente)
```
