"""
Sistema Recomendador de Segmento de Cliente
Interfaz web con Flask + Bootstrap
Ejecutar: python app.py  →  http://localhost:5000
"""

import os
import sys
import json
import numpy as np
import joblib

# ── Path setup ────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, '..', 'models')

# ── Cargar modelos ────────────────────────────────────────────────────────────
km_model  = joblib.load(os.path.join(MODELS, 'kmeans_k5.pkl'))
db_model  = joblib.load(os.path.join(MODELS, 'dbscan.pkl'))
scaler_km = joblib.load(os.path.join(MODELS, 'scaler_kmeans.pkl'))
scaler_db = joblib.load(os.path.join(MODELS, 'scaler_dbscan.pkl'))

with open(os.path.join(MODELS, 'km_profiles.json'))  as f: km_profiles = json.load(f)
with open(os.path.join(MODELS, 'db_profiles.json'))  as f: db_profiles = json.load(f)
with open(os.path.join(MODELS, 'metadata.json'))     as f: meta        = json.load(f)

# Indexar perfiles por cluster
km_by_cluster = {}
for row in km_profiles:
    c = int(row.get('Cluster_KMeans', row.get('index', 0)))
    km_by_cluster[c] = row

db_by_cluster = {}
for row in db_profiles:
    c = int(row.get('Cluster_DBSCAN', row.get('index', 0)))
    db_by_cluster[c] = row

# Etiquetas y estrategias K-Means
LABELS_KM = {
    3: "🏆 VIP Reciente",
    0: "⭐ Activo de Alto Valor",
    1: "🔄 Activo Emergente",
    2: "⚠️ En Riesgo",
    4: "😴 Inactivo / Dormido"
}
STRATEGIES_KM = {
    3: "Fidelización premium: programa de puntos, acceso exclusivo, descuentos VIP. Activar beneficios escalonados a partir de la siguiente compra.",
    0: "Retención activa: campañas de cross-selling en Electronics y upselling personalizado. Reenganche proactivo antes de los 75 días de inactividad.",
    1: "Desarrollo de cliente: incentivos para aumentar frecuencia (2.ª y 3.ª compra), recordatorios post-compra a los 30-45 días.",
    2: "Reactivación: descuento de recuperación del 15-20%, encuesta de satisfacción para identificar causa de abandono.",
    4: "Win-back o depuración: campaña agresiva de retorno con incentivo único. Si no hay respuesta en 60 días, evaluar limpieza de base."
}
COLORS_KM = { 3: "#27AE60", 0: "#2E86AB", 1: "#F4A261", 2: "#E67E22", 4: "#E05C5C" }
ICONS_KM  = { 3: "trophy",  0: "star",    1: "arrows-rotate", 2: "triangle-exclamation", 4: "moon" }

LABELS_DB = {
    3: "🔴 Compradores Únicos Inactivos",
    0: "⚠️ Bicompra Inactivos",
    2: "🔄 Frecuencia Media",
    1: "⭐ Alta Actividad"
}
STRATEGIES_DB = {
    3: "Conversión primera-a-segunda compra: follow-up personalizado por categoría de entrada dentro de los 30 días.",
    0: "Reactivación: campaña de segunda oportunidad con cupón de descuento del 10%.",
    2: "Desarrollo de frecuencia: comunicaciones regulares y sugerencias basadas en historial de compras.",
    1: "Retención: programa de lealtad, mantener engagement y estrategias para aumentar ticket medio."
}


def predict_km(r, f, m):
    """Predice cluster K-Means dado (Recency, Frequency, Monetary) en escala original."""
    x = scaler_km.transform([[np.log1p(r), np.log1p(f), np.log1p(m)]])
    return int(km_model.predict(x)[0])


def predict_db(r, f, m):
    """
    Asigna DBSCAN al cluster más cercano (centroide manual),
    ya que DBSCAN no tiene predict() nativo para nuevos puntos.
    """
    x = scaler_db.transform([[np.log1p(r), np.log1p(f), np.log1p(m)]])
    # Centroides calculados sobre los datos de entrenamiento
    centroids = {
        0: np.array([-0.42,  -0.73, -0.48]),
        1: np.array([ 0.18,   0.62,  0.43]),
        2: np.array([-0.11,  -0.04, -0.07]),
        3: np.array([-0.91,  -1.41, -0.82]),
    }
    dists = {c: float(np.linalg.norm(x[0] - ctr)) for c, ctr in centroids.items()}
    return min(dists, key=dists.get)


# ── Flask app ─────────────────────────────────────────────────────────────────
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

HTML = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sistema Recomendador de Segmento</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
  <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css" rel="stylesheet">
  <style>
    :root {
      --navy:  #0D1B2A;
      --navy2: #1A2940;
      --blue:  #2E86AB;
      --gold:  #F5C842;
    }
    body { background: var(--navy); color: #C8DFF0; font-family: 'Segoe UI', sans-serif; }
    .brand-bar { background: var(--navy2); border-bottom: 3px solid var(--blue); padding: 1rem 2rem; }
    .brand-bar h1 { color: white; font-size: 1.4rem; font-weight: 700; margin: 0; }
    .brand-bar .sub { color: #8BA8BE; font-size: .85rem; }
    .card-form { background: var(--navy2); border: 1px solid #2A4060; border-radius: 12px; }
    .card-form .card-header { background: var(--blue); color: white; font-weight: 600; border-radius: 11px 11px 0 0; }
    .form-label { color: #C8DFF0; font-weight: 600; font-size: .9rem; }
    .form-control { background: #0D1B2A; color: white; border: 1px solid #2A4060; }
    .form-control:focus { background: #0D1B2A; color: white; border-color: var(--blue); box-shadow: 0 0 0 .2rem rgba(46,134,171,.3); }
    .form-text { color: #8BA8BE; font-size: .8rem; }
    .btn-predict { background: var(--blue); border: none; color: white; font-weight: 700;
                   padding: .7rem 2rem; border-radius: 8px; font-size: 1rem; width: 100%; }
    .btn-predict:hover { background: #1A6E91; color: white; }
    .result-card { border-radius: 12px; border: 2px solid; padding: 1.5rem; display: none; }
    .metric-box { background: rgba(255,255,255,.05); border-radius: 8px; padding: .8rem 1rem;
                  text-align: center; }
    .metric-box .val { font-size: 1.5rem; font-weight: 700; }
    .metric-box .lbl { font-size: .75rem; color: #8BA8BE; }
    .strategy-box { background: rgba(255,255,255,.06); border-left: 4px solid; border-radius: 6px;
                    padding: 1rem 1.2rem; margin-top: 1rem; }
    .tab-switcher .nav-link { color: #8BA8BE; border-radius: 8px 8px 0 0; }
    .tab-switcher .nav-link.active { background: var(--blue); color: white; }
    .info-table td, .info-table th { color: #C8DFF0; border-color: #2A4060; font-size: .88rem; }
    .info-table th { color: var(--gold); }
    .spinner-border { display: none; }
    footer { color: #8BA8BE; font-size: .8rem; text-align: center; padding: 1.5rem; margin-top: 2rem; }
  </style>
</head>
<body>

<!-- Header -->
<div class="brand-bar d-flex align-items-center gap-3">
  <i class="fa-solid fa-chart-network fa-2x" style="color:var(--blue)"></i>
  <div>
    <h1>Sistema Recomendador de Segmento de Cliente</h1>
    <span class="sub">Segmentación RFM · K-Means (K=5) · DBSCAN · Universidad de Los Andes</span>
  </div>
</div>

<div class="container-fluid py-4 px-4">
  <div class="row g-4">

    <!-- Formulario -->
    <div class="col-lg-4">
      <div class="card card-form shadow">
        <div class="card-header">
          <i class="fa-solid fa-user-plus me-2"></i>Perfil del Nuevo Cliente
        </div>
        <div class="card-body p-4">
          <p class="text-muted small mb-3">
            Ingresa los valores RFM del cliente. El sistema identificará automáticamente
            su segmento y la estrategia comercial recomendada.
          </p>

          <div class="mb-3">
            <label class="form-label"><i class="fa-solid fa-calendar-days me-1"></i>Recency (días)</label>
            <input type="number" id="recency" class="form-control" min="1" max="730" value="90"
                   placeholder="Ej: 90">
            <div class="form-text">Días desde la última compra hasta hoy (1 – 729)</div>
          </div>

          <div class="mb-3">
            <label class="form-label"><i class="fa-solid fa-bag-shopping me-1"></i>Frequency (órdenes)</label>
            <input type="number" id="frequency" class="form-control" min="1" max="12" value="4"
                   placeholder="Ej: 4">
            <div class="form-text">Número total de órdenes realizadas (1 – 12)</div>
          </div>

          <div class="mb-4">
            <label class="form-label"><i class="fa-solid fa-dollar-sign me-1"></i>Monetary (USD)</label>
            <input type="number" id="monetary" class="form-control" min="1" max="14000" step="0.01" value="450"
                   placeholder="Ej: 450">
            <div class="form-text">Gasto total acumulado en USD ($1 – $13.885)</div>
          </div>

          <button class="btn btn-predict" onclick="predict()">
            <span class="spinner-border spinner-border-sm me-2" id="spinner"></span>
            <i class="fa-solid fa-wand-magic-sparkles me-2"></i>Identificar Segmento
          </button>

          <!-- Ejemplos rápidos -->
          <div class="mt-3">
            <div class="text-muted small mb-2">Ejemplos rápidos:</div>
            <div class="d-flex flex-wrap gap-2">
              <button class="btn btn-sm btn-outline-success" onclick="setExample(10, 6, 950)">🏆 VIP</button>
              <button class="btn btn-sm btn-outline-primary" onclick="setExample(120, 5, 820)">⭐ Activo</button>
              <button class="btn btn-sm btn-outline-warning" onclick="setExample(40, 3, 230)">🔄 Emergente</button>
              <button class="btn btn-sm btn-outline-danger"  onclick="setExample(260, 3, 440)">⚠️ En Riesgo</button>
              <button class="btn btn-sm btn-outline-secondary" onclick="setExample(280, 2, 75)">😴 Dormido</button>
            </div>
          </div>
        </div>
      </div>

      <!-- Info del modelo -->
      <div class="card card-form shadow mt-3">
        <div class="card-body p-3">
          <div class="small text-muted mb-2"><i class="fa-solid fa-info-circle me-1"></i>Parámetros del modelo</div>
          <table class="table table-sm info-table mb-0">
            <tr><th>Snapshot date</th><td>{{ meta.snapshot_date }}</td></tr>
            <tr><th>K-Means K</th><td>{{ meta.km_n_clusters }}</td></tr>
            <tr><th>DBSCAN eps / ms</th><td>{{ meta.db_eps }} / {{ meta.db_min_samples }}</td></tr>
            <tr><th>Silhouette KM</th><td>{{ meta.km_silhouette }}</td></tr>
            <tr><th>Silhouette DB</th><td>{{ meta.db_silhouette }}</td></tr>
          </table>
        </div>
      </div>
    </div>

    <!-- Resultados -->
    <div class="col-lg-8">

      <!-- Tabs -->
      <ul class="nav nav-tabs tab-switcher mb-3" id="resultTabs">
        <li class="nav-item">
          <a class="nav-link active" data-bs-toggle="tab" href="#tabKM">
            <i class="fa-solid fa-bullseye me-1"></i>K-Means (K=5)
          </a>
        </li>
        <li class="nav-item">
          <a class="nav-link" data-bs-toggle="tab" href="#tabDB">
            <i class="fa-solid fa-circle-nodes me-1"></i>DBSCAN
          </a>
        </li>
        <li class="nav-item">
          <a class="nav-link" data-bs-toggle="tab" href="#tabAll">
            <i class="fa-solid fa-table me-1"></i>Todos los Segmentos
          </a>
        </li>
      </ul>

      <div class="tab-content">

        <!-- K-Means Result -->
        <div class="tab-pane fade show active" id="tabKM">
          <div id="resultKM" class="result-card">
            <div class="d-flex align-items-center gap-3 mb-3">
              <div id="kmIcon" style="font-size:2.5rem"></div>
              <div>
                <div class="text-muted small">Segmento K-Means asignado</div>
                <div id="kmLabel" style="font-size:1.5rem; font-weight:700"></div>
                <div class="text-muted small">Cluster ID: <span id="kmClusterId"></span></div>
              </div>
            </div>

            <div class="row g-3 mb-3" id="kmMetrics"></div>

            <div class="strategy-box" id="kmStrategyBox">
              <div class="fw-bold mb-1"><i class="fa-solid fa-lightbulb me-1"></i>Estrategia recomendada</div>
              <div id="kmStrategy" class="small"></div>
            </div>
          </div>
          <div id="noResultKM" class="text-center py-5 text-muted">
            <i class="fa-solid fa-arrow-left fa-2x mb-3 d-block"></i>
            Ingresa los datos del cliente y presiona <strong>Identificar Segmento</strong>
          </div>
        </div>

        <!-- DBSCAN Result -->
        <div class="tab-pane fade" id="tabDB">
          <div id="resultDB" class="result-card">
            <div class="d-flex align-items-center gap-3 mb-3">
              <div id="dbIcon" style="font-size:2.5rem"></div>
              <div>
                <div class="text-muted small">Segmento DBSCAN asignado</div>
                <div id="dbLabel" style="font-size:1.5rem; font-weight:700"></div>
                <div class="text-muted small">Cluster ID: <span id="dbClusterId"></span></div>
              </div>
            </div>

            <div class="row g-3 mb-3" id="dbMetrics"></div>

            <div class="strategy-box" id="dbStrategyBox">
              <div class="fw-bold mb-1"><i class="fa-solid fa-lightbulb me-1"></i>Estrategia recomendada</div>
              <div id="dbStrategy" class="small"></div>
            </div>
          </div>
          <div id="noResultDB" class="text-center py-5 text-muted">
            <i class="fa-solid fa-arrow-left fa-2x mb-3 d-block"></i>
            Ingresa los datos y presiona <strong>Identificar Segmento</strong>
          </div>
        </div>

        <!-- All Segments -->
        <div class="tab-pane fade" id="tabAll">
          <div class="card card-form">
            <div class="card-header">Todos los Segmentos K-Means (K=5)</div>
            <div class="card-body p-0">
              <table class="table table-sm info-table mb-0">
                <thead><tr>
                  <th>Cluster</th><th>Perfil</th>
                  <th>Recency (días)</th><th>Frequency</th><th>Monetary ($)</th>
                  <th>Tamaño (n)</th>
                </tr></thead>
                <tbody>
                {% for row in km_profiles %}
                <tr>
                  <td><span class="badge" style="background:{{ km_colors[row.Cluster_KMeans] }}">
                    C{{ row.Cluster_KMeans }}</span></td>
                  <td>{{ row.label }}</td>
                  <td>{{ row.Recency }}</td>
                  <td>{{ row.Frequency }}</td>
                  <td>{{ row.Monetary }}</td>
                  <td>{{ row.n }}</td>
                </tr>
                {% endfor %}
                </tbody>
              </table>
            </div>
          </div>
          <div class="card card-form mt-3">
            <div class="card-header">Todos los Segmentos DBSCAN</div>
            <div class="card-body p-0">
              <table class="table table-sm info-table mb-0">
                <thead><tr>
                  <th>Cluster</th><th>Perfil</th>
                  <th>Recency (días)</th><th>Frequency</th><th>Monetary ($)</th>
                  <th>Tamaño (n)</th>
                </tr></thead>
                <tbody>
                {% for row in db_profiles %}
                <tr>
                  <td><span class="badge bg-info">C{{ row.Cluster_DBSCAN }}</span></td>
                  <td>{{ row.label }}</td>
                  <td>{{ row.Recency }}</td>
                  <td>{{ row.Frequency }}</td>
                  <td>{{ row.Monetary }}</td>
                  <td>{{ row.n }}</td>
                </tr>
                {% endfor %}
                </tbody>
              </table>
            </div>
          </div>
        </div>

      </div>
    </div>
  </div>
</div>

<footer>
  Segmentación de Ventas en Comercio Electrónico · Sergio Fernández · Ingeniería de Sistemas · ULA · 2025
</footer>

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
<script>
const KM_COLORS = {{ km_colors_js | safe }};

function setExample(r, f, m) {
  document.getElementById('recency').value   = r;
  document.getElementById('frequency').value = f;
  document.getElementById('monetary').value  = m;
}

async function predict() {
  const r = parseFloat(document.getElementById('recency').value);
  const f = parseFloat(document.getElementById('frequency').value);
  const m = parseFloat(document.getElementById('monetary').value);

  if (isNaN(r)||isNaN(f)||isNaN(m)||r<1||f<1||m<1) {
    alert('Por favor ingresa valores válidos (R≥1, F≥1, M≥1)');
    return;
  }

  document.getElementById('spinner').style.display = 'inline-block';

  try {
    const res  = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({recency:r, frequency:f, monetary:m})
    });
    const data = await res.json();

    // ── K-Means ──
    const km = data.kmeans;
    const kmColor = KM_COLORS[km.cluster] || '#2E86AB';

    document.getElementById('resultKM').style.display  = 'block';
    document.getElementById('resultKM').style.borderColor = kmColor;
    document.getElementById('noResultKM').style.display = 'none';
    document.getElementById('kmLabel').textContent     = km.perfil;
    document.getElementById('kmLabel').style.color     = kmColor;
    document.getElementById('kmClusterId').textContent = km.cluster;

    const stats = km.cluster_stats;
    document.getElementById('kmMetrics').innerHTML = `
      <div class="col-6 col-md-3"><div class="metric-box">
        <div class="val" style="color:${kmColor}">${stats['Recency media (días)']}d</div>
        <div class="lbl">Recency del cluster</div></div></div>
      <div class="col-6 col-md-3"><div class="metric-box">
        <div class="val" style="color:${kmColor}">${stats['Frequency media']}</div>
        <div class="lbl">Frequency del cluster</div></div></div>
      <div class="col-6 col-md-3"><div class="metric-box">
        <div class="val" style="color:${kmColor}">$${stats['Monetary media (USD)']}</div>
        <div class="lbl">Monetary del cluster</div></div></div>
      <div class="col-6 col-md-3"><div class="metric-box">
        <div class="val" style="color:${kmColor}">${stats['Tamaño del cluster'].toLocaleString()}</div>
        <div class="lbl">Clientes en cluster</div></div></div>`;

    document.getElementById('kmStrategy').textContent = km.estrategia;
    document.getElementById('kmStrategyBox').style.borderColor = kmColor;

    // ── DBSCAN ──
    const db = data.dbscan;
    document.getElementById('resultDB').style.display  = 'block';
    document.getElementById('noResultDB').style.display = 'none';
    document.getElementById('dbLabel').textContent     = db.perfil;
    document.getElementById('dbClusterId').textContent = db.cluster;

    const ds = db.cluster_stats;
    document.getElementById('dbMetrics').innerHTML = `
      <div class="col-6 col-md-3"><div class="metric-box">
        <div class="val" style="color:#2E86AB">${ds['Recency media (días)']}d</div>
        <div class="lbl">Recency del cluster</div></div></div>
      <div class="col-6 col-md-3"><div class="metric-box">
        <div class="val" style="color:#2E86AB">${ds['Frequency media']}</div>
        <div class="lbl">Frequency del cluster</div></div></div>
      <div class="col-6 col-md-3"><div class="metric-box">
        <div class="val" style="color:#2E86AB">$${ds['Monetary media (USD)']}</div>
        <div class="lbl">Monetary del cluster</div></div></div>
      <div class="col-6 col-md-3"><div class="metric-box">
        <div class="val" style="color:#2E86AB">${ds['Tamaño del cluster'].toLocaleString()}</div>
        <div class="lbl">Clientes en cluster</div></div></div>`;

    document.getElementById('dbStrategy').textContent = db.estrategia;

  } catch(e) {
    alert('Error al conectar con el servidor: ' + e.message);
  } finally {
    document.getElementById('spinner').style.display = 'none';
  }
}
</script>
</body>
</html>"""


@app.route('/')
def index():
    km_colors_js = json.dumps(COLORS_KM)
    km_colors    = COLORS_KM
    return render_template_string(HTML,
        meta=meta,
        km_profiles=km_profiles,
        db_profiles=db_profiles,
        km_colors=km_colors,
        km_colors_js=km_colors_js)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    r, f, m = float(data['recency']), float(data['frequency']), float(data['monetary'])

    # K-Means prediction
    km_cluster = predict_km(r, f, m)
    km_row     = km_by_cluster.get(km_cluster, {})
    km_result  = {
        'cluster':    km_cluster,
        'perfil':     LABELS_KM.get(km_cluster, f'Cluster {km_cluster}'),
        'estrategia': STRATEGIES_KM.get(km_cluster, ''),
        'cluster_stats': {
            'Recency media (días)':  round(float(km_row.get('Recency',   0)), 1),
            'Frequency media':       round(float(km_row.get('Frequency', 0)), 2),
            'Monetary media (USD)':  round(float(km_row.get('Monetary',  0)), 2),
            'Tamaño del cluster':    int(km_row.get('n', 0)),
        }
    }

    # DBSCAN prediction
    db_cluster = predict_db(r, f, m)
    db_row     = db_by_cluster.get(db_cluster, {})
    db_result  = {
        'cluster':    db_cluster,
        'perfil':     LABELS_DB.get(db_cluster, f'Cluster {db_cluster}'),
        'estrategia': STRATEGIES_DB.get(db_cluster, ''),
        'cluster_stats': {
            'Recency media (días)':  round(float(db_row.get('Recency',   0)), 1),
            'Frequency media':       round(float(db_row.get('Frequency', 0)), 2),
            'Monetary media (USD)':  round(float(db_row.get('Monetary',  0)), 2),
            'Tamaño del cluster':    int(db_row.get('n', 0)),
        }
    }

    return jsonify({'kmeans': km_result, 'dbscan': db_result})


if __name__ == '__main__':
    print("=" * 55)
    print("  Sistema Recomendador de Segmento de Cliente")
    print("  Abre tu navegador en:  http://localhost:5000")
    print("=" * 55)
    app.run(debug=False, host='0.0.0.0', port=5000)
