"""Escenario FICTICIO de una planta de productos de arcilla y EPS, para un proyecto académico.

Todas las cifras (consumos, inventarios, lead times, precios, proveedores) son INVENTADAS. Los materiales son
categorías típicas de una planta de productos de arcilla extruida y EPS; las cantidades no representan la
formulación, la producción ni las compras reales de ninguna planta. Los proveedores son nombres ficticios.
Uso: datos supuestos para un caso ilustrativo, como los casos con datos supuestos de las filminas del curso.

Escenarios sembrados para que el agente tenga algo que detectar:
  MP-01 Arena          alza sostenida de 40% en 4 semanas, mínimo del ERP viejo -> CRITICA + DEMANDA_AL_ALZA
  MP-02 Carbonato Ba   fuente única, lead time largo y variable, 2a fuente en validación -> FUENTE_UNICA, PEDIR
  MP-03 Perla EPS      alza que también ocurrió hace un año + almacén casi lleno -> ESTACIONAL_PROBABLE, capacidad
  MP-04 Tarima         el proveedor más barato entrega mal -> ahorro solo con proveedor calificado
  MP-05 Película       existencia muy arriba del máximo -> EXCESO
  MP-06 Fleje          alza de 9% del mismo proveedor -> ALZA_DE_PRECIO
  MP-07 Pigmento       estable y bien surtido -> sin alertas (control: el agente no debe inventar problemas)
  MP-08 Esquinero      mínimo del ERP inflado -> MIN_ERP_POR_ENCIMA (capital de trabajo de más)
  MP-09 Engobe nuevo   10 semanas de historia -> DATOS_INSUFICIENTES
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261129)
OUT = Path(__file__).parent / "data" / "escenario_ficticio"
OUT.mkdir(parents=True, exist_ok=True)
CORTE = pd.Timestamp("2026-11-29")
INICIO = pd.Timestamp("2024-12-02")
FUENTE = "SINTETICO_ESCENARIO_FICTICIO_NO_ES_DATO_REAL"
PLANTA = "PLANTA_DEMO_FICTICIA"

# articulo, descripcion, unidad, costo, nivel_servicio, costo_pedido, tasa_mantener, moq, multiplo, capacidad, lt_declarado
arts = pd.DataFrame([
    ["MP-01", "Arena silica", "t", 450, 0.97, 1800, 0.22, 30, 30, 3000, 8],
    ["MP-02", "Carbonato de bario", "kg", 14, 0.98, 3500, 0.25, 5000, 1000, 60000, 45],
    ["MP-03", "Perla de EPS", "kg", 48, 0.97, 3000, 0.22, 2000, 1000, 120000, 21],
    ["MP-04", "Tarima de madera", "pza", 165, 0.95, 900, 0.20, 200, 100, 9000, 7],
    ["MP-05", "Pelicula stretch", "rollo", 310, 0.95, 700, 0.20, 50, 25, 1500, 10],
    ["MP-06", "Fleje", "rollo", 540, 0.95, 700, 0.20, 20, 10, 800, 12],
    ["MP-07", "Pigmento oxido de hierro", "kg", 38, 0.95, 2500, 0.25, 500, 250, 20000, 25],
    ["MP-08", "Esquinero de carton", "pza", 6, 0.95, 500, 0.20, 2000, 1000, 60000, 7],
    ["MP-09", "Engobe nuevo", "kg", 75, 0.95, 1500, 0.22, 500, 250, 10000, 25],
], columns=["articulo", "descripcion", "unidad", "costo_unitario", "nivel_servicio", "costo_pedido",
            "tasa_mantener_anual", "moq", "multiplo_pedido", "capacidad_almacen", "lead_time_declarado_dias"])
arts["planta"] = PLANTA
arts["moneda"] = "MXN"
arts["fuente"] = FUENTE
arts["fecha_corte"] = str(CORTE.date())
arts.to_csv(OUT / "articulos.csv", index=False)

base_sem = {"MP-01": 260, "MP-02": 4000, "MP-03": 22000, "MP-04": 1400, "MP-05": 90, "MP-06": 45,
            "MP-07": 1500, "MP-08": 5000, "MP-09": 1200}
cv_sem = {"MP-01": 0.10, "MP-02": 0.12, "MP-03": 0.10, "MP-04": 0.10, "MP-05": 0.15, "MP-06": 0.12,
          "MP-07": 0.10, "MP-08": 0.10, "MP-09": 0.10}
dias = pd.date_range(INICIO, CORTE, freq="D")
dias = dias[dias.weekday < 6]  # lunes a sábado
filas = []
for a, b in base_sem.items():
    for f in dias:
        if a == "MP-09" and f < CORTE - pd.Timedelta(weeks=10):
            continue
        mult = 1.0
        semanas_al_corte = (CORTE - f).days / 7
        if a == "MP-01" and semanas_al_corte < 4:
            mult = 1.40
        if a == "MP-03" and (semanas_al_corte < 4 or 52 <= semanas_al_corte < 56):
            mult = 1.30
        q = max(0.0, rng.normal(b * mult / 6, b * mult / 6 * cv_sem[a] * np.sqrt(6)))
        filas.append([f.date(), a, round(q, 2)])
pd.DataFrame(filas, columns=["fecha", "articulo", "cantidad"]).to_csv(OUT / "consumo.csv", index=False)

# proveedor ficticio, precio, lead time medio, desviación, prob. a tiempo, fracción de rechazo
prov_cfg = {
    "MP-01": [("ARENAS-ALFA", 450, 8, 2, 0.93, 0.005), ("ARENAS-BETA", 462, 10, 3, 0.88, 0.010)],
    "MP-02": [("QUIMICOS-GAMMA", 14, 45, 15, 0.70, 0.010)],
    "MP-03": [("PETRO-THETA", 48, 21, 3, 0.90, 0.003), ("PETRO-IOTA", 49.5, 25, 4, 0.88, 0.004)],
    "MP-04": [("TARIMAS-DELTA", 172, 6, 1, 0.95, 0.010), ("TARIMAS-EPSILON", 158, 7, 1, 0.98, 0.008),
              ("TARIMAS-ZETA", 150, 9, 4, 0.72, 0.050)],
    "MP-05": [("EMPAQUES-ETA", 310, 10, 2, 0.92, 0.005)],
    "MP-06": [("EMPAQUES-ETA", 520, 12, 2, 0.91, 0.005), ("FLEJES-OMEGA", 548, 11, 2, 0.94, 0.004)],
    "MP-07": [("COLOR-LAMBDA", 38, 24, 3, 0.95, 0.004), ("COLOR-MU", 39, 26, 3, 0.93, 0.005)],
    "MP-08": [("CARTON-NU", 6, 7, 1, 0.95, 0.004), ("CARTON-XI", 6.2, 8, 1, 0.93, 0.005)],
    "MP-09": [("COLOR-LAMBDA", 75, 25, 5, 0.85, 0.010)],
}
rec = []
for a, provs in prov_cfg.items():
    cada = 21 if a in ("MP-02", "MP-03", "MP-07") else 14
    inicio = INICIO if a != "MP-09" else CORTE - pd.Timedelta(weeks=10)
    fechas = pd.date_range(inicio, CORTE - pd.Timedelta(days=35), freq=f"{cada}D")
    for i, fp in enumerate(fechas):
        prov, precio, lt, sdl, p_tiempo, p_rech = provs[i % len(provs)]
        lt_real = max(2, int(round(rng.normal(lt, sdl))))
        prometida = fp + pd.Timedelta(days=lt)
        llegada = fp + pd.Timedelta(days=lt_real)
        if rng.random() < p_tiempo and llegada > prometida:
            llegada = prometida
        pedida = round(base_sem[a] * cada / 7, 0)
        recibida = pedida if rng.random() < 0.95 else round(pedida * 0.90, 0)
        rech = round(recibida * p_rech * rng.uniform(0.5, 1.5), 1)
        pu = precio * (1 + rng.normal(0, 0.01))
        if a == "MP-06" and i == len(fechas) - 1:
            prov, pu = "EMPAQUES-ETA", 520 * 1.09
        rec.append([prov, a, fp.date(), prometida.date(), llegada.date(), pedida, recibida, rech, round(pu, 2), "MXN",
                    int(rng.random() < 0.08)])
pd.DataFrame(rec, columns=["proveedor", "articulo", "fecha_pedido", "fecha_prometida", "fecha_recepcion", "cantidad_pedida",
                           "cantidad_recibida", "cantidad_rechazada", "precio_unitario", "moneda", "urgente"]
             ).to_csv(OUT / "recepciones.csv", index=False)

apr = [["MP-01", "ARENAS-ALFA", "APROBADO"], ["MP-01", "ARENAS-BETA", "APROBADO"],
       ["MP-02", "QUIMICOS-GAMMA", "APROBADO"], ["MP-02", "QUIMICOS-KAPPA", "EN_VALIDACION"],
       ["MP-03", "PETRO-THETA", "APROBADO"], ["MP-03", "PETRO-IOTA", "APROBADO"],
       ["MP-04", "TARIMAS-DELTA", "APROBADO"], ["MP-04", "TARIMAS-EPSILON", "APROBADO"], ["MP-04", "TARIMAS-ZETA", "APROBADO"],
       ["MP-05", "EMPAQUES-ETA", "APROBADO"],
       ["MP-06", "EMPAQUES-ETA", "APROBADO"], ["MP-06", "FLEJES-OMEGA", "APROBADO"],
       ["MP-07", "COLOR-LAMBDA", "APROBADO"], ["MP-07", "COLOR-MU", "APROBADO"],
       ["MP-08", "CARTON-NU", "APROBADO"], ["MP-08", "CARTON-XI", "APROBADO"],
       ["MP-09", "COLOR-LAMBDA", "APROBADO"]]
pd.DataFrame(apr, columns=["articulo", "proveedor", "estatus"]).to_csv(OUT / "proveedores_aprobados.csv", index=False)

inv = pd.DataFrame([
    ["MP-01", 320, 0, 400, 900], ["MP-02", 30000, 10000, 25000, 50000], ["MP-03", 70000, 0, 60000, 110000],
    ["MP-04", 2600, 1400, 2200, 5000], ["MP-05", 1100, 0, 150, 400], ["MP-06", 120, 60, 90, 220],
    ["MP-07", 9000, 0, 6500, 13000], ["MP-08", 22000, 0, 15000, 30000], ["MP-09", 1500, 0, 1000, 3000],
], columns=["articulo", "existencia", "en_transito", "min_actual", "max_actual"])
inv["fecha_corte"] = str(CORTE.date())
inv.to_csv(OUT / "inventario.csv", index=False)

# ventas de producto terminado (t/día), +25% en las últimas 6 semanas: señal adelantada
vf = []
for f in pd.date_range(INICIO, CORTE, freq="D"):
    if f.weekday() == 6:
        continue
    m = 1.25 if (CORTE - f).days < 42 else 1.0
    vf.append([f.date(), PLANTA, round(max(0, rng.normal(900 * m, 120)), 1)])
pd.DataFrame(vf, columns=["fecha", "planta", "cantidad"]).to_csv(OUT / "ventas_pt.csv", index=False)
print(f"Escenario ficticio escrito en {OUT}")
