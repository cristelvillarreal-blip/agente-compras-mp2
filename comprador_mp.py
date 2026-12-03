"""Agente Comprador de Materias Primas: motor de cálculo reproducible.

El asistente de IA (ChatGPT o Claude) razona y redacta; este programa calcula. Ningún número
del informe del agente debe salir de otro lugar que no sea outputs/result.json.

Entradas (CSV exportados de Business Central o equivalentes):
  articulos.csv            articulo,descripcion,unidad,planta,costo_unitario,moneda,fuente,fecha_corte
                           opcionales: nivel_servicio,costo_pedido,tasa_mantener_anual,moq,
                           multiplo_pedido,capacidad_almacen,lead_time_declarado_dias
  consumo.csv              fecha,articulo,cantidad          (salidas de almacén a producción, positivas)
  inventario.csv           articulo,existencia,en_transito,min_actual,max_actual,fecha_corte
  recepciones.csv          proveedor,articulo,fecha_pedido,fecha_prometida,fecha_recepcion,
                           cantidad_pedida,cantidad_recibida,cantidad_rechazada,precio_unitario,moneda
                           opcional: urgente (0/1)
  proveedores_aprobados.csv (opcional) articulo,proveedor,estatus  (APROBADO / EN_VALIDACION / SUSPENDIDO)
  ventas_pt.csv            (opcional) fecha,cantidad[,planta]  ventas de producto terminado, señal adelantada

Uso:
  python comprador_mp.py --datos data/escenario_ficticio --salida outputs [--anonimizar]
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from statistics import NormalDist  # librería estándar: el motor no necesita SciPy

VERSION = "1.0"

PARAMS = {
    "semanas_min_historia": 26,      # menos historia = no se calcula mín/máx
    "semanas_recientes": 4,          # ventana para detectar alza
    "semanas_base": 22,              # semanas -26 a -5 como línea base
    "semanas_plan": 13,              # demanda de planeación sin alza
    "semanas_sigma": 26,             # ventana de variabilidad
    "umbral_alza": 0.20,             # +20% vs base
    "z_alza": 2.0,                   # y estadísticamente distinto de la base
    "semanas_persistencia": 3,       # y al menos 3 de las 4 semanas recientes arriba (+10%) de la base
    "nivel_servicio_default": 0.95,
    "recepciones_min_lead_time": 3,
    "cv_lead_time_supuesto": 0.25,   # si solo hay lead time declarado
    "tolerancia_dias_a_tiempo": 0,
    "fraccion_completo": 0.98,       # in-full
    "factor_exceso": 1.10,
    "alza_precio": 0.05,
    "otif_min_alterno": 0.85,         # mismo umbral que riesgo alto en Kraljic
    "rechazo_max_alterno": 0.02,
    "semanas_revision": 2,           # lote si no hay costos para EOQ
    "margen_min_desactualizado": 0.10,
    "margen_min_inflado": 0.30,      # mínimo del ERP 30% arriba del recomendado = capital de más
    "pesos_proveedor": {"otif": 0.40, "calidad": 0.25, "lead_time": 0.20, "precio": 0.15},
}

REQ = {
    "articulos": {"articulo", "descripcion", "unidad", "planta", "costo_unitario", "moneda", "fuente", "fecha_corte"},
    "consumo": {"fecha", "articulo", "cantidad"},
    "inventario": {"articulo", "existencia", "en_transito", "min_actual", "max_actual", "fecha_corte"},
    "recepciones": {"proveedor", "articulo", "fecha_pedido", "fecha_prometida", "fecha_recepcion",
                    "cantidad_pedida", "cantidad_recibida", "cantidad_rechazada", "precio_unitario", "moneda"},
    "proveedores_aprobados": {"articulo", "proveedor", "estatus"},
    "ventas_pt": {"fecha", "cantidad"},
}


class DatosInvalidos(ValueError):
    pass


def _r(x, n=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), n)


def _num(row, col):
    v = row.get(col) if hasattr(row, "get") else None
    if v is None or pd.isna(v) or v == "":
        return None
    return float(v)


def leer(datos_dir):
    d = Path(datos_dir)
    out, hashes = {}, {}
    for nombre, cols in REQ.items():
        f = d / f"{nombre}.csv"
        if not f.exists():
            if nombre in ("proveedores_aprobados", "ventas_pt"):
                out[nombre] = None
                continue
            raise DatosInvalidos(f"Falta {f.name}")
        df = pd.read_csv(f)
        faltan = cols - set(df.columns)
        if faltan:
            raise DatosInvalidos(f"{f.name}: faltan columnas {sorted(faltan)}")
        out[nombre] = df
        hashes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    return out, hashes


def validar(t):
    for c in ("fecha",):
        t["consumo"][c] = pd.to_datetime(t["consumo"][c], errors="raise")
    for c in ("fecha_pedido", "fecha_prometida", "fecha_recepcion"):
        t["recepciones"][c] = pd.to_datetime(t["recepciones"][c], errors="raise")
    if (t["consumo"]["cantidad"] < 0).any():
        raise DatosInvalidos("consumo.csv tiene cantidades negativas; exporte salidas como positivas y excluya ajustes")
    if (t["recepciones"][["cantidad_pedida", "cantidad_recibida", "cantidad_rechazada", "precio_unitario"]] < 0).any().any():
        raise DatosInvalidos("recepciones.csv tiene valores negativos")
    if (t["recepciones"]["fecha_recepcion"] < t["recepciones"]["fecha_pedido"]).any():
        raise DatosInvalidos("recepciones.csv: hay recepciones anteriores a su pedido")
    cortes = t["inventario"]["fecha_corte"].astype(str).unique()
    if len(cortes) != 1:
        raise DatosInvalidos(f"inventario.csv debe tener una sola fecha_corte; tiene {list(cortes)}")
    if t["articulos"]["articulo"].duplicated().any():
        raise DatosInvalidos("articulos.csv tiene artículos duplicados")
    sin_maestro = set(t["inventario"]["articulo"]) - set(t["articulos"]["articulo"])
    if sin_maestro:
        raise DatosInvalidos(f"Artículos en inventario sin maestro: {sorted(sin_maestro)}")
    if t["ventas_pt"] is not None:
        t["ventas_pt"]["fecha"] = pd.to_datetime(t["ventas_pt"]["fecha"], errors="raise")
    return pd.Timestamp(cortes[0])


def serie_semanal(df, inicio, corte, col_fecha="fecha", col_cant="cantidad"):
    """Semanas completas lunes-domingo, etiquetadas por domingo, hasta el último domingo <= corte."""
    fin = corte - pd.Timedelta(days=(corte.weekday() + 1) % 7)
    primer_domingo = inicio + pd.Timedelta(days=(6 - inicio.weekday()) % 7)
    if inicio.weekday() != 0:          # primera semana parcial: se descarta
        primer_domingo += pd.Timedelta(days=7)
    idx = pd.date_range(primer_domingo, fin, freq="W-SUN")
    if df is None or df.empty:
        return pd.Series(0.0, index=idx)
    s = df.set_index(col_fecha)[col_cant].resample("W-SUN").sum()
    return s.reindex(idx, fill_value=0.0).astype(float)


def detectar_alza(w, p=PARAMS):
    R, B = p["semanas_recientes"], p["semanas_base"]
    if len(w) < R + B:
        return None
    rec, base = w.iloc[-R:], w.iloc[-(R + B):-R]
    mb, sb, mr = base.mean(), base.std(ddof=1), rec.mean()
    crec = (mr / mb - 1) if mb > 0 else (math.inf if mr > 0 else 0.0)
    z = (mr - mb) / (sb / math.sqrt(R)) if sb > 0 else (math.inf if mr > mb else 0.0)
    persist = int((rec > mb * (1 + p["umbral_alza"] / 2)).sum())
    res = {"media_base_semanal": _r(mb), "media_reciente_semanal": _r(mr),
           "crecimiento_pct": _r(crec * 100, 1), "z": _r(z, 2), "semanas_arriba_de_base": persist,
           "alza": bool(crec >= p["umbral_alza"] and z >= p["z_alza"] and persist >= p["semanas_persistencia"]),
           "estacional_probable": None}
    if len(w) >= 52 + R + B:
        w1 = w.iloc[:-52]
        r1, b1 = w1.iloc[-R:].mean(), w1.iloc[-(R + B):-R].mean()
        crec1 = (r1 / b1 - 1) if b1 > 0 else 0.0  # comparación simple; con 1 año de referencia es indicio, no prueba
        res["crecimiento_mismo_periodo_anio_anterior_pct"] = _r(crec1 * 100, 1)
        res["estacional_probable"] = bool(crec1 >= p["umbral_alza"])
    return res


def stock_seguridad(z, d_sem, sd_sem, L_sem, sdL_sem):
    return z * math.sqrt(L_sem * sd_sem ** 2 + (d_sem ** 2) * sdL_sem ** 2)


def redondear_lote(q, moq, mult):
    q = max(q, moq or 0)
    if mult and mult > 0:
        q = math.ceil(q / mult - 1e-9) * mult
    return q


def costo_anual(D, Q, S, h, c):
    return D / Q * S + Q / 2 * h * c


def lead_time(rec_art, art, p=PARAMS):
    lt = (rec_art["fecha_recepcion"] - rec_art["fecha_pedido"]).dt.days
    if len(lt) >= p["recepciones_min_lead_time"]:
        return float(lt.mean()), float(lt.std(ddof=1)), "MEDIDO_RECEPCIONES", int(len(lt))
    dec = _num(art, "lead_time_declarado_dias")
    if dec:
        return dec, dec * p["cv_lead_time_supuesto"], "SUPUESTO_LEAD_TIME_DECLARADO", int(len(lt))
    return None, None, "SIN_LEAD_TIME", int(len(lt))


def analizar(datos_dir, p=PARAMS):
    t, hashes = leer(datos_dir)
    corte = validar(t)
    arts, cons, inv, rec = t["articulos"].set_index("articulo"), t["consumo"], t["inventario"].set_index("articulo"), t["recepciones"]
    demo = arts["fuente"].astype(str).str.upper().str.contains("SINTETICO").any()
    inicio = cons["fecha"].min()
    rec12 = rec[rec["fecha_recepcion"] > corte - pd.Timedelta(days=364)].copy()
    avisos = []

    # Señal adelantada de ventas de producto terminado
    senal_pt = {}
    if t["ventas_pt"] is not None:
        v = t["ventas_pt"]
        grupos = v.groupby("planta") if "planta" in v.columns else [("TODAS", v)]
        for planta, g in grupos:
            senal_pt[str(planta)] = detectar_alza(serie_semanal(g, v["fecha"].min(), corte), p)

    # ---------------- Proveedores ----------------
    rec12["dias_lt"] = (rec12["fecha_recepcion"] - rec12["fecha_pedido"]).dt.days
    rec12["a_tiempo"] = rec12["fecha_recepcion"] <= rec12["fecha_prometida"] + pd.Timedelta(days=p["tolerancia_dias_a_tiempo"])
    rec12["completo"] = rec12["cantidad_recibida"] >= p["fraccion_completo"] * rec12["cantidad_pedida"]
    rec12["otif"] = rec12["a_tiempo"] & rec12["completo"]
    rec12["importe"] = rec12["cantidad_recibida"] * rec12["precio_unitario"]
    # índice de precio dentro de cada artículo y moneda: 1.00 = proveedor más barato
    pp = rec12.groupby(["articulo", "moneda", "proveedor"]).apply(
        lambda g: g["importe"].sum() / g["cantidad_recibida"].sum() if g["cantidad_recibida"].sum() > 0 else np.nan,
        include_groups=False).rename("precio_prom").reset_index()
    pp["indice_precio"] = pp["precio_prom"] / pp.groupby(["articulo", "moneda"])["precio_prom"].transform("min")
    rec12 = rec12.merge(pp[["articulo", "moneda", "proveedor", "indice_precio"]], on=["articulo", "moneda", "proveedor"], how="left")

    aprob = t["proveedores_aprobados"]
    if aprob is None:
        avisos.append("Sin proveedores_aprobados.csv: se toma como utilizable a todo proveedor con recepciones en 12 meses (SUPUESTO).")

    w = p["pesos_proveedor"]
    proveedores = []
    for prov, g in rec12.groupby("proveedor"):
        n = len(g)
        otif = g["otif"].mean()
        rech = g["cantidad_rechazada"].sum() / g["cantidad_recibida"].sum() if g["cantidad_recibida"].sum() > 0 else np.nan
        lt_m, lt_s = g["dias_lt"].mean(), g["dias_lt"].std(ddof=1) if n > 1 else 0.0
        cv = lt_s / lt_m if lt_m > 0 else np.nan
        idx_p = g["indice_precio"].mean()
        s_otif = otif * 100
        s_cal = max(0.0, 1 - min(rech / 0.05, 1)) * 100 if not np.isnan(rech) else np.nan
        s_lt = max(0.0, 1 - min(cv, 1)) * 100 if not np.isnan(cv) else np.nan
        s_pre = 100 / idx_p if idx_p and not np.isnan(idx_p) else np.nan
        score = w["otif"] * s_otif + w["calidad"] * s_cal + w["lead_time"] * s_lt + w["precio"] * s_pre
        if n < p["recepciones_min_lead_time"]:
            clase = "SIN_EVIDENCIA_SUFICIENTE"
        else:
            clase = "A_CONFIABLE" if score >= 85 else ("B_VIGILAR" if score >= 70 else "C_PLAN_DE_MEJORA_O_ALTERNO")
            if clase == "A_CONFIABLE" and otif < 0.85:
                clase = "B_VIGILAR"  # un buen precio no compensa entregas incumplidas
        urg = _r(g["urgente"].mean() * 100, 1) if "urgente" in g.columns else None
        proveedores.append({
            "proveedor": prov, "recepciones_12m": int(n), "articulos": sorted(g["articulo"].unique().tolist()),
            "otif_pct": _r(otif * 100, 1), "a_tiempo_pct": _r(g["a_tiempo"].mean() * 100, 1),
            "completo_pct": _r(g["completo"].mean() * 100, 1), "rechazo_pct": _r(rech * 100, 2),
            "lead_time_prom_dias": _r(lt_m, 1), "lead_time_cv": _r(cv, 2), "indice_precio_prom": _r(idx_p, 3),
            "pedidos_urgentes_pct": urg, "puntaje": _r(score, 1), "clase": clase,
            "importe_12m_por_moneda": {m: _r(x) for m, x in g.groupby("moneda")["importe"].sum().items()},
        })
    prov_idx = {x["proveedor"]: x for x in proveedores}

    # ---------------- Artículos: mín/máx y alertas ----------------
    articulos, ahorros, gasto = [], [], {}
    for art_id, art in arts.iterrows():
        art = art.to_dict()
        item = {"articulo": art_id, "descripcion": art["descripcion"], "unidad": art["unidad"], "planta": art["planta"],
                "moneda": art["moneda"], "alertas": [], "supuestos": []}
        ca_ = cons[cons["articulo"] == art_id]
        # la historia de cada artículo empieza en su primer consumo: no se rellenan semanas previas a su alta
        serie = serie_semanal(ca_, ca_["fecha"].min() if len(ca_) else corte, corte)
        item["semanas_historia"] = int(len(serie))
        ra = rec[rec["articulo"] == art_id]
        ra12 = rec12[rec12["articulo"] == art_id]

        # riesgo de suministro (curso: alternativas utilizables, no número de proveedores)
        con_hist = set(ra12["proveedor"])
        if aprob is not None:
            ok = set(aprob[(aprob["articulo"] == art_id) & (aprob["estatus"].str.upper() == "APROBADO")]["proveedor"])
            utilizables = sorted(ok & con_hist)
            en_val = sorted(aprob[(aprob["articulo"] == art_id) & (aprob["estatus"].str.upper() == "EN_VALIDACION")]["proveedor"])
        else:
            utilizables, en_val = sorted(con_hist), []
        share = ra12.groupby("proveedor")["cantidad_recibida"].sum()
        conc = float(share.max() / share.sum()) if share.sum() > 0 else None
        item["suministro"] = {"proveedores_utilizables": utilizables, "en_validacion": en_val,
                              "concentracion_principal_pct": _r(conc * 100 if conc is not None else None, 1),
                              "proveedor_principal": share.idxmax() if share.sum() > 0 else None}

        if art_id not in inv.index:
            item["estatus"] = "SIN_INVENTARIO"
            item["alertas"].append("SIN_REGISTRO_DE_INVENTARIO")
            articulos.append(item)
            continue
        iv = inv.loc[art_id]
        exist, trans = float(iv["existencia"]), float(iv["en_transito"])
        item.update({"existencia": _r(exist), "en_transito": _r(trans), "min_actual": _r(_num(iv, "min_actual")),
                     "max_actual": _r(_num(iv, "max_actual"))})

        if len(serie) < p["semanas_min_historia"]:
            item["estatus"] = "DATOS_INSUFICIENTES"
            item["alertas"].append(f"HISTORIA_MENOR_A_{p['semanas_min_historia']}_SEMANAS")
            articulos.append(item)
            continue
        LTd, sdLTd, lt_base, n_lt = lead_time(ra, art, p)
        item["lead_time"] = {"dias": _r(LTd, 1), "desv_dias": _r(sdLTd, 1), "base": lt_base, "recepciones": n_lt}
        if LTd is None:
            item["estatus"] = "DATOS_INSUFICIENTES"
            item["alertas"].append("SIN_LEAD_TIME")
            articulos.append(item)
            continue
        if lt_base.startswith("SUPUESTO"):
            item["supuestos"].append("Lead time declarado; desviación supuesta = 25% del promedio.")

        alza = detectar_alza(serie, p)
        item["demanda"] = alza
        d = alza["media_reciente_semanal"] if alza["alza"] else float(serie.iloc[-p["semanas_plan"]:].mean())
        base_d = "RECIENTE_4_SEM_POR_ALZA" if alza["alza"] else f"PROMEDIO_{p['semanas_plan']}_SEM"
        sd = float(serie.iloc[-p["semanas_sigma"]:].std(ddof=1))
        ns = _num(art, "nivel_servicio") or p["nivel_servicio_default"]
        if not _num(art, "nivel_servicio"):
            item["supuestos"].append(f"Nivel de servicio por defecto {p['nivel_servicio_default']:.0%}.")
        z = float(NormalDist().inv_cdf(ns))
        L, sdL = LTd / 7, sdLTd / 7
        ss = stock_seguridad(z, d, sd, L, sdL)
        rop = d * L + ss
        D = d * 52
        S, h, c = _num(art, "costo_pedido"), _num(art, "tasa_mantener_anual"), _num(art, "costo_unitario")
        moq, mult = _num(art, "moq"), _num(art, "multiplo_pedido")
        if S and h and c and D > 0:
            q_raw, q_base = math.sqrt(2 * D * S / (h * c)), "EOQ"
        else:
            q_raw, q_base = d * p["semanas_revision"], f"REVISION_{p['semanas_revision']}_SEM"
            item["supuestos"].append("Sin costo de pedido o tasa de mantener: lote = demanda de 2 semanas.")
        q = redondear_lote(q_raw, moq, mult)
        mx = rop + q
        cap = _num(art, "capacidad_almacen")
        if cap:
            if rop > cap:
                item["alertas"].append("CONFLICTO_CAPACIDAD_PUNTO_REORDEN_MAYOR_A_ALMACEN")
            if mx > cap:
                mx = cap
                item["alertas"].append("MAX_LIMITADO_POR_CAPACIDAD")
                item["lote_efectivo_por_capacidad"] = _r(max(cap - rop, 0))  # lo que cabe entre el mínimo y el almacén
        pos = exist + trans
        diaria = d / 7
        cob = exist / diaria if diaria > 0 else None
        item["calculo"] = {
            "demanda_semanal_plan": _r(d), "base_demanda": base_d, "desv_semanal": _r(sd), "nivel_servicio": ns,
            "z": _r(z, 3), "stock_seguridad": _r(ss), "punto_reorden_min": _r(rop), "lote": _r(q), "base_lote": q_base,
            "lote_sin_redondear": _r(q_raw), "max": _r(mx), "posicion_inventario": _r(pos),
            "cobertura_dias_existencia": _r(cob, 1),
            "formula": "SS = z*sqrt(L*sd^2 + d^2*sdL^2); MIN = d*L + SS; MAX = MIN + lote (semanas)",
        }
        # alertas
        if pos <= ss or (cob is not None and cob < LTd and pos <= rop):
            item["alertas"].append("CRITICA_RIESGO_DE_FALTANTE")
        elif pos <= rop:
            item["alertas"].append("PEDIR")
        if alza["alza"]:
            item["alertas"].append("DEMANDA_AL_ALZA_ESTACIONAL_PROBABLE" if alza["estacional_probable"] else "DEMANDA_AL_ALZA")
        planta_sig = senal_pt.get(str(art["planta"])) or senal_pt.get("TODAS")
        # la señal de ventas de producto terminado es de planta: se informa una vez, no como alerta de cada material
        item["senal_ventas_pt_al_alza"] = bool(planta_sig and planta_sig["alza"])
        mn_act = _num(iv, "min_actual")
        if mn_act is not None and rop > mn_act * (1 + p["margen_min_desactualizado"]):
            item["alertas"].append("MIN_ERP_POR_DEBAJO_DEL_RECOMENDADO")
        elif mn_act is not None and mn_act > rop * (1 + p["margen_min_inflado"]) and not alza["alza"]:
            item["alertas"].append("MIN_ERP_POR_ENCIMA_DEL_RECOMENDADO")
            if c:
                ahorros.append({"tipo": "MINIMO_INFLADO", "articulo": art_id, "moneda": art["moneda"],
                                "min_actual": _r(mn_act), "min_recomendado": _r(rop),
                                "capital_inmovilizado": _r((mn_act - rop) * c),
                                "costo_mantener_anual": _r((mn_act - rop) * c * h) if h else None, "naturaleza": "ESTIMACION",
                                "condicion": "Bajar el mínimo solo si el proveedor sostiene su lead time; revisar antes de temporada alta."})
        if len(utilizables) <= 1:
            item["alertas"].append("FUENTE_UNICA_UTILIZABLE")
        if any(a.startswith(("CRITICA", "PEDIR")) for a in item["alertas"]):
            sug = redondear_lote(mx - pos, moq, mult)
            item["pedido_sugerido"] = {"cantidad": _r(sug), "fecha_limite": str(corte.date()),
                                       "posicion_despues_del_pedido": _r(pos + sug),
                                       "nota": "Sugerencia sujeta a aprobación humana; el agente no emite órdenes."}
        else:
            dias = (pos - rop) / diaria if diaria > 0 else None
            item["dias_para_llegar_al_min"] = _r(dias, 1)
        if exist > mx * p["factor_exceso"] and c:
            exc = exist - mx
            item["alertas"].append("EXCESO_DE_INVENTARIO")
            ahorros.append({"tipo": "EXCESO_INVENTARIO", "articulo": art_id, "moneda": art["moneda"],
                            "unidades_sobre_max": _r(exc), "capital_inmovilizado": _r(exc * c),
                            "costo_mantener_anual": _r(exc * c * h) if h else None, "naturaleza": "ESTIMACION",
                            "condicion": "Liberar capital requiere frenar compras hasta bajar al máximo; no vender material."})
        item["estatus"] = "CALCULADO"
        g_anual = D * c if c else None
        item["gasto_anual_estimado"] = _r(g_anual)
        if g_anual:
            gasto.setdefault(art["moneda"], {})[art_id] = g_anual

        # ahorro por precio: mejor proveedor aprobado con desempeño suficiente
        if len(ra12) and D > 0:
            for mon, gm in ra12.groupby("moneda"):
                pagado = gm["importe"].sum() / gm["cantidad_recibida"].sum()
                cand = []
                for prov, gp in gm.groupby("proveedor"):
                    sc = prov_idx.get(prov, {})
                    if (prov in utilizables and len(gp) >= p["recepciones_min_lead_time"]
                            and gp["otif"].mean() >= p["otif_min_alterno"]
                            and (gp["cantidad_rechazada"].sum() / gp["cantidad_recibida"].sum()) <= p["rechazo_max_alterno"]):
                        cand.append((gp["importe"].sum() / gp["cantidad_recibida"].sum(), prov))
                if cand:
                    best, bprov = min(cand)
                    if pagado > best * 1.005:
                        ahorros.append({"tipo": "PRECIO_ENTRE_PROVEEDORES", "articulo": art_id, "moneda": mon,
                                        "precio_promedio_pagado": _r(pagado, 4), "mejor_precio_calificado": _r(best, 4),
                                        "proveedor_referencia": bprov, "volumen_anual_plan": _r(D),
                                        "ahorro_potencial_anual": _r((pagado - best) * D),
                                        "ahorro_pct_sobre_gasto": _r((1 - best / pagado) * 100, 2), "naturaleza": "ESTIMACION",
                                        "condicion": "No verificada la capacidad del proveedor para más volumen ni el efecto en dependencia."})
                # alza de precio reciente
                gm = gm.sort_values("fecha_recepcion")
                ult = gm.iloc[-1]
                prev = gm[(gm["proveedor"] == ult["proveedor"]) & (gm["fecha_recepcion"] < ult["fecha_recepcion"]) &
                          (gm["fecha_recepcion"] >= ult["fecha_recepcion"] - pd.Timedelta(days=182))]
                if len(prev) >= 2:
                    ref = prev["importe"].sum() / prev["cantidad_recibida"].sum()
                    var = ult["precio_unitario"] / ref - 1
                    if var > p["alza_precio"]:
                        item["alertas"].append("ALZA_DE_PRECIO")
                        ahorros.append({"tipo": "ALZA_DE_PRECIO_A_NEGOCIAR", "articulo": art_id, "moneda": mon,
                                        "proveedor": ult["proveedor"], "precio_ultimo": _r(ult["precio_unitario"], 4),
                                        "precio_ref_6m_mismo_proveedor": _r(ref, 4), "variacion_pct": _r(var * 100, 1),
                                        "impacto_anual_si_se_mantiene": _r((ult["precio_unitario"] - ref) * D),
                                        "naturaleza": "ESTIMACION", "condicion": "Pedir justificación (índice, energía, tipo de cambio) antes de aceptar."})
        # ahorro por tamaño de lote
        if q_base == "EOQ" and len(ra12) and "MAX_LIMITADO_POR_CAPACIDAD" not in item["alertas"]:
            qa = float(ra12["cantidad_pedida"].mean())
            ca, ce = costo_anual(D, qa, S, h, c), costo_anual(D, q, S, h, c)
            if ca - ce > 0.01 * ca:
                ahorros.append({"tipo": "TAMANO_DE_LOTE", "articulo": art_id, "moneda": art["moneda"],
                                "lote_promedio_actual": _r(qa), "lote_recomendado": _r(q),
                                "costo_anual_actual": _r(ca), "costo_anual_recomendado": _r(ce),
                                "ahorro_potencial_anual": _r(ca - ce), "naturaleza": "ESTIMACION",
                                "condicion": "Supone costo de pedido y tasa de mantener del maestro; verificar flete por camión completo."})
        articulos.append(item)

    # ---------------- ABC y matriz de Kraljic ----------------
    for mon, g in gasto.items():
        orden = sorted(g.items(), key=lambda kv: -kv[1])
        tot, acum = sum(g.values()), 0.0
        for a, v in orden:
            acum += v
            clase = "A" if acum - v < 0.8 * tot else ("B" if acum - v < 0.95 * tot else "C")
            it = next(x for x in articulos if x["articulo"] == a)
            it["abc_gasto"] = clase
            it["participacion_gasto_pct"] = _r(v / tot * 100, 1)
    for it in articulos:
        sup = it["suministro"]
        principal = prov_idx.get(sup["proveedor_principal"]) if sup["proveedor_principal"] else None
        cv = (it.get("lead_time") or {}).get("desv_dias"), (it.get("lead_time") or {}).get("dias")
        cv = cv[0] / cv[1] if cv[0] is not None and cv[1] else 0
        riesgo_alto = (len(sup["proveedores_utilizables"]) <= 1 or cv > 0.5
                       or (principal is not None and principal["otif_pct"] is not None and principal["otif_pct"] < 85))
        impacto_alto = it.get("abc_gasto") == "A"
        it["kraljic"] = ("ESTRATEGICO" if impacto_alto and riesgo_alto else "APALANCAMIENTO" if impacto_alto
                         else "CUELLO_DE_BOTELLA" if riesgo_alto else "RUTINARIO")
        it["riesgo_suministro"] = "ALTO" if riesgo_alto else "BAJO"

    resumen = {
        "articulos": len(articulos),
        "calculados": sum(1 for x in articulos if x["estatus"] == "CALCULADO"),
        "datos_insuficientes": [x["articulo"] for x in articulos if x["estatus"] != "CALCULADO"],
        "criticos": [x["articulo"] for x in articulos if "CRITICA_RIESGO_DE_FALTANTE" in x["alertas"]],
        "con_pedido_sugerido": [x["articulo"] for x in articulos if "pedido_sugerido" in x],
        "pedir_sin_riesgo_critico": [x["articulo"] for x in articulos if "PEDIR" in x["alertas"]],
        "demanda_al_alza": [x["articulo"] for x in articulos if any(a.startswith("DEMANDA_AL_ALZA") for a in x["alertas"])],
        "fuente_unica": [x["articulo"] for x in articulos if "FUENTE_UNICA_UTILIZABLE" in x["alertas"]],
        "exceso": [x["articulo"] for x in articulos if "EXCESO_DE_INVENTARIO" in x["alertas"]],
        "minimo_inflado": [x["articulo"] for x in articulos if "MIN_ERP_POR_ENCIMA_DEL_RECOMENDADO" in x["alertas"]],
        "sin_alertas": [x["articulo"] for x in articulos if x["estatus"] == "CALCULADO" and not x["alertas"]],
        "ahorro_potencial_anual_por_moneda": {},
        "plantas_con_ventas_pt_al_alza": [k for k, v in senal_pt.items() if v and v["alza"]],
    }
    # El total anual suma solo ahorros recurrentes (precio y lote). El capital liberable es de una sola vez y las
    # alzas son un costo por evitar: se reportan aparte para que nadie los sume al ahorro anual.
    resumen["ahorro_potencial_anual_incluye"] = ["PRECIO_ENTRE_PROVEEDORES", "TAMANO_DE_LOTE"]
    resumen["ahorro_potencial_anual_por_tipo"] = {}
    resumen["capital_liberable_una_vez_por_moneda"] = {}
    resumen["alzas_por_negociar_impacto_anual_por_moneda"] = {}
    for a in ahorros:
        m = a["moneda"]
        if "ahorro_potencial_anual" in a:
            resumen["ahorro_potencial_anual_por_moneda"][m] = _r(resumen["ahorro_potencial_anual_por_moneda"].get(m, 0) + a["ahorro_potencial_anual"])
            t = resumen["ahorro_potencial_anual_por_tipo"].setdefault(m, {})
            t[a["tipo"]] = _r(t.get(a["tipo"], 0) + a["ahorro_potencial_anual"])
        if a["tipo"] in ("EXCESO_INVENTARIO", "MINIMO_INFLADO"):
            c = resumen["capital_liberable_una_vez_por_moneda"]
            c[m] = _r(c.get(m, 0) + a["capital_inmovilizado"])
        if a["tipo"] == "ALZA_DE_PRECIO_A_NEGOCIAR":
            c = resumen["alzas_por_negociar_impacto_anual_por_moneda"]
            c[m] = _r(c.get(m, 0) + a["impacto_anual_si_se_mantiene"])
    if demo:
        avisos.insert(0, "DATOS SINTETICOS (ESCENARIO FICTICIO): cifras inventadas para un caso ilustrativo; no describen la "
                         "operación, las compras, los precios ni los proveedores reales de ninguna planta.")

    return {
        "status": "SUCCESS", "version_motor": VERSION,
        "tipo_datos": "DEMO_SINTETICO" if demo else "USUARIO_VERIFICAR_FUENTE",
        "fecha_corte": str(corte.date()), "historia_desde": str(inicio.date()),
        "hash_entradas": hashes, "parametros": p, "avisos": avisos,
        "supuestos_generales": [
            "Demanda de materia prima = consumo registrado (salidas a producción); no usa fórmulas ni listas de materiales.",
            "Semanas completas lunes-domingo; la semana en curso se excluye.",
            "Stock de seguridad con demanda y lead time independientes y aproximadamente normales.",
            "Ahorros son estimaciones con su condición; ninguno es ahorro medido.",
            "El ahorro potencial anual suma solo precio entre proveedores y tamaño de lote; el capital liberable es de una sola vez y las alzas son un costo por evitar.",
            "Pesos del puntaje de proveedor y umbrales son decisiones de diseño, documentadas en parametros.",
        ],
        "senal_ventas_pt": senal_pt, "resumen": resumen, "articulos": articulos,
        "proveedores": sorted(proveedores, key=lambda x: -(x["puntaje"] or 0)), "ahorros": ahorros,
    }


def anonimizar(res):
    """Para entregables que salen de la empresa: sin nombres de proveedor, descripciones, precios ni montos."""
    provs = {x["proveedor"] for x in res["proveedores"]}
    for a in res["articulos"]:
        su = a["suministro"]
        provs |= set(su["proveedores_utilizables"]) | set(su["en_validacion"])
        if su["proveedor_principal"]:
            provs.add(su["proveedor_principal"])
    for a in res["ahorros"]:
        provs |= {a[k] for k in ("proveedor", "proveedor_referencia") if a.get(k)}
    provs = sorted(provs)
    m = {pv: f"P{i + 1:02d}" for i, pv in enumerate(provs)}
    s = json.dumps(res, ensure_ascii=False)
    for pv in sorted(m, key=len, reverse=True):
        s = s.replace(f'"{pv}"', f'"{m[pv]}"')
    r = json.loads(s)
    montos = {"precio_promedio_pagado", "mejor_precio_calificado", "precio_ultimo", "precio_ref_6m_mismo_proveedor", "capital_inmovilizado",
              "costo_mantener_anual", "ahorro_potencial_anual", "min_actual_monto", "impacto_anual_si_se_mantiene", "costo_anual_actual",
              "costo_anual_recomendado", "gasto_anual_estimado", "importe_12m_por_moneda"}
    def limpiar(o):
        if isinstance(o, dict):
            return {k: ("[OCULTO]" if k in montos else limpiar(v)) for k, v in o.items() if k != "descripcion"}
        if isinstance(o, list):
            return [limpiar(v) for v in o]
        return o
    r = limpiar(r)
    for k in ("ahorro_potencial_anual_por_moneda", "ahorro_potencial_anual_por_tipo",
              "capital_liberable_una_vez_por_moneda", "alzas_por_negociar_impacto_anual_por_moneda"):
        r["resumen"][k] = "[OCULTO]"
    r["anonimizado"] = True
    r["avisos"].append("Versión anonimizada: proveedores codificados; sin descripciones, precios ni montos (política de datos).")
    return r


def exportar(res, salida):
    out = Path(salida)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    filas = []
    for x in res["articulos"]:
        c = x.get("calculo", {})
        filas.append({"articulo": x["articulo"], "estatus": x["estatus"], "existencia": x.get("existencia"),
                      "en_transito": x.get("en_transito"), "min_actual": x.get("min_actual"), "max_actual": x.get("max_actual"),
                      "min_recomendado": c.get("punto_reorden_min"), "max_recomendado": c.get("max"),
                      "stock_seguridad": c.get("stock_seguridad"), "cobertura_dias": c.get("cobertura_dias_existencia"),
                      "pedido_sugerido": (x.get("pedido_sugerido") or {}).get("cantidad"),
                      "kraljic": x.get("kraljic"), "alertas": "|".join(x["alertas"])})
    pd.DataFrame(filas).to_csv(out / "minmax_alertas.csv", index=False)
    pd.DataFrame([{k: v for k, v in pv.items() if k != "importe_12m_por_moneda"} for pv in res["proveedores"]]).to_csv(
        out / "proveedores_scorecard.csv", index=False)
    pd.DataFrame(res["ahorros"]).to_csv(out / "ahorros.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description="Agente Comprador de Materias Primas: motor de cálculo")
    ap.add_argument("--datos", required=True)
    ap.add_argument("--salida", default="outputs")
    ap.add_argument("--anonimizar", action="store_true")
    a = ap.parse_args()
    try:
        res = analizar(a.datos)
    except DatosInvalidos as e:
        res = {"status": "DATOS_INVALIDOS", "error": str(e),
               "instruccion": "Corregir la exportación; el agente no debe estimar ni completar datos faltantes."}
        Path(a.salida).mkdir(parents=True, exist_ok=True)
        (Path(a.salida) / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        raise SystemExit(1)
    if a.anonimizar:
        res = anonimizar(res)
    exportar(res, a.salida)
    print(json.dumps(res["resumen"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
