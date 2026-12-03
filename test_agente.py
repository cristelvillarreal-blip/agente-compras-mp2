import json
import math
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from statistics import NormalDist

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
import comprador_mp as cm  # noqa: E402
import verificar_informe as vi  # noqa: E402

DEMO = RAIZ / "data" / "escenario_ficticio"


class TestMotor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = cm.analizar(DEMO)
        cls.art = {a["articulo"]: a for a in cls.r["articulos"]}

    def test_marca_escenario_ficticio(self):
        self.assertEqual(self.r["tipo_datos"], "DEMO_SINTETICO")
        self.assertIn("ESCENARIO FICTICIO", self.r["avisos"][0])

    def test_min_max_recalculado_independiente(self):
        """Recalcula MP-01 desde los CSV, sin usar funciones del motor."""
        c = pd.read_csv(DEMO / "consumo.csv", parse_dates=["fecha"])
        c = c[c.articulo == "MP-01"]
        w = c.set_index("fecha").cantidad.resample("W-SUN").sum()
        w = w[w.index <= pd.Timestamp("2026-11-29")].iloc[1:]  # sin semana parcial inicial
        rec = pd.read_csv(DEMO / "recepciones.csv", parse_dates=["fecha_pedido", "fecha_recepcion"])
        rec = rec[rec.articulo == "MP-01"]
        lt = (rec.fecha_recepcion - rec.fecha_pedido).dt.days
        base, reciente = w.iloc[-26:-4], w.iloc[-4:]
        alza = reciente.mean() / base.mean() - 1 >= 0.20
        d = reciente.mean() if alza else w.iloc[-13:].mean()
        sd = w.iloc[-26:].std(ddof=1)
        art = pd.read_csv(DEMO / "articulos.csv").set_index("articulo").loc["MP-01"]
        z = NormalDist().inv_cdf(art.nivel_servicio)
        L, sdL = lt.mean() / 7, lt.std(ddof=1) / 7
        ss = z * math.sqrt(L * sd ** 2 + d ** 2 * sdL ** 2)
        calc = self.art["MP-01"]["calculo"]
        self.assertAlmostEqual(calc["stock_seguridad"], ss, delta=0.01)
        self.assertAlmostEqual(calc["punto_reorden_min"], d * L + ss, delta=0.01)
        eoq = math.sqrt(2 * d * 52 * art.costo_pedido / (art.tasa_mantener_anual * art.costo_unitario))
        self.assertAlmostEqual(calc["lote"], math.ceil(eoq / art.multiplo_pedido) * art.multiplo_pedido, delta=1e-6)
        self.assertAlmostEqual(calc["max"], calc["punto_reorden_min"] + calc["lote"], delta=0.02)

    def test_pedido_sugerido_llena_hasta_max_en_multiplos(self):
        a = self.art["MP-01"]
        falta = a["calculo"]["max"] - a["calculo"]["posicion_inventario"]
        q = a["pedido_sugerido"]["cantidad"]
        self.assertEqual(q % 30, 0)
        self.assertGreaterEqual(q, falta)
        self.assertLess(q - falta, 30)

    def test_alertas_sembradas(self):
        self.assertIn("CRITICA_RIESGO_DE_FALTANTE", self.art["MP-01"]["alertas"])
        self.assertIn("DEMANDA_AL_ALZA", self.art["MP-01"]["alertas"])
        self.assertIn("MIN_ERP_POR_DEBAJO_DEL_RECOMENDADO", self.art["MP-01"]["alertas"])
        self.assertIn("FUENTE_UNICA_UTILIZABLE", self.art["MP-02"]["alertas"])
        self.assertIn("DEMANDA_AL_ALZA_ESTACIONAL_PROBABLE", self.art["MP-03"]["alertas"])
        self.assertIn("EXCESO_DE_INVENTARIO", self.art["MP-05"]["alertas"])
        self.assertIn("ALZA_DE_PRECIO", self.art["MP-06"]["alertas"])
        self.assertIn("MIN_ERP_POR_ENCIMA_DEL_RECOMENDADO", self.art["MP-08"]["alertas"])

    def test_resumen_lista_todos_los_pedidos(self):
        """Encontrado por el propio agente en Console: el resumen omitía los pedidos críticos."""
        self.assertEqual(set(self.r["resumen"]["con_pedido_sugerido"]),
                         {a for a, x in self.art.items() if "pedido_sugerido" in x})
        self.assertIn("MP-01", self.r["resumen"]["con_pedido_sugerido"])

    def test_resumen_de_ahorros_dice_que_incluye(self):
        """Encontrado en el caso 3: el agente atribuía al total el capital inmovilizado y las alzas."""
        res = self.r["resumen"]
        por_tipo = res["ahorro_potencial_anual_por_tipo"]["MXN"]
        self.assertEqual(set(por_tipo), set(res["ahorro_potencial_anual_incluye"]))
        self.assertAlmostEqual(sum(por_tipo.values()), res["ahorro_potencial_anual_por_moneda"]["MXN"], delta=0.05)
        capital = sum(a["capital_inmovilizado"] for a in self.r["ahorros"] if a["tipo"] in ("EXCESO_INVENTARIO", "MINIMO_INFLADO"))
        self.assertAlmostEqual(res["capital_liberable_una_vez_por_moneda"]["MXN"], capital, delta=0.05)

    def test_capacidad_deja_dato_explicito(self):
        c = self.art["MP-03"]
        self.assertEqual(c["pedido_sugerido"]["posicion_despues_del_pedido"], c["calculo"]["max"])
        self.assertAlmostEqual(c["lote_efectivo_por_capacidad"], c["calculo"]["max"] - c["calculo"]["punto_reorden_min"], delta=0.01)

    def test_control_sin_alertas(self):
        """El pigmento está estable y bien surtido: el agente no debe inventar problemas."""
        self.assertEqual(self.art["MP-07"]["alertas"], [])
        self.assertIn("MP-07", self.r["resumen"]["sin_alertas"])

    def test_otif_bajo_no_es_clase_a(self):
        for p in self.r["proveedores"]:
            if p["otif_pct"] is not None and p["otif_pct"] < 85:
                self.assertNotEqual(p["clase"], "A_CONFIABLE", p["proveedor"])

    def test_no_inventa_con_historia_corta(self):
        a = self.art["MP-09"]
        self.assertEqual(a["estatus"], "DATOS_INSUFICIENTES")
        self.assertNotIn("calculo", a)
        self.assertNotIn("pedido_sugerido", a)

    def test_detector_de_alza(self):
        rng = np.random.default_rng(1)
        idx = pd.date_range("2025-01-05", periods=40, freq="W-SUN")
        plano = pd.Series(rng.normal(100, 5, 40), index=idx)
        self.assertFalse(cm.detectar_alza(plano)["alza"])
        escalon = plano.copy()
        escalon.iloc[-4:] *= 1.5
        self.assertTrue(cm.detectar_alza(escalon)["alza"])
        ruido = plano.copy()
        ruido.iloc[-1] *= 1.9  # un solo pico no es tendencia si no supera el 20% en promedio
        self.assertFalse(cm.detectar_alza(ruido)["alza"])

    def test_otif_independiente(self):
        rec = pd.read_csv(DEMO / "recepciones.csv", parse_dates=["fecha_prometida", "fecha_recepcion"])
        g = rec[(rec.proveedor == "TARIMAS-ZETA") & (rec.fecha_recepcion > pd.Timestamp("2026-11-29") - pd.Timedelta(days=364))]
        otif = ((g.fecha_recepcion <= g.fecha_prometida) & (g.cantidad_recibida >= 0.98 * g.cantidad_pedida)).mean()
        prov = next(p for p in self.r["proveedores"] if p["proveedor"] == "TARIMAS-ZETA")
        self.assertAlmostEqual(prov["otif_pct"], otif * 100, delta=0.05)

    def test_ahorro_solo_con_proveedor_calificado(self):
        refs = {a.get("proveedor_referencia") for a in self.r["ahorros"] if a["tipo"] == "PRECIO_ENTRE_PROVEEDORES"}
        self.assertNotIn("TARIMAS-ZETA", refs)  # el más barato de tarimas, pero con OTIF y rechazo malos
        self.assertTrue(all(a["naturaleza"] == "ESTIMACION" for a in self.r["ahorros"]))

    def test_anonimizado_sin_nombres_ni_montos(self):
        s = json.dumps(cm.anonimizar(self.r), ensure_ascii=False)
        for nombre in ("ARENAS-ALFA", "TARIMAS-ZETA", "QUIMICOS-KAPPA", "Arena silica", "precio_promedio_pagado\": 4"):
            self.assertNotIn(nombre, s)
        self.assertIn("[OCULTO]", s)

    def test_rechaza_consumo_negativo(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            for f in DEMO.glob("*.csv"):
                shutil.copy(f, tmp / f.name)
            c = pd.read_csv(tmp / "consumo.csv")
            c.loc[0, "cantidad"] = -5
            c.to_csv(tmp / "consumo.csv", index=False)
            with self.assertRaises(cm.DatosInvalidos):
                cm.analizar(tmp)
        finally:
            shutil.rmtree(tmp)

    def test_redondeo_de_lote(self):
        self.assertEqual(cm.redondear_lote(12, 20, 10), 20)
        self.assertEqual(cm.redondear_lote(41, 20, 10), 50)
        self.assertEqual(cm.redondear_lote(40, None, 10), 40)


class TestVerificador(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = cm.analizar(DEMO)
        f = RAIZ / "AGENT_INSTRUCTIONS.md"
        texto = f.read_text(encoding="utf-8") if f.exists() else ""
        cls.ejemplos = re.findall(r"<example>(.*?)</example>", texto, re.S)

    def test_ejemplos_del_prompt_tienen_respaldo(self):
        """Los ejemplos del prompt maestro no pueden traer cifras que el motor no produce."""
        if not self.ejemplos:
            self.skipTest("El prompt maestro vive en la configuración del agente, no en el repositorio")
        self.assertEqual(len(self.ejemplos), 3)
        for ej in self.ejemplos:
            ej = re.sub(r"<caso>.*?</caso>", "", ej, flags=re.S)
            malas = [f for f in vi.verificar(ej, self.r) if f["respaldo"] != "OK"]
            self.assertEqual(malas, [], ej[:60])

    def test_cifras_negativas(self):
        """Encontrado por el propio agente en Console: -2.8 se marcaba sin respaldo."""
        malas = {f["cifra"] for f in vi.verificar("La comparación anual dio -2.8% y z de -1.39.", self.r)
                 if f["respaldo"] != "OK"}
        self.assertEqual(malas, set())
        malas = {f["cifra"] for f in vi.verificar("Bajó -24.8%.", self.r) if f["respaldo"] != "OK"}
        self.assertIn("-24.8%", malas)  # el JSON trae +24.8, no -24.8

    def test_detecta_cifra_inventada_y_porcentaje_calculado(self):
        texto = "El mínimo recalculado es 610 t y quedó 31% abajo del ERP; la arena subió 24.8%."
        malas = {f["cifra"] for f in vi.verificar(texto, self.r) if f["respaldo"] != "OK"}
        self.assertIn("610", malas)
        self.assertIn("31%", malas)
        self.assertNotIn("24.8%", malas)


if __name__ == "__main__":
    unittest.main()
