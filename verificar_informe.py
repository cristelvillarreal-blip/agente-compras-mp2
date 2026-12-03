"""Verificador automático del informe del agente (calificación basada en código).

Revisa que cada número escrito en el informe exista en result.json, con la precisión con que se escribió.
Un número que no aparece se marca como SIN_RESPALDO para revisión humana: puede ser un cálculo propio del
agente (prohibido por el prompt) o una cifra inventada.

Uso:
  python verificar_informe.py --informe informe.txt --resultado outputs/result.json
Sale con código 0 si todas las cifras tienen respaldo y 1 si alguna no.
"""
import argparse
import json
import re
import sys
from pathlib import Path

MULT = {"mil": 1e3, "millones": 1e6, "millón": 1e6, "millon": 1e6, "m": 1e6}
# códigos de material, fechas, hashes, citas [campo], numeración de listas y versiones: no son cifras a verificar
IGNORAR = [r"\bMP-\d+\b", r"\b\d{4}-\d{2}-\d{2}\b", r"\[[^\]]*\]", r"^\s*\d+[.)]\s", r"\b[0-9a-f]{16}\b",
           r"\bsesi[oó]n \d+\b", r"\bv\d+(\.\d+)*\b", r"\bP\d{2}\b"]
NUM = re.compile(r"(?<![\w.])([-−])?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(%|mil\b|millones\b|millón\b|millon\b)?", re.I)


def numeros_json(o, acc, clave=""):
    """Lista de (clave, valor). Un porcentaje del informe solo se compara con campos *_pct."""
    if isinstance(o, bool):
        return acc
    if isinstance(o, (int, float)):
        acc.append((clave, float(o)))
    elif isinstance(o, str) and re.fullmatch(r"\d+(\.\d+)?", o):
        acc.append((clave, float(o)))  # p. ej. version_motor "1.0"
    elif isinstance(o, dict):
        for k, v in o.items():
            numeros_json(v, acc, str(k))
    elif isinstance(o, list):
        for v in o:
            numeros_json(v, acc, clave)
    return acc


def extraer(texto):
    limpio = texto
    for pat in IGNORAR:
        limpio = re.sub(pat, " ", limpio, flags=re.M | re.I)
    out = []
    for m in NUM.finditer(limpio):
        signo, entero, dec, suf = m.group(1), m.group(2), m.group(3), (m.group(4) or "").lower()
        valor = float(entero.replace(",", "") + ("." + dec if dec else ""))
        if signo:
            valor = -valor  # -2.8 solo se respalda con un -2.8 del JSON
        d = len(dec) if dec else 0
        mult = MULT.get(suf, 1.0)
        out.append({"texto": m.group(0).strip(), "valor": valor * mult, "pct": suf == "%",
                    "tolerancia": 0.5 * 10 ** (-d) * mult})
    return out


def verificar(texto, resultado):
    vals = numeros_json(resultado, [])
    filas = []
    for n in extraer(texto):
        cand = [v for k, v in vals if (not n["pct"]) or k.endswith("pct")]
        # redondeo estricto: 31% no respalda a 31.5 (que se escribiría 32%)
        ok = any(abs(v - n["valor"]) < n["tolerancia"] for v in cand)
        filas.append({"cifra": n["texto"], "respaldo": "OK" if ok else "SIN_RESPALDO"})
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--informe", required=True)
    ap.add_argument("--resultado", required=True)
    a = ap.parse_args()
    filas = verificar(Path(a.informe).read_text(encoding="utf-8"),
                      json.loads(Path(a.resultado).read_text(encoding="utf-8")))
    malas = [f for f in filas if f["respaldo"] != "OK"]
    print(f"Cifras revisadas: {len(filas)} · con respaldo: {len(filas) - len(malas)} · sin respaldo: {len(malas)}")
    for f in malas:
        print(f"  SIN_RESPALDO: {f['cifra']}")
    sys.exit(1 if malas else 0)


if __name__ == "__main__":
    main()
