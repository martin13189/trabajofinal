"""Funciones compartidas entre entrenar.py y app.py."""

FEATURES = ["hombres", "mujeres", "equipos", "tipo_deporte", "pct_mujeres"]
NIVELES = {0: "Participación Baja", 1: "Participación Media", 2: "Participación Alta"}
TIPOS = {0: "Individual", 1: "Conjunto", 2: "Combate"}

# Umbrales (participantes totales) para construir la variable objetivo
UMBRAL_MEDIA = 150
UMBRAL_ALTA = 500


def tipo_deporte(nombre: str) -> int:
    """0 = individual, 1 = conjunto, 2 = combate (clasificación por palabras clave)."""
    n = str(nombre).lower()
    combate = ["boxeo", "judo", "karate", "lucha", "tae kwon", "taekwon"]
    conjunto = ["basquet", "beisbol", "futbol", "fútbol", "hand ball", "tochito",
                "voleibol", "softbol", "americano"]
    if any(k in n for k in combate):
        return 2
    if any(k in n for k in conjunto):
        return 1
    return 0


def nivel_participacion(total: float) -> int:
    if total >= UMBRAL_ALTA:
        return 2
    if total >= UMBRAL_MEDIA:
        return 1
    return 0
