import glob
import joblib
import pandas as pd
import streamlit as st

from comun import FEATURES, NIVELES, TIPOS, tipo_deporte

st.set_page_config(page_title="Participación Deportiva • datos.gob.mx", page_icon="🏅", layout="wide")


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_deporte.pkl")


@st.cache_data
def cargar_dataset():
    # Opcional: solo para la gráfica comparativa. Si no existe el CSV, la app sigue funcionando.
    archivos = sorted(glob.glob("*equipos_part_act_dep*.csv"))
    df = pd.concat([pd.read_csv(a, encoding="utf-8-sig") for a in archivos], ignore_index=True)
    return df[df["participantes"] > 0].sort_values("participantes", ascending=False)


modelo = cargar_modelo()

st.title("🏅 Participación en Actividades Deportivas 2025")
st.caption("Categoría: Deporte • Fuente: datos.gob.mx • ML (Random Forest) + Groq API")

# ---------- Sidebar ----------
st.sidebar.header("🎛️ Datos de la disciplina")
tipo_lbl = st.sidebar.selectbox("Tipo de deporte", list(TIPOS.values()), index=1)
tipo = [k for k, v in TIPOS.items() if v == tipo_lbl][0]
hombres = st.sidebar.slider("Participantes hombres", 0, 900, 200, 5)
mujeres = st.sidebar.slider("Participantes mujeres", 0, 900, 100, 5)
equipos = st.sidebar.slider("Equipos registrados", 0, 6, 0)

total = hombres + mujeres
pct_mujeres = (mujeres / total) if total > 0 else 0.0

# ---------- Métricas ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total participantes", f"{total}")
c2.metric("Mujeres", f"{pct_mujeres * 100:.1f} %")
c3.metric("Equipos", f"{equipos}")
c4.metric("Tipo", tipo_lbl)

# ---------- Predicción ----------
entrada = pd.DataFrame([[hombres, mujeres, equipos, tipo, pct_mujeres]], columns=FEATURES)
nivel = int(modelo.predict(entrada)[0])
probas = modelo.predict_proba(entrada)[0]
prob_nivel = float(probas[list(modelo.classes_).index(nivel)])

st.divider()
st.subheader("🔍 Predicción del modelo ML")
if nivel == 0:
    st.warning(f"📉 {NIVELES[0]} — Probabilidad: {prob_nivel * 100:.1f}%")
elif nivel == 1:
    st.info(f"📊 {NIVELES[1]} — Probabilidad: {prob_nivel * 100:.1f}%")
else:
    st.success(f"📈 {NIVELES[2]} — Probabilidad: {prob_nivel * 100:.1f}%")

g1, g2 = st.columns(2)
with g1:
    st.markdown("**Probabilidad por nivel**")
    st.bar_chart(pd.DataFrame({"Probabilidad": probas}, index=[NIVELES[int(c)] for c in modelo.classes_]))
with g2:
    st.markdown("**Hombres vs. mujeres (entrada actual)**")
    st.bar_chart(pd.DataFrame({"Participantes": [hombres, mujeres]}, index=["Hombres", "Mujeres"]))

try:
    df_ds = cargar_dataset()
    with st.expander("📚 Referencia: participantes por disciplina (dataset oficial)"):
        st.bar_chart(df_ds.set_index("disciplina")[["hombres", "mujeres"]])
except Exception:
    pass

# ---------- Groq ----------
st.divider()
st.subheader("🤖 Propuesta estratégica y de impacto social (Groq)")

SYSTEM_PROMPT = (
    "Eres un consultor experto en política pública deportiva y desarrollo social en México. "
    "Respondes en español, con propuestas realistas, concretas y con enfoque de equidad de género."
)


def construir_prompt():
    brecha = abs(hombres - mujeres)
    return (
        f"Disciplina tipo {tipo_lbl}. Hombres: {hombres}, mujeres: {mujeres} ({pct_mujeres * 100:.1f}% mujeres), "
        f"total {total}, equipos registrados: {equipos}, brecha absoluta de género: {brecha}.\n"
        f"El modelo de ML clasificó la participación como: {NIVELES[nivel]} (prob. {prob_nivel * 100:.1f}%).\n"
        "Genera en Markdown: **Diagnóstico**, **3 Recomendaciones estratégicas** (numeradas), "
        "**Impacto social esperado** e **Indicador de seguimiento**. Máximo 250 palabras."
    )


def generar(api_key):
    from groq import Groq

    client = Groq(api_key=api_key)
    activos = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed"])
    ]
    modelo_groq = next((m for m in activos if "llama" in m.lower()), activos[0])
    r = client.chat.completions.create(
        model=modelo_groq,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": construir_prompt()}],
        temperature=0.4,
    )
    return modelo_groq, r.choices[0].message.content


try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    api_key = None
    st.info("🔑 No se encontró `GROQ_API_KEY` en `st.secrets`. Se muestra solo la predicción de ML.")

if api_key:
    try:
        with st.spinner("Generando propuesta con Groq..."):
            usado, texto = generar(api_key)
        st.caption(f"Modelo Groq utilizado: `{usado}`")
        st.markdown(texto)
    except Exception as e:
        st.warning("⚠️ No se pudo contactar a Groq (clave inválida o límite de peticiones). "
                   "La predicción de ML sigue disponible.")
        st.caption(f"Detalle técnico: {type(e).__name__}")
