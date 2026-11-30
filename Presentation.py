import json
import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------------------
# CONFIGURACIÓN GENERAL
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Perfil Productivo Regional | ENA",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown("""
<style>
[data-testid="stMain"] {overflow:hidden;}
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], #MainMenu {display:none;}
[data-testid="stMainBlockContainer"] {
    max-width:1600px; padding:3.8rem clamp(1rem,2.5vw,2.5rem) 0;
}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {gap:.7rem;}
.ena-head {
    border-left:4px solid #39694f; border-radius:7px; background:#f1f6f2;
    padding:12px 58px 12px 18px; color:#193e2d;
}
.ena-head .ena-title {font-size:clamp(1.25rem,2vw,1.8rem); line-height:1.2; font-weight:650;}
.ena-head .ena-sub {font-size:.84rem; line-height:1.4; margin-top:4px; color:#476351;}
.ena-kpis {display:grid;grid-template-columns:repeat(auto-fit,minmax(100px,1fr));gap:10px;}
.ena-kpis div {border:1px solid #d7e3d9; border-radius:8px; padding:8px 12px; background:#fafcf9;}
.ena-kpis small,.ena-kpis strong {display:block;line-height:1.3;}
.ena-kpis small {color:#4c6254; font-size:.76rem;}
.ena-kpis strong {color:#193e2d; font-size:1.25rem; font-weight:650; font-variant-numeric:tabular-nums;}
[class*="st-key-panel_"] {border:1px solid #d9e4dc;border-radius:10px;padding:10px 14px;min-width:0;}
.st-key-nav_trigger {position:fixed;top:6.1rem;right:clamp(1.8rem,3.3vw,4rem);width:2.6rem!important;z-index:98;}
.st-key-nav_panel {position:fixed;right:clamp(1.8rem,3.3vw,4rem);top:9rem;width:min(18rem,88vw)!important;
 z-index:99;background:var(--st-background-color,white);padding:.65rem;border:1px solid #b7c9bd;
 border-radius:8px;box-shadow:0 6px 20px #203b291c;max-height:calc(100dvh - 10rem);overflow:auto;}
@media (max-width:740px) {
 .st-key-nav_trigger {top:5.85rem;right:1.45rem;}
 .st-key-nav_panel {top:8.75rem;right:1.45rem;}
 .ena-head {padding:9px 42px 9px 12px;}
 .ena-kpis {grid-template-columns:repeat(3,minmax(0,1fr));gap:5px;}
 .ena-kpis div {padding:4px 7px;}
 .ena-kpis small {font-size:.7rem;} .ena-kpis strong {font-size:1rem;}
 [class*="st-key-panel_"] {padding:6px 9px;}
}
</style>
""", unsafe_allow_html=True)

UNIT = ["ANIO", "CCDD", "NSEGM", "ID_PROD", "UA"]
PRODUCER = ["CCDD", "CCPP", "CCDI", "NSEGM", "ID_PROD"]
BASE_FIELDS = [
    "ANIO", "CCDD", "CCPP", "CCDI", "NSEGM", "ID_PROD", "UA",
    "NOMBREDD", "NOMBREPV", "P204_COD", "P204_NOM", "P219_EQUIV_KG",
    "LATITUD", "LONGITUD", "P206_INI_ANIO", "P206_INI_MES",
]
OPTIONAL_CANDIDATES = {
    "superficie": [
        "SUPERFICIE_AGRICOLA", "SUP_AGRICOLA", "P_SUP_AGRICOLA",
        "SUPERFICIE_HA", "AREA_HA", "HECTAREAS",
    ],
    "superficie_cosechada": [
        "SUPERFICIE_COSECHADA", "SUP_COSECHADA", "AREA_COSECHADA",
    ],
}

def find_data_dir():
    here = Path(__file__).resolve().parent
    candidates = [
        here / "data",
        here.parent / "data",
        Path.cwd().resolve() / "data",
    ]
    for candidate in candidates:
        if (candidate / "interim" / "03_CAP200AB.parquet").exists():
            return candidate

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA = BASE_DIR / "data"
COVER_PATH = DATA / "interim" / "01_CARATULA.parquet"
CROPS_PATH = DATA / "interim" / "03_CAP200AB.parquet"
GEO_PATH = DATA / "raw" / "LIM_PROVINCIAL_PERU_MIN.json"


def normalize_text(series):
    return (
        series.astype("string")
        .str.replace("Ã‘", "Ñ", regex=False)
        .str.replace("Ã±", "ñ", regex=False)
        .str.strip()
    )


def normalize_department(series):
    result = normalize_text(series).str.title()
    return result.replace({
        "Junin": "Junín",
        "San Martin": "San Martín",
        "Ancash": "Áncash",
        "Huanuco": "Huánuco",
        "Apurimac": "Apurímac",
    })


def code_part(series, width=2):
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.astype("Int64").astype("string").str.zfill(width)


@st.cache_data(show_spinner="Cargando información de la ENA...")
def load_data():
    if not CROPS_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {CROPS_PATH}\n"
            "Verifica que la carpeta data/raw esté junto al proyecto."
        )
    try:
        import pyarrow.parquet as pq
        available = set(pq.read_schema(CROPS_PATH).names)
    except Exception:
        available = set(pd.read_parquet(CROPS_PATH).columns)

    selected = [c for c in BASE_FIELDS if c in available]
    for candidates in OPTIONAL_CANDIDATES.values():
        selected.extend(c for c in candidates if c in available)
    selected = list(dict.fromkeys(selected))

    crops = pd.read_parquet(CROPS_PATH, columns=selected)
    geo_warning = None
    coordinates = ["LATITUD", "LONGITUD"]
    missing_coordinates = [col for col in coordinates if col not in crops.columns]

    if missing_coordinates:
        try:
            cover = pd.read_parquet(COVER_PATH, columns=UNIT + missing_coordinates)
            crops = crops.merge(
                cover.dropna(subset=UNIT),
                on=UNIT,
                how="left",
                validate="many_to_one",
            )
        except FileNotFoundError:
            geo_warning = "No se encontró 01_CARATULA.parquet para ubicar los puntos."
        except pd.errors.MergeError as error:
            geo_warning = f"No se pudieron unir las coordenadas: {error}"
        except (OSError, ValueError, KeyError) as error:
            geo_warning = f"No se pudieron cargar las coordenadas: {error}"

    required = ["ANIO", "NOMBREDD", "P204_NOM"]
    missing = [c for c in required if c not in crops.columns]
    if missing:
        raise ValueError(f"Faltan columnas necesarias en 03_CAP200AB.parquet: {missing}")

    crops["Departamento"] = normalize_department(crops["NOMBREDD"])
    if "NOMBREPV" in crops.columns:
        province = normalize_text(crops["NOMBREPV"]).str.title()
        crops["Provincia"] = province
    else:
        crops["Provincia"] = "Sin provincia"

    crops["Cultivo"] = normalize_text(crops["P204_NOM"]).str.capitalize()
    crops["kg"] = pd.to_numeric(
        crops["P219_EQUIV_KG"], errors="coerce"
    ) if "P219_EQUIV_KG" in crops.columns else float("nan")

    if "CCDD" in crops.columns and "CCPP" in crops.columns:
        crops["ubigeo"] = code_part(crops["CCDD"]) + code_part(crops["CCPP"])
    else:
        crops["ubigeo"] = pd.NA

    crops["ANIO"] = pd.to_numeric(crops["ANIO"], errors="coerce")
    for col in ["LATITUD", "LONGITUD"]:
        if col in crops.columns:
            crops[col] = pd.to_numeric(crops[col], errors="coerce")

    return crops, geo_warning


@st.cache_data
def load_geojson():
    if not GEO_PATH.exists():
        return None
    with open(GEO_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def unique_values(frame, column):
    if column not in frame.columns:
        return []
    return sorted(frame[column].dropna().unique().tolist(), key=lambda x: str(x))


def apply_multiselect(frame, column, label):
    options = unique_values(frame, column)
    selected = st.sidebar.multiselect(
        label,
        options,
        default=[],
        placeholder="Todos",
        key=f"filter_{column}",
    )
    if selected:
        return frame[frame[column].isin(selected)]
    return frame


def safe_count_distinct(frame, columns):
    cols = [c for c in columns if c in frame.columns]
    if not cols:
        return None
    return len(frame[cols].dropna().drop_duplicates())


def format_number(value, decimals=0):
    if pd.isna(value):
        return "Sin datos"
    return f"{value:,.{decimals}f}"


def empty_chart(message):
    fig = go.Figure()
    fig.add_annotation(
        text=message, x=0.5, y=0.5, xref="paper", yref="paper",
        showarrow=False, font=dict(size=14, color="#60756a")
    )
    fig.update_layout(
        height=330, margin=dict(l=10, r=10, t=25, b=10),
        xaxis=dict(visible=False), yaxis=dict(visible=False)
    )
    return fig


def monthly_harvest_chart(frame, selected_crops):
    date_fields = ["P206_INI_ANIO", "P206_INI_MES"]
    if not all(field in frame for field in date_fields):
        return empty_chart("Falta la fecha de inicio de cosecha.")

    month = pd.to_numeric(frame["P206_INI_MES"], errors="coerce")
    year = pd.to_numeric(frame["P206_INI_ANIO"], errors="coerce")
    valid = frame["ANIO"].eq(2025) & year.eq(2025) & month.isin(range(1, 13))
    harvest = frame.loc[valid, ["Cultivo"]].assign(Mes=month[valid]).dropna()
    if harvest.empty:
        return empty_chart("Sin inicios de cosecha en 2025 para esta selección.")

    # Sin selección expresa, comparar los tres cultivos con más registros del año.
    crops = selected_crops or harvest["Cultivo"].value_counts().head(3).index.tolist()
    counts = harvest.groupby(["Mes", "Cultivo"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=range(1, 13), columns=crops, fill_value=0)
    months = ["Ene", "Feb", "Mar", "Abr", "May", "Jun",
              "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
    fig = px.line(counts, x=months, y=crops, markers=True,
                  color_discrete_sequence=["#22734e", "#825069", "#89702c", "#476773", "#655284"],
                  labels={"x": "", "value": "Registros", "Cultivo": ""})
    fig.update_traces(hovertemplate="%{x} · %{y:,d} registros<extra>%{fullData.name}</extra>")
    fig.update_layout(margin=dict(l=5, r=12, t=8, b=5), yaxis_rangemode="tozero",
                      xaxis=dict(type="category", tickmode="array", tickvals=months),
                      legend=dict(title_text="", orientation="h", y=-0.19))
    return fig


def create_province_map(frame, show_points=True):
    geo = load_geojson()
    if not geo or frame.empty or "ubigeo" not in frame.columns:
        return empty_chart("No hay información geográfica disponible.")

    territory = (
        frame.dropna(subset=["ubigeo"])
        .groupby(["ubigeo", "Provincia"], as_index=False)
        .size()
        .rename(columns={"size": "Registros"})
    )
    if territory.empty:
        return empty_chart("No hay provincias para representar.")

    ids = set(territory["ubigeo"].astype(str))
    features = [
        feature for feature in geo.get("features", [])
        if str(feature.get("properties", {}).get("IDPROV", "")) in ids
    ]
    if not features:
        return empty_chart(
            "No se encontraron coincidencias entre los códigos provinciales "
            "y el archivo LIM_PROVINCIAL_PERU_MIN.json."
        )

    geo_filtered = {"type": "FeatureCollection", "features": features}

    # Centro aproximado calculado a partir de las geometrías seleccionadas.
    vertices = []
    for feature in features:
        geometry = feature.get("geometry") or {}
        coordinates = geometry.get("coordinates", [])
        polygons = [coordinates] if geometry.get("type") == "Polygon" else coordinates
        for polygon in polygons:
            if polygon and polygon[0]:
                vertices.extend(polygon[0])

    if vertices:
        longitudes = [point[0] for point in vertices]
        latitudes = [point[1] for point in vertices]
        center = {
            "lon": (min(longitudes) + max(longitudes)) / 2,
            "lat": (min(latitudes) + max(latitudes)) / 2,
        }
        span = max(
            max(longitudes) - min(longitudes),
            1.5 * (max(latitudes) - min(latitudes)),
            0.1,
        )
        zoom = max(1, min(7, math.log2(280 / span)))
    else:
        center, zoom = {"lon": -75, "lat": -9}, 3

    try:
        fig = px.choropleth_map(
            territory,
            geojson=geo_filtered,
            locations="ubigeo",
            featureidkey="properties.IDPROV",
            color="Registros",
            color_continuous_scale=["#e7f1e9", "#70ad83", "#145c3b"],
            hover_name="Provincia",
            hover_data={"ubigeo": False, "Registros": True},
            map_style="white-bg",
            center=center,
            zoom=zoom,
            opacity=0.78,
        )
    except AttributeError:
        fig = px.choropleth_mapbox(
            territory,
            geojson=geo_filtered,
            locations="ubigeo",
            featureidkey="properties.IDPROV",
            color="Registros",
            color_continuous_scale=["#e7f1e9", "#70ad83", "#145c3b"],
            hover_name="Provincia",
            mapbox_style="white-bg",
            center=center,
            zoom=zoom,
            opacity=0.78,
        )

    fig.update_traces(marker_line_width=0.7, marker_line_color="#ffffff")

    if (
        show_points
        and {"LATITUD", "LONGITUD"}.issubset(frame.columns)
    ):
        located = frame.dropna(subset=["LATITUD", "LONGITUD"])
        if not located.empty:
            points = (
                located.groupby(["LATITUD", "LONGITUD"])
                .size().reset_index(name="Registros")
            )
            fig.add_trace(
                go.Scattermap(
                    lat=points["LATITUD"],
                    lon=points["LONGITUD"],
                    mode="markers",
                    marker=dict(size=4, color="#224f42", opacity=0.55),
                    text=points["Registros"],
                    hovertemplate="Registros en la ubicación: %{text}<extra></extra>",
                    showlegend=False,
                )
            )

    fig.update_layout(
        height=440,
        margin=dict(l=0, r=0, t=5, b=0),
        coloraxis_colorbar=dict(title="Registros", thickness=8, len=0.75),
        legend_title_text="",
    )
    return fig


try:
    data, geo_warning = load_data()
except Exception as error:
    st.error(f"No se pudieron cargar los datos: {error}")
    st.stop()

if data.empty:
    st.warning("El archivo Parquet no contiene registros.")
    st.stop()

PAGES = ["Distribución territorial", "Cultivos y evolución",
         "Resumen estadístico", "Registros filtrados"]
if st.session_state.get("page") not in PAGES:
    st.session_state.page = PAGES[0]
    st.session_state.menu_open = False

def open_page(name):
    st.session_state.page = name
    st.session_state.menu_open = False

def toggle_menu():
    st.session_state.menu_open = not st.session_state.menu_open

page = st.session_state.page
with st.container(key="nav_trigger"):
    st.button("⋮", help="Abrir o cerrar el menú de láminas", on_click=toggle_menu)
if st.session_state.menu_open:
    with st.container(key="nav_panel"):
        for name in PAGES:
            st.button(name, key="ir_" + name, on_click=open_page, args=(name,),
                      type="primary" if name == page else "secondary", width="stretch")

st.markdown(f'<div class="ena-head"><div class="ena-title">{page}</div>'
            '<div class="ena-sub">Perfil productivo regional · ENA 2025 · Muestra sin expansión</div></div>',
            unsafe_allow_html=True)

st.sidebar.title("Filtros")


years = sorted(data["ANIO"].dropna().unique().tolist())
if years:
    year_options = st.sidebar.multiselect(
        "Año", years, default=[], placeholder="Todos", key="filter_year"
    )
else:
    year_options = []

filtered = data
if year_options:
    filtered = filtered[filtered["ANIO"].isin(year_options)]

filtered = apply_multiselect(filtered, "Departamento", "Departamento")
filtered = apply_multiselect(filtered, "Provincia", "Provincia")
filtered = apply_multiselect(filtered, "Cultivo", "Cultivo")

search_text = st.sidebar.text_input(
    "Buscar cultivo o provincia", placeholder="Ej. papa, cacao, Huancayo..."
).strip()
if search_text:
    mask = (
        filtered["Cultivo"].str.contains(search_text, case=False, na=False, regex=False)
        | filtered["Provincia"].str.contains(search_text, case=False, na=False, regex=False)
    )
    filtered = filtered[mask]

show_points = st.sidebar.checkbox("Mostrar ubicaciones registradas", value=True)
st.sidebar.divider()
st.sidebar.caption(f"Registros después de los filtros: {len(filtered):,}")

if filtered.empty:
    st.warning("No existen registros para los filtros seleccionados.")
    st.stop()

# Medir el espacio real, también cuando el usuario cambia el ancho de la barra lateral.
measure = st.components.v2.component("ena_viewport", js="""
export default function({setStateValue}) {
    const main = document.querySelector('[data-testid="stMainBlockContainer"]');
    let previous = "", timer;
    function update() {
        clearTimeout(timer);
        timer = setTimeout(() => {
            const css = getComputedStyle(main);
            const w = Math.floor(main.clientWidth - parseFloat(css.paddingLeft) - parseFloat(css.paddingRight));
            const size = [w, window.innerHeight];
            if (previous !== size.join()) { previous = size.join(); setStateValue("size", size); }
        }, 120);
    }
    const observer = new ResizeObserver(update);
    observer.observe(main); window.addEventListener("resize", update); update();
    return () => {observer.disconnect(); window.removeEventListener("resize", update); clearTimeout(timer);};
}
""")
viewport = measure(key="viewport", on_size_change=lambda: None, default={"size": [1024, 700]})
width, height = viewport.size
compact = width < 710 or height < 560

def metrics(items):
    cards = "".join(f"<div><small>{label}</small><strong>{value}</strong></div>"
                    for label, value in items)
    st.markdown(f'<div class="ena-kpis">{cards}</div>', unsafe_allow_html=True)
    st.space("small")

def chart_panels(titles):
    # En una ventana estrecha se elige el gráfico sin apilarlo debajo de otro.
    if compact:
        active = st.selectbox("Gráfico", titles, label_visibility="collapsed", key="chart_" + page)
        return [(active, st.container(key="panel_compact"))]
    columns = st.columns(len(titles), gap="medium")
    return [(title, column.container(key=f"panel_{i}"))
            for i, (title, column) in enumerate(zip(titles, columns))]

reserve = (390 if compact else 330) if page == PAGES[0] else (300 if compact else 235)
if page == PAGES[1]:
    reserve += 64  # Espacio para la leyenda y la nota del gráfico mensual.
plot_height = max(125, min(660, height - reserve))

def chart(fig, key):
    fig.update_layout(height=plot_height, autosize=True)
    st.plotly_chart(fig, key=key, width="stretch", config={"scrollZoom": False})

if page == PAGES[0]:
    n_producers = safe_count_distinct(filtered, PRODUCER)
    n_crops = (
        filtered["P204_COD"].nunique()
        if "P204_COD" in filtered.columns
        else filtered["Cultivo"].nunique()
    )
    n_departments = filtered["Departamento"].nunique()
    n_provinces = filtered["Provincia"].nunique()
    metrics([("Registros de cultivo", format_number(len(filtered))),
             ("Productores", format_number(n_producers)), ("Cultivos", format_number(n_crops)),
             ("Departamentos", format_number(n_departments)), ("Provincias", format_number(n_provinces))])
    for title, panel in chart_panels(["Mapa provincial", "Registros por provincia"]):
        with panel:
            if not compact:
                st.markdown(f"**{title}**")
            if title == "Mapa provincial":
                if show_points and geo_warning:
                    st.caption(geo_warning)
                elif show_points and not filtered[["LATITUD", "LONGITUD"]].notna().all(axis=1).any():
                    st.caption("Sin coordenadas completas en esta selección.")
                chart(create_province_map(filtered, show_points), "map")
            else:
                province_count = (
                    filtered.groupby("Provincia")
                    .size()
                    .reset_index(name="Registros")
                    .sort_values("Registros", ascending=False)
                    .head(15)
                    .sort_values("Registros", ascending=True)
                )
                if not province_count.empty:
                    fig_bar = px.bar(
                        province_count,
                        x="Registros",
                        y="Provincia",
                        orientation="h",
                        text="Registros",
                        labels={"Registros": "Cantidad de registros", "Provincia": ""},
                        color="Registros",
                        color_continuous_scale=["#b9ddc5", "#16804a"],
                    )
                    fig_bar.update_traces(textposition="outside", cliponaxis=False)
                    fig_bar.update_layout(
                        height=390,
                        margin=dict(l=5, r=35, t=10, b=5),
                        coloraxis_showscale=False,
                    )
                    chart(fig_bar, "province")
                else:
                    st.info("No hay provincias para comparar.")

elif page == PAGES[1]:
    for title, panel in chart_panels(["Participación de los cultivos", "Inicio de cosecha por mes · 2025"]):
        with panel:
            if not compact:
                st.markdown(f"**{title}**")
            if title == "Participación de los cultivos":
                crop_share = (
                    filtered.groupby("Cultivo")
                    .size()
                    .reset_index(name="Registros")
                    .sort_values("Registros", ascending=False)
                )
                if not crop_share.empty:
                    # Limitar a los 15 principales para mantener legible el Treemap.
                    top = crop_share.head(15).copy()
                    if len(crop_share) > 15:
                        others = crop_share.iloc[15:]["Registros"].sum()
                        top = pd.concat(
                            [top, pd.DataFrame([{"Cultivo": "Otros", "Registros": others}])],
                            ignore_index=True,
                        )
                    fig_tree = px.treemap(
                        top,
                        path=["Cultivo"],
                        values="Registros",
                        color="Registros",
                        color_continuous_scale=["#d9eee0", "#4d9a69", "#145c3b"],
                    )
                    fig_tree.update_traces(
                        textinfo="label+value+percent root",
                        hovertemplate="<b>%{label}</b><br>Registros: %{value:,}"
                                      "<br>Participación: %{percentRoot:.1%}<extra></extra>",
                    )
                    fig_tree.update_layout(height=390, margin=dict(l=5, r=5, t=10, b=5))
                    chart(fig_tree, "tree")
                else:
                    st.info("No hay cultivos para mostrar.")
            else:
                selected_crops = st.session_state.get("filter_Cultivo", [])
                chart(monthly_harvest_chart(filtered, selected_crops), "trend")
                if not selected_crops:
                    st.caption("Hasta tres cultivos con más inicios de cosecha en la selección.")
elif page == PAGES[2]:
    st.caption(
        "La equivalencia en kg corresponde a P219_EQUIV_KG. "
        "La suma de esta variable no debe interpretarse automáticamente como "
        "producción total."
    )

    group_options = ["Cultivo", "Departamento", "Provincia"]
    group_by = st.sidebar.selectbox(
        "Agrupar resultados por",
        group_options,
        index=0,
        key="table_group",
    )

    summary = (
        filtered.groupby(group_by, dropna=False)
        .agg(
            Registros=("Cultivo", "size"),
            Cultivos_distintos=("Cultivo", "nunique"),
            Equivalencia_valida=("kg", "count"),
            Suma_kg=("kg", "sum"),
            Media_kg=("kg", "mean"),
            Mediana_kg=("kg", "median"),
            Minimo_kg=("kg", "min"),
            Maximo_kg=("kg", "max"),
            Desviacion_kg=("kg", "std"),
        )
        .reset_index()
    )

    sort_options = [
        "Registros", "Suma_kg", "Media_kg", "Mediana_kg", "Maximo_kg"
    ]
    sort_by = st.sidebar.selectbox("Ordenar tabla por", sort_options, index=0)
    ascending = st.sidebar.checkbox("Orden ascendente", value=False)
    summary = summary.sort_values(sort_by, ascending=ascending, na_position="last")

    st.dataframe(
        summary.round(2),
        width="stretch",
        hide_index=True,
        height=max(90, min(800, height - 325)),
    )

    csv = summary.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ Descargar resumen en CSV",
        data=csv,
        file_name="perfil_productivo_regional_ENA.csv",
        mime="text/csv",
    )
else:
    columns_to_show = [
        c for c in [
            "ANIO", "Departamento", "Provincia", "Cultivo",
            "P204_COD", "P219_EQUIV_KG", "LATITUD", "LONGITUD",
        ] if c in filtered.columns
    ]
    st.dataframe(
        filtered[columns_to_show],
        width="stretch",
        hide_index=True,
        height=max(90, min(800, height - 210)),
    )
