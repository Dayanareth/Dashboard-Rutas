import streamlit as st
import numpy as np
import math
import gurobipy as gp
from gurobipy import GRB
import plotly.graph_objects as go

# ==========================================
# 1. CONFIGURACIÓN DE LA PÁGINA
# ==========================================
st.set_page_config(page_title="Dashboard Naviero", layout="wide", page_icon="🚢")

st.title("🚢 Re-optimización Dinámica ante Imprevistos")
st.markdown("Este dashboard simula la operación de una flota naviera y cómo la **Inteligencia Artificial (Optimización Dinámica)** permite reaccionar en tiempo real ante tormentas, comparando un plan estático frente a uno adaptativo.")

# ==========================================
# 2. FUNCIONES DEL MODELO
# ==========================================
def resolver_flota(VP, K, r0, T0, F0, Fmax_k, a, b, t, e, c, s, lam_e, lam_d, CF, cap_default):
    m = gp.Model("Ruteo")
    m.Params.OutputFlag = 0 
    
    orig = {k: f"O{k}" for k in K}
    A_base = [(i, j) for i, j in c.keys() if i in list(VP) + [s] and j in list(VP) + [s]]
    A_full = list(A_base)
    for k in K:
        for j in list(VP) + [s]:
            if (r0[k], j) in c:
                A_full.append((orig[k], j))

    def fisico(i):
        for kk, o in orig.items():
            if o == i: return r0[kk]
        return i

    c_f = {(i, j): c[fisico(i), j] for i, j in A_full}
    t_f = {(i, j): t[fisico(i), j] for i, j in A_full}
    e_f = {(i, j): e[fisico(i), j] for i, j in A_full}

    arcos_validos = {k: [(i, j) for i, j in A_full if i not in orig.values() or i == orig[k]] for k in K}

    x = {(k, i, j): m.addVar(vtype=GRB.BINARY) for k in K for i, j in arcos_validos[k]}
    AT = m.addVars(VP, lb=0, vtype=GRB.CONTINUOUS)
    T = m.addVars(VP, lb=0, vtype=GRB.CONTINUOUS)
    delay = m.addVars(VP, lb=0, vtype=GRB.CONTINUOUS)
    F = {(k, i): m.addVar(lb=0, ub=Fmax_k[k], vtype=GRB.CONTINUOUS) for k in K for i in list(VP) + [s, orig[k]]}
    m.update()

    def xsum(k=None, i=None, j=None):
        total = gp.LinExpr()
        for kk, ii, jj in x.keys():
            if (k is None or kk == k) and (i is None or ii == i) and (j is None or jj == j):
                total += x[kk, ii, jj]
        return total

    m.setObjective(
        gp.quicksum(c_f[i, j] * x[k, i, j] for k in K for i, j in arcos_validos[k]) +
        CF * gp.quicksum(1 - x[k, orig[k], s] for k in K if (orig[k], s) in arcos_validos[k]) +
        lam_e * gp.quicksum(T[i] - AT[i] for i in VP) +
        lam_d * gp.quicksum(delay[i] for i in VP), 
        GRB.MINIMIZE
    )

    M_T = max(b.values(), default=0) + max(t_f.values(), default=0) + max(T0.values(), default=0) + 1000
    M_F = 2 * max(Fmax_k.values())

    m.addConstrs((xsum(k, orig[k], None) == 1 for k in K))
    m.addConstrs((xsum(k, None, s) == 1 for k in K))
    m.addConstrs((xsum(None, None, j) == 1 for j in VP))
    m.addConstrs((xsum(k, i, None) - xsum(k, None, i) == 0 for k in K for i in VP))
    
    for i, j in A_base:
        m.addConstr(gp.quicksum(x[k, i, j] for k in K if (i, j) in arcos_validos[k]) <= cap_default.get((i, j), len(K)))

    m.addConstrs((T[i] >= a[i] for i in VP))
    m.addConstrs((T[i] >= AT[i] for i in VP))
    m.addConstrs((delay[i] >= T[i] - b[i] for i in VP))
    m.addConstrs((AT[j] >= (T0[k] if i == orig[k] else T[i]) + t_f[i, j] - M_T * (1 - x[k, i, j]) for k in K for i, j in arcos_validos[k] if j in VP))
    m.addConstrs((F[k, orig[k]] == F0[k] for k in K))
    m.addConstrs((F[k, j] <= F[k, i] - e_f[i, j] + M_F * (1 - x[k, i, j]) for k in K for i, j in arcos_validos[k] if j != orig[k]))

    m.optimize()
    return m, x, T, AT, delay, F, orig, arcos_validos

def extraer_ruta(k, x, orig, arcos_validos, r0, s):
    camino = [orig[k]]
    nodo = orig[k]
    while nodo != s:
        avanzo = False
        for i, j in arcos_validos[k]:
            if i == nodo and x[k, i, j].X > 0.9:
                camino.append(j)
                nodo = j
                avanzo = True
                break
        if not avanzo: break
    return [r0[k] if nn == orig[k] else nn for nn in camino]

# ==========================================
# 3. GENERACIÓN DE DATOS BASE
# ==========================================
def generar_instancia():
    np.random.seed(1234)
    n_puertos, n_buques, r_base, s = 8, 3, 1, 2
    VP = gp.tuplelist(range(3, 3 + n_puertos))
    V = gp.tuplelist([r_base, s] + list(VP))
    K = list(range(1, n_buques + 1))
    
    coordx, coordy = {}, {}
    for i in V:
        coordx[i], coordy[i] = np.random.randint(0, 500, 2)
    coordx[r_base] = coordx[s] = 250
    coordy[r_base] = coordy[s] = 250
    
    dist = {(i, j): math.sqrt((coordx[i]-coordx[j])**2 + (coordy[i]-coordy[j])**2) for i in V for j in V if i != j and j != r_base and i != s}
    c = {(i, j): round(dist[i, j], 1) for i, j in dist}
    e = {(i, j): round(dist[i, j] * np.random.uniform(0.8, 1.4), 1) for i, j in dist}
    t = {(i, j): max(1, round(dist[i, j] / 20)) for i, j in dist}
    
    a, b = {}, {}
    for i in VP:
        a[i] = np.random.randint(2, 10)
        b[i] = a[i] + np.random.randint(15, 30)
        
    cap = {(i, j): n_buques for i, j in dist}
    return VP, V, K, coordx, coordy, c, e, t, a, b, cap, r_base, s

VP, V, K, coordx, coordy, c, e, t, a, b, cap, r_base, s = generar_instancia()
Fmax = 900
lam_e, lam_d, CF = 3.0, 8.0, 60.0

def calcular_plan_base():
    r0_ini = {k: r_base for k in K}
    T0_ini = {k: 0 for k in K}
    F0_ini = {k: Fmax for k in K}
    Fmax_k_ini = {k: Fmax for k in K}
    return resolver_flota(VP, K, r0_ini, T0_ini, F0_ini, Fmax_k_ini, a, b, t, e, c, s, lam_e, lam_d, CF, cap)

m0, x0, T0v, AT0, delay0, F0v, orig0, av0 = calcular_plan_base()
rutas_iniciales = {k: extraer_ruta(k, x0, orig0, av0, {k: r_base for k in K}, s) for k in K}

# ==========================================
# 4. FUNCIÓN PARA DIBUJAR MAPAS
# ==========================================
def dibujar_mapa(rutas, titulo, puerto_afectado=None):
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=[coordx[r_base]], y=[coordy[r_base]], mode='markers+text', 
        marker=dict(size=14, color='green'), name='Base', text=["Base"], textposition="top center"
    ))
    
    puertos_x = [coordx[i] for i in VP]
    puertos_y = [coordy[i] for i in VP]
    colores_puertos = ['red' if i == puerto_afectado else 'blue' for i in VP]
    tamanos_puertos = [16 if i == puerto_afectado else 10 for i in VP]
    
    fig.add_trace(go.Scatter(
        x=puertos_x, y=puertos_y, mode='markers+text', 
        marker=dict(size=tamanos_puertos, color=colores_puertos), name='Puertos', 
        text=[str(i) for i in VP], textposition="bottom center"
    ))

    colores_buques = {1: 'orange', 2: 'purple', 3: 'cyan'}
    for k, ruta in rutas.items():
        if len(ruta) > 2:
            rx = [coordx[nodo] for nodo in ruta]
            ry = [coordy[nodo] for nodo in ruta]
            fig.add_trace(go.Scatter(
                x=rx, y=ry, mode='lines+markers', line=dict(color=colores_buques[k], width=2)
            ))
            
    fig.update_layout(
        title=titulo, showlegend=False, xaxis_visible=False, yaxis_visible=False, 
        margin=dict(l=0, r=0, t=30, b=0), height=350
    )
    return fig

# ==========================================
# 5. BARRA LATERAL (CONTROLES)
# ==========================================
st.sidebar.header("🌪️ Controles de la Tormenta")
t_estrella = st.sidebar.slider("Día de la tormenta", 1, 30, 14)
puerto_afectado = st.sidebar.selectbox("Puerto epicentro", list(VP), index=4)
factor_tiempo = st.sidebar.slider("Retraso (Multiplicador de tiempo)", 1.0, 3.0, 1.8)
factor_consumo = st.sidebar.slider("Consumo extra (Multiplicador)", 1.0, 3.0, 1.6)

# Aplicar evento a los diccionarios de tiempo y consumo
t_evento, e_evento = dict(t), dict(e)
for (i, j) in list(t.keys()):
    if i == puerto_afectado or j == puerto_afectado:
        t_evento[i, j] = max(1, round(t[i, j] * factor_tiempo))
        e_evento[i, j] = round(e[i, j] * factor_consumo, 1)

# Calcular Estado de la Flota el día de la tormenta
estado = {}
for k in K:
    camino = rutas_iniciales[k]
    if len(camino) == 2:
        estado[k] = {"posicion": r_base, "tiempo": t_estrella, "combustible": Fmax, "desplegado": False}
        continue
    prev = camino[-2]
    t_llegada_s = (T0v[prev].X if prev in VP else 0) + t[prev, s]
    if t_llegada_s <= t_estrella:
        estado[k] = {"posicion": r_base, "tiempo": t_estrella, "combustible": Fmax, "desplegado": False}
        continue
    pos_actual, tiempo_actual, fuel_actual = camino[0], 0, Fmax
    for nodo in camino[1:]:
        if nodo == s: break
        t_inicio = T0v[nodo].X
        if t_inicio <= t_estrella:
            pos_actual, tiempo_actual = nodo, t_inicio
            fuel_actual = F0v[k, nodo].X
        else: break
    estado[k] = {"posicion": pos_actual, "tiempo": max(t_estrella, tiempo_actual), "combustible": fuel_actual, "desplegado": True}

puertos_atendidos = {nodo for k in K for nodo in rutas_iniciales[k] if nodo in VP and T0v[nodo].X <= t_estrella}
VP_restantes = gp.tuplelist([i for i in VP if i not in puertos_atendidos])

# Evaluar Escenario A (Sin reacción)
factible_A = True
for k in K:
    if estado[k]["desplegado"]:
        camino = rutas_iniciales[k]
        ruta_remanente = camino[camino.index(estado[k]["posicion"]):]
        fuel = estado[k]["combustible"]
        for i, j in zip(ruta_remanente[:-1], ruta_remanente[1:]):
            fuel -= e_evento.get((i, j), e[i, j])
        if fuel < -1e-6:
            factible_A = False

# Ejecutar Escenario B (Re-optimización)
r0_evt = {k: estado[k]["posicion"] for k in K}
T0_evt = {k: estado[k]["tiempo"] for k in K}
F0_evt = {k: estado[k]["combustible"] for k in K}
Fmax_k_evt = {k: Fmax for k in K}

m1, x1, T1, AT1, delay1, F1, orig1, av1 = resolver_flota(
    VP_restantes, K, r0_evt, T0_evt, F0_evt, Fmax_k_evt, a, b, t_evento, e_evento, c, s, lam_e, lam_d, CF, cap
)
rutas_dinamicas = {k: extraer_ruta(k, x1, orig1, av1, r0_evt, s) for k in K} if m1.Status == GRB.OPTIMAL else {}

# ==========================================
# 6. CÁLCULO DE COSTOS COMPARATIVOS
# ==========================================
costo_original_rutas = sum(c[i, j] for k in K for i, j in zip(rutas_iniciales[k][:-1], rutas_iniciales[k][1:]))
costo_final_rutas = 0
sobrecosto_pct = 0

if m1.Status == GRB.OPTIMAL:
    for k in K:
        idx = rutas_iniciales[k].index(estado[k]["posicion"])
        ruta_recorrida = rutas_iniciales[k][:idx]
        ruta_nueva = rutas_dinamicas.get(k, [estado[k]["posicion"], s])
        if len(ruta_nueva) == 0: ruta_nueva = [estado[k]["posicion"], s]
        
        ruta_completa = ruta_recorrida + ruta_nueva
        costo_final_rutas += sum(c[i, j] for i, j in zip(ruta_completa[:-1], ruta_completa[1:]))

    sobrecosto_pct = ((costo_final_rutas - costo_original_rutas) / costo_original_rutas) * 100

# ==========================================
# 7. INTERFAZ PRINCIPAL (MAPAS)
# ==========================================
col1, col2 = st.columns(2)

with col1:
    st.subheader("🗺️ Plan Base (Día 0)")
    st.plotly_chart(dibujar_mapa(rutas_iniciales, "Rutas Originales"), use_container_width=True)
    st.info(f"**Costo Ideal de Distancia:** {costo_original_rutas:.1f}")

with col2:
    st.subheader(f"🗺️ Re-optimización (Día {t_estrella})")
    if m1.Status == GRB.OPTIMAL:
        st.plotly_chart(dibujar_mapa(rutas_dinamicas, f"Nuevas Rutas (Tormenta en P{puerto_afectado})", puerto_afectado), use_container_width=True)
        st.success(f"**Costo Real de Distancia:** {costo_final_rutas:.1f}")
    else:
        # Se dibuja un mapa vacío o se avisa que no hay rutas
        st.plotly_chart(dibujar_mapa({}, "Misión Infactible"), use_container_width=True)
        st.error("**Infactible:** Ni re-optimizando se puede completar la misión sin repostar.")

# ==========================================
# 8. COMPARACIÓN Y KPIs
# ==========================================
st.markdown("---")
st.subheader("📊 Comparación de Escenarios")

if not factible_A:
    st.error("🚨 **ESCENARIO SIN REACCIÓN:** Si mantenemos el plan original sin cambios frente a esta tormenta, al menos un buque se **quedará sin combustible en altamar**.")
else:
    st.success("✅ **ESCENARIO SIN REACCIÓN:** El plan original sobrevive a la tormenta sin quedarse sin combustible, aunque tomará más tiempo y recursos.")

col_kpi1, col_kpi2, col_kpi3 = st.columns(3)

with col_kpi1:
    if m1.Status == GRB.OPTIMAL:
        # El delta_color="inverse" hace que un número positivo (más costo) se vea rojo.
        st.metric(
            label="Sobrecosto Total por Reaccionar", 
            value=f"{sobrecosto_pct:.1f} %", 
            delta=f"+{costo_final_rutas - costo_original_rutas:.1f} uds. extra",
            delta_color="inverse"
        )
    else:
        st.metric(label="Sobrecosto por Reaccionar", value="N/A")

with col_kpi2:
    st.metric(label="Puertos restantes por atender", value=len(VP_restantes))

with col_kpi3:
    buques_activos = sum(1 for k in K if len(rutas_dinamicas.get(k, [])) > 2)
    st.metric(label="Buques desplegados (Re-optimización)", value=buques_activos)