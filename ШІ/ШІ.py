import io
import json

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

st.set_page_config(page_title="ЛР №1: адаптивна система розпізнавання", layout="wide")

NORMS = {
    "за площею комірки (частка зафарбованих, 0..1)": "area",
    "за сумою компонент (сума = 1)": "sum",
    "за максимумом (max = 1)": "max",
}
METRICS = {
    "Евклідова норма": lambda d: float(np.sqrt((d ** 2).sum())),
    "Норма Чебишева": lambda d: float(np.abs(d).max()),
    "Манхетенська норма": lambda d: float(np.abs(d).sum()),
}
METHODS = [
    "1) Центри кластерів (мат. сподівання) + евклідова міра",
    "2) Ортогональні області (min/max кожної компоненти)",
]

with st.sidebar:
    st.header("Параметри вектора ознак")
    ROWS = st.number_input("Рядків сітки", 1, 30, 5)
    COLS = st.number_input("Стовпців сітки", 1, 30, 5)
    INK = st.radio("Колір, яким намальовано образ", ["чорний", "білий"])
    NORM = NORMS[st.selectbox("Нормування", list(NORMS))]
    st.caption(f"Вектор ознак має {ROWS * COLS} координат.")


def load_gray(f):
    return np.array(Image.open(io.BytesIO(f.getvalue())).convert("L"))


def compute(gray):
    mask = gray < 128 if INK == "чорний" else gray >= 128
    h, w = mask.shape
    ys = np.linspace(0, h, ROWS + 1).astype(int)
    xs = np.linspace(0, w, COLS + 1).astype(int)
    X = np.zeros(ROWS * COLS)
    A = np.ones(ROWS * COLS)
    for i in range(ROWS):
        for j in range(COLS):
            cell = mask[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            X[i * COLS + j] = cell.sum()
            A[i * COLS + j] = max(cell.size, 1)
    if NORM == "area":
        Xn = X / A
    elif NORM == "sum":
        Xn = X / X.sum() if X.sum() else X.copy()
    else:
        Xn = X / X.max() if X.max() else X.copy()
    return X, Xn


def with_grid(gray, size=260):
    h, w = gray.shape
    k = size / max(h, w)
    W, H = max(1, int(w * k)), max(1, int(h * k))
    img = Image.fromarray(gray.astype(np.uint8)).convert("RGB")
    img = img.resize((W, H), getattr(Image, "Resampling", Image).NEAREST)
    d = ImageDraw.Draw(img)
    for i in range(ROWS + 1):
        y = min(H - 1, round(H * i / ROWS))
        d.line([(0, y), (W, y)], fill=(255, 0, 0))
    for j in range(COLS + 1):
        x = min(W - 1, round(W * j / COLS))
        d.line([(x, 0), (x, H)], fill=(255, 0, 0))
    return img


def fmt(v, f):
    return "(" + "; ".join(f.format(x) for x in v) + ")"


def matrix(v, f="{:.3f}"):
    return pd.DataFrame(np.array(v).reshape(ROWS, COLS)).round(3)


def show_image(gray, caption=None):
    st.image(with_grid(gray), caption=caption)


def show_vectors(gray):
    X, Xn = compute(gray)
    st.markdown("**Вектор ознак (абсолютний):**")
    st.code("X = " + fmt(X, "{:.0f}"), language=None)
    st.markdown("**Нормований вектор ознак:**")
    st.code("Xn = " + fmt(Xn, "{:.3f}"), language=None)
    with st.expander("Показати як матрицю сітки"):
        c1, c2 = st.columns(2)
        c1.caption("абсолютні значення")
        c1.dataframe(matrix(X), use_container_width=True)
        c2.caption("нормовані значення")
        c2.dataframe(matrix(Xn), use_container_width=True)
    return X, Xn


def uploader(label, key, multiple=False):
    return st.file_uploader(label, type=["bmp", "png", "jpg", "jpeg", "webp"],
                            accept_multiple_files=multiple, key=key)


st.title("ЛР №1. Адаптивна система розпізнавання")
tab1, tab2, tab3 = st.tabs(["Завдання 1: вектор ознак",
                            "Завдання 2: порівняння з еталоном",
                            "Завдання 3: навчання та кластери"])

with tab1:
    f = uploader("Завантажте зображення (.bmp)", "t1")
    if f:
        gray = load_gray(f)
        c1, c2 = st.columns([1, 2])
        with c1:
            show_image(gray, f"{gray.shape[1]}×{gray.shape[0]} px, сітка {ROWS}×{COLS}")
        with c2:
            X, Xn = show_vectors(gray)
            data = json.dumps({"file": f.name, "rows": ROWS, "cols": COLS,
                               "normalization": NORM, "absolute": X.tolist(),
                               "normalized": Xn.tolist()}, ensure_ascii=False, indent=2)
            st.download_button("Зберегти нормований вектор (.json)", data,
                               file_name="normalized_vector.json", mime="application/json")
    else:
        st.info("Завантажте зображення, щоб побачити вектор ознак.")

with tab2:
    st.subheader("Еталони (3–4 класи)")
    refs, names = {}, {}
    cols = st.columns(4)
    for i, col in enumerate(cols):
        with col:
            names[i] = st.text_input("Назва класу", f"Клас {i + 1}", key=f"t2n{i}")
            fr = uploader("Еталон", f"t2r{i}")
            if fr:
                g = load_gray(fr)
                refs[i] = g
                show_image(g)
                X, Xn = compute(g)
                st.caption("абсолютний вектор")
                st.code(fmt(X, "{:.0f}"), language=None)
                st.caption("нормований вектор")
                st.code(fmt(Xn, "{:.3f}"), language=None)

    st.divider()
    st.subheader("Невідомий образ")
    fu = uploader("Невідомий образ", "t2u")
    metric = st.selectbox("Варіант норми", list(METRICS), key="t2m")
    if fu:
        gu = load_gray(fu)
        c1, c2 = st.columns([1, 2])
        with c1:
            show_image(gu)
        with c2:
            show_vectors(gu)
        if st.button("Класифікувати", key="t2b"):
            if not refs:
                st.warning("Додайте хоча б один еталон.")
            else:
                xn = compute(gu)[1]
                table = {names[k]: {m: fn(xn - compute(g)[1]) for m, fn in METRICS.items()}
                         for k, g in refs.items()}
                df = pd.DataFrame(table).T
                st.markdown("**Міри відповідності (відстані до еталонів):**")
                st.dataframe(df.style.format("{:.4f}"), use_container_width=True)
                best = df[metric].idxmin()
                st.success(f"За нормою «{metric}» образ належить класу «{best}» "
                           f"(d = {df[metric].min():.4f}).")
    else:
        st.info("Завантажте невідомий образ.")

with tab3:
    st.subheader("Навчальна послідовність (навчання з вчителем)")
    st.caption("Вчитель вказує клас тим, що завантажує зразки у відповідну колонку.")
    K = 3
    samples, cnames = {}, {}
    cols = st.columns(K)
    for k, col in enumerate(cols):
        with col:
            cnames[k] = st.text_input("Назва класу", f"Клас {k + 1}", key=f"t3n{k}")
            files = uploader("Зразки класу", f"t3f{k}", multiple=True)
            samples[k] = [load_gray(x) for x in files] if files else []
            st.caption(f"зразків: {len(samples[k])}")

    active = [k for k in range(K) if samples[k]]
    classvec = {k: np.array([compute(g)[1] for g in samples[k]]) for k in active}

    if active:
        st.markdown("**Перегляд поточного зразка**")
        c1, c2, c3 = st.columns(3)
        ck = c1.selectbox("Клас", active, format_func=lambda k: cnames[k], key="t3ck")
        idx = c2.slider("Номер зразка", 1, len(samples[ck]), len(samples[ck]), key="t3idx") \
            if len(samples[ck]) > 1 else 1
        g = samples[ck][idx - 1]
        a, b = st.columns([1, 2])
        with a:
            show_image(g, f"«{cnames[ck]}», зразок №{idx}")
        with b:
            show_vectors(g)

        st.divider()
        st.subheader("Поточна статистична обробка кластерів")
        method = st.radio("Метод кластерного аналізу", METHODS, key="t3m")
        for k in active:
            V = classvec[k]
            with st.expander(f"«{cnames[k]}» (зразків: {len(V)})", expanded=True):
                if method == METHODS[0]:
                    st.caption("центр кластера M = математичне сподівання нормованих векторів")
                    st.code("M = " + fmt(V.mean(axis=0), "{:.3f}"), language=None)
                else:
                    c1, c2 = st.columns(2)
                    c1.caption("min по кожній компоненті")
                    c1.dataframe(matrix(V.min(axis=0)), use_container_width=True)
                    c2.caption("max по кожній компоненті")
                    c2.dataframe(matrix(V.max(axis=0)), use_container_width=True)

        st.divider()
        st.subheader("Невідомий образ")
        fu = uploader("Невідомий образ", "t3u")
        if fu:
            gu = load_gray(fu)
            c1, c2 = st.columns([1, 2])
            with c1:
                show_image(gu)
            with c2:
                show_vectors(gu)
            if st.button("Класифікувати", key="t3b"):
                xn = compute(gu)[1]
                if method == METHODS[0]:
                    d = {k: float(np.linalg.norm(xn - classvec[k].mean(axis=0))) for k in active}
                    st.dataframe(pd.DataFrame({"d до центра": {cnames[k]: v for k, v in d.items()}})
                                 .style.format("{:.4f}"), use_container_width=True)
                    best = min(d, key=d.get)
                    st.success(f"Образ належить класу «{cnames[best]}».")
                else:
                    viol = {k: int(((xn < classvec[k].min(axis=0)) |
                                    (xn > classvec[k].max(axis=0))).sum()) for k in active}
                    st.dataframe(pd.DataFrame({f"компонент поза [min; max] (із {len(xn)})":
                                               {cnames[k]: v for k, v in viol.items()}}),
                                 use_container_width=True)
                    inside = [k for k in active if viol[k] == 0]
                    if len(inside) == 1:
                        st.success(f"Образ належить класу «{cnames[inside[0]]}».")
                    elif len(inside) > 1:
                        st.warning("Образ потрапляє в області кількох класів ("
                                   + ", ".join(cnames[k] for k in inside)
                                   + "): області перетинаються, відповідь неоднозначна.")
                    else:
                        best = min(viol, key=viol.get)
                        st.error("Образ не належить жодному кластеру; найменше порушень у «"
                                 f"{cnames[best]}».")
    else:
        st.info("Завантажте навчальні зразки хоча б для одного класу.")