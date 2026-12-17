import io
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

st.set_page_config(page_title="ЛР №2: Нейронні мережі", layout="wide")

NORMS = {
    "за площею комірки (частка зафарбованих, 0..1)": "area",
    "за сумою компонент (сума = 1)": "sum",
    "за максимумом (max = 1)": "max",
}

with st.sidebar:
    st.header("Параметри вектора ознак")
    ROWS = st.number_input("Рядків сітки", 1, 20, 4)
    COLS = st.number_input("Стовпців сітки", 1, 20, 4)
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
    X = np.zeros(ROWS * COLS, dtype=float)
    A = np.ones(ROWS * COLS, dtype=float)
    for i in range(ROWS):
        for j in range(COLS):
            cell = mask[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            X[i * COLS + j] = float(cell.sum())
            A[i * COLS + j] = float(max(cell.size, 1))
    if NORM == "area":
        Xn = X / A
    elif NORM == "sum":
        Xn = X / X.sum() if X.sum() else X.copy()
    else:
        Xn = X / X.max() if X.max() else X.copy()
    return X, Xn


def binarize_bipolar(vec):
    vec = np.asarray(vec, dtype=float)
    thresh = float(np.mean(vec))
    return np.where(vec > thresh, 1.0, -1.0)


def with_grid(gray, size=240):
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


def matrix(v):
    return pd.DataFrame(np.array(v).reshape(ROWS, COLS)).round(3)


def show_image(gray, caption=None):
    st.image(with_grid(gray), caption=caption)


def show_vectors(gray):
    X, Xn = compute(gray)
    st.markdown("**Абсолютний вектор ознак:**")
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
    return st.file_uploader(
        label,
        type=["bmp", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=multiple,
        key=key,
    )


st.title("ЛР №2. Моделювання нейронних мереж")
tab1, tab2 = st.tabs([
    "Завдання 1: Перцептрон Розенблата",
    "Завдання 2: Мережі Хопфілда і Хемінга",
])

with tab1:
    st.subheader("1. Введення образів послідовності для двох класів")
    c_plus, c_minus = st.columns(2)
    with c_plus:
        files_pos = uploader("Образи Класу A (бажаний вихід d = +1)", "p_pos", multiple=True)
    with c_minus:
        files_neg = uploader("Образи Класу B (бажаний вихід d = -1)", "p_neg", multiple=True)

    seq = []
    for f in (files_pos or []):
        seq.append({"name": f.name, "d": 1, "gray": load_gray(f)})
    for f in (files_neg or []):
        seq.append({"name": f.name, "d": -1, "gray": load_gray(f)})

    dim = ROWS * COLS
    if "p_weights" not in st.session_state or len(st.session_state.p_weights) != dim:
        rng = np.random.default_rng(42)
        st.session_state.p_weights = rng.uniform(0.05, 0.5, size=dim)
        st.session_state.p_step = 0
        st.session_state.p_last_y = None
        st.session_state.p_last_net = None
        st.session_state.p_log = []
        st.session_state.p_history = []

    if not seq:
        st.info("Завантажте графічні файли хоча б для одного або обох класів, щоб почати.")
    else:
        st.divider()
        st.subheader("2. Параметри перцептрона та вибір поточного зразка")
        p1, p2, p3, p4 = st.columns([2, 1, 1, 1])
        idx = p1.selectbox(
            "Поточний зразок у послідовності",
            range(len(seq)),
            format_func=lambda i: f"#{i + 1}: {seq[i]['name']} (d = {seq[i]['d']:+d})",
        )
        lr = p2.number_input("Швидкість r (0 < r < 1)", 0.01, 0.99, 0.10, step=0.05)
        bias = p3.number_input("Поріг / зсув b (0 < b < 1)", 0.0, 1.0, 0.20, step=0.05)
        if p4.button("Ініціалізувати ваги", use_container_width=True):
            rng = np.random.default_rng()
            st.session_state.p_weights = rng.uniform(0.05, 0.5, size=dim)
            st.session_state.p_step = 0
            st.session_state.p_last_y = None
            st.session_state.p_last_net = None
            st.session_state.p_history = []
            st.session_state.p_log.append("Ініціалізовано нові випадкові ваги w з інтервалу (0, 1).")

        cur = seq[idx]
        X_cur, Xn_cur = compute(cur["gray"])

        col_img, col_vec, col_act = st.columns([1.1, 1.5, 1.6])
        with col_img:
            show_image(cur["gray"], f"{cur['name']} | бажаний d = {cur['d']:+d}")
        with col_vec:
            show_vectors(cur["gray"])
        with col_act:
            st.markdown("**3. Класифікація та навчання з учителем**")
            st.caption(f"Поточний крок навчання: **{st.session_state.p_step}**")
            st.code("w = " + fmt(st.session_state.p_weights, "{:.3f}"), language=None)

            if st.button("Обчислити вихід та класифікувати", type="primary"):
                net = float(np.dot(st.session_state.p_weights, Xn_cur))
                y = 1 if net > bias else -1
                st.session_state.p_last_net = net
                st.session_state.p_last_y = y
                st.session_state.p_log.append(
                    f"Крок {st.session_state.p_step}: зразок #{idx + 1} ({cur['name']}, d={cur['d']:+d}) -> "
                    f"sum(w*x)={net:.4f}, b={bias:.4f}, вихід y={y:+d}"
                )

            if st.session_state.p_last_y is not None:
                y_val = st.session_state.p_last_y
                pred_name = "Клас A (+1)" if y_val == 1 else "Клас B (-1)"
                st.info(
                    f"Сума: **{st.session_state.p_last_net:.4f}** (поріг {bias:.2f}) | "
                    f"Вихід: **y = {y_val:+d}** ({pred_name})"
                )

            b_ok, b_no = st.columns(2)
            if b_ok.button("Підтвердити (Вірно)", use_container_width=True):
                y_chk = st.session_state.p_last_y
                if y_chk is None:
                    net = float(np.dot(st.session_state.p_weights, Xn_cur))
                    y_chk = 1 if net > bias else -1
                if y_chk == cur["d"]:
                    st.session_state.p_log.append(
                        f"Учитель підтвердив класифікацію (y={y_chk:+d} == d={cur['d']:+d}). Ваги не змінено."
                    )
                else:
                    err = cur["d"] - y_chk
                    st.session_state.p_weights = st.session_state.p_weights + lr * err * Xn_cur
                    st.session_state.p_step += 1
                    st.session_state.p_log.append(
                        f"Підтверджено, але є розбіжність з d={cur['d']:+d}: корекція за d, крок -> {st.session_state.p_step}."
                    )
                st.rerun()

            if b_no.button("Спростувати (Невірно)", use_container_width=True):
                y_chk = st.session_state.p_last_y
                if y_chk is None:
                    net = float(np.dot(st.session_state.p_weights, Xn_cur))
                    y_chk = 1 if net > bias else -1
                err = cur["d"] - y_chk
                st.session_state.p_weights = st.session_state.p_weights + lr * err * Xn_cur
                st.session_state.p_step += 1
                st.session_state.p_log.append(
                    f"Спростовано (y={y_chk:+d}, d={cur['d']:+d}): ваги скориговано (крок {st.session_state.p_step})."
                )
                st.rerun()

        st.markdown("**Стан перцептрона після корекції (матриця ваг):**")
        st.dataframe(matrix(st.session_state.p_weights), use_container_width=True)

        st.divider()
        st.subheader("4. Оцінка збіжності процесу навчання")
        max_epochs = st.slider("Максимум епох", 10, 500, 100, step=10)
        if st.button("Запустити навчання та оцінити збіжність"):
            w = st.session_state.p_weights.copy()
            step = st.session_state.p_step
            hist = []
            converged = False
            for ep in range(1, max_epochs + 1):
                errs = 0
                for item in seq:
                    _, xn = compute(item["gray"])
                    net = float(np.dot(w, xn))
                    y = 1 if net > bias else -1
                    if y != item["d"]:
                        errs += 1
                        w = w + lr * (item["d"] - y) * xn
                        step += 1
                hist.append({"Епоха": ep, "Помилок": errs})
                if errs == 0:
                    converged = True
                    break
            st.session_state.p_weights = w
            st.session_state.p_step = step
            st.session_state.p_history = hist
            msg = (
                f"Збіжність досягнута за {len(hist)} епох (всього кроків: {step})."
                if converged
                else f"За {max_epochs} епох помилки залишились (остання епоха: {hist[-1]['Помилок']} помилок)."
            )
            st.session_state.p_log.append(msg)
            st.rerun()

        if st.session_state.p_history:
            df_h = pd.DataFrame(st.session_state.p_history)
            st.line_chart(df_h.set_index("Епоха")["Помилок"])
            last_err = df_h["Помилок"].iloc[-1]
            if last_err == 0:
                st.success(f"Процес зійшовся за {len(df_h)} епох — усі зразки класифікуються без помилок.")
            else:
                st.warning(f"Збіжності не досягнуто за {len(df_h)} епох (залишилось помилок: {last_err}). Можливо, вибірка не є лінійно роздільною або варто змінити r / b.")

        if st.session_state.p_log:
            with st.expander("Журнал кроків і корекцій", expanded=True):
                for line in reversed(st.session_state.p_log[-15:]):
                    st.write("• " + line)

with tab2:
    st.subheader("1. Зразкові зображення трьох класів (еталони)")
    ref_cols = st.columns(3)
    ref_files, ref_names, ref_grays = [], [], []
    for k, col in enumerate(ref_cols):
        with col:
            rname = st.text_input(f"Назва класу {k + 1}", f"Клас {k + 1}", key=f"h_name_{k}")
            rf = uploader(f"Еталон {k + 1}", f"h_ref_{k}")
            ref_names.append(rname)
            ref_files.append(rf)
            if rf:
                g = load_gray(rf)
                ref_grays.append(g)
                show_image(g, f"{rname}: {rf.name}")
            else:
                ref_grays.append(None)

    st.divider()
    st.subheader("2. Невідомий образ та вибір мережі")
    c_u1, c_u2 = st.columns([1.2, 1.8])
    with c_u1:
        fu = uploader("Завантажте невідомий образ", "h_unk")
        net_mode = st.radio(
            "Модель нейронної мережі",
            ["Мережа Хопфілда", "Мережа Хемінга", "Обидві мережі (порівняння)"],
        )
        max_it = st.number_input("Максимум ітерацій", 1, 50, 15)
        eps = st.number_input("Коефіцієнт гальмування ε для Хемінга (0 < ε < 1/m)", 0.01, 0.30, 0.15, step=0.01)

    with c_u2:
        gu = load_gray(fu) if fu else None
        if gu is not None:
            show_image(gu, f"Невідомий образ: {fu.name}")
            show_vectors(gu)
        else:
            st.info("Завантажте невідомий образ для розпізнавання.")

    if st.button("Розрахувати матриці та провести класифікацію", type="primary"):
        if any(g is None for g in ref_grays):
            st.warning("Завантажте всі 3 еталонні зображення.")
        elif gu is None:
            st.warning("Завантажте невідомий образ.")
        else:
            n = ROWS * COLS
            m = len(ref_grays)

            abs_refs, norm_refs, bip_refs = [], [], []
            st.markdown("### 3. Ознакові вектори еталонів та підготовка даних")
            for k, g in enumerate(ref_grays):
                xa, xn = compute(g)
                xb = binarize_bipolar(xa)
                abs_refs.append(xa)
                norm_refs.append(xn)
                bip_refs.append(xb)
                st.write(f"**{ref_names[k]}** — абсолютний `X`: `{fmt(xa, '{:.0f}')}`")
                st.write(f"  • бінаризований (-1, +1) для Хопфілда: `{fmt(xb, '{:+.0f}')}`")
                st.write(f"  • нормований `Xn` для Хемінга: `{fmt(xn, '{:.3f}')}`")

            xa_u, xn_u = compute(gu)
            xb_u = binarize_bipolar(xa_u)
            st.write(f"**Невідомий образ** — абсолютний `X`: `{fmt(xa_u, '{:.0f}')}` | біполярний: `{fmt(xb_u, '{:+.0f}')}` | нормований `Xn`: `{fmt(xn_u, '{:.3f}')}`")

            bip_mat = np.array(bip_refs)

            if net_mode in ("Мережа Хопфілда", "Обидві мережі (порівняння)"):
                st.divider()
                st.markdown("### 4. Класифікація за методом Хопфілда")
                st.caption(f"Ємність мережі: m = {m}, поріг ~0.15·n = {0.15 * n:.2f} образів (n = {n}).")

                W_hop = np.zeros((n, n))
                for k in range(m):
                    W_hop += np.outer(bip_mat[k], bip_mat[k])
                np.fill_diagonal(W_hop, 0.0)

                with st.expander(f"Матриця коефіцієнтів зв'язків Хопфілда ({n}×{n})", expanded=True):
                    st.dataframe(pd.DataFrame(W_hop.astype(int)), use_container_width=True)

                y_hop = xb_u.copy()
                rows_hop = [{"Ітерація": 0, "Y": fmt(y_hop, "{:+.0f}")}]
                iters_used = 0
                for it in range(1, int(max_it) + 1):
                    iters_used = it
                    s_vec = W_hop @ y_hop
                    y_next = np.where(s_vec > 0, 1.0, -1.0)
                    rows_hop.append({"Ітерація": it, "Y": fmt(y_next, "{:+.0f}")})
                    if np.array_equal(y_next, y_hop):
                        break
                    y_hop = y_next

                st.table(pd.DataFrame(rows_hop))
                matches = [int(np.sum(y_hop == b)) for b in bip_mat]
                best_h = int(np.argmax(matches))
                exact_match = any(np.array_equal(y_hop, b) for b in bip_mat)

                if exact_match:
                    st.success(f"Мережа Хопфілда стабілізувалась за {iters_used} ітерацій: вихід точно збігається з еталоном «{ref_names[best_h]}».")
                else:
                    st.warning(
                        f"Мережа Хопфілда стабілізувалась за {iters_used} ітерацій, але вихід не збігся точно з жодним еталоном "
                        f"(найближчий «{ref_names[best_h]}», збігів координат: {matches[best_h]}/{n}). "
                        f"Можливий хибний стан або перехресна асоціація."
                    )

            if net_mode in ("Мережа Хемінга", "Обидві мережі (порівняння)"):
                st.divider()
                st.markdown("### 5. Класифікація за методом Хемінга")
                W_ham = bip_mat.T / 2.0
                b_ham = np.full(m, n / 2.0)

                with st.expander("Вагові коефіцієнти 1-го шару W_ik та пороги b_k", expanded=True):
                    st.dataframe(
                        pd.DataFrame(W_ham, columns=[f"{nm} (b={b_ham[idx]:.1f})" for idx, nm in enumerate(ref_names)]).round(2),
                        use_container_width=True,
                    )

                y1 = xb_u @ W_ham + b_ham
                st.write("Виходи першого шару $y^{(1)}$: " + ", ".join(f"**{ref_names[k]}**: `{y1[k]:.2f}`" for k in range(m)))

                if eps >= 1.0 / m:
                    st.caption(f"Увага: рекомендовано 0 < ε < {1.0 / m:.3f} (зараз ε = {eps:.2f}).")

                y2 = np.maximum(0.0, y1.copy())
                rows_ham = [{"Ітерація": 0, **{ref_names[k]: round(float(y2[k]), 4) for k in range(m)}}]
                iters_ham = 0
                for it in range(1, int(max_it) + 1):
                    iters_ham = it
                    y2_next = np.zeros_like(y2)
                    for j in range(m):
                        inhib = eps * (np.sum(y2) - y2[j])
                        y2_next[j] = max(0.0, float(y2[j] - inhib))
                    rows_ham.append({"Ітерація": it, **{ref_names[k]: round(float(y2_next[k]), 4) for k in range(m)}})
                    if np.allclose(y2_next, y2, atol=1e-4):
                        break
                    y2 = y2_next

                st.table(pd.DataFrame(rows_ham))
                best_c = int(np.argmax(y2))
                st.success(
                    f"Мережа Хемінга визначила клас **«{ref_names[best_c]}»** "
                    f"(найбільша координата виходу після {iters_ham} ітерацій: {y2[best_c]:.4f})."
                )