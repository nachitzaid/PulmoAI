# Chest X-ray Classifier - Streamlit app
# Run with:  streamlit run app.py
# Loads the model trained by the notebook and lets you upload an X-ray to get
# per-condition predictions plus a Grad-CAM heat map of where the model looked.
#
# Two modes (radio in the sidebar):
#   * Classify    - upload/pick an X-ray, see predictions + Grad-CAM.
#   * Monitoring  - population-level view built from the prediction log the app
#                   writes on every classification (the lightweight, self-contained
#                   version of a Power BI / clinical-analytics dashboard).
import os, io, json, csv, hashlib, datetime, random
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE = (224, 224)
LOG_DIR = os.path.join(HERE, "logs")
PRED_LOG = os.path.join(LOG_DIR, "predictions_log.csv")
FEEDBACK_LOG = os.path.join(LOG_DIR, "feedback_log.csv")

st.set_page_config(page_title="PulmoAI — Analyse thoracique", layout="wide")
import base64
scan = base64.b64encode(Path(HERE,"samples/00001022_001.png").read_bytes()).decode()
st.markdown("<style>"+Path(HERE,"interface.css").read_text(encoding="utf8").replace("SCAN_DATA",scan)+"</style>",unsafe_allow_html=True)

ROOT = Path(HERE).parent
run = next((ROOT/'experiments'/n for n in ('5500','1500')
            if (ROOT/'experiments'/n/'ready.json').exists()), None)
info = json.loads((run/'ready.json').read_text()) if run else None
if info:
    LOG_DIR = os.path.join(LOG_DIR, run.name)
    PRED_LOG = os.path.join(LOG_DIR,'predictions_log.csv')
    FEEDBACK_LOG = os.path.join(LOG_DIR,'feedback_log.csv')

@st.cache_resource
def load_everything(version):
    if version:
        m = keras.models.load_model(run/f"model{info['index']}.keras",compile=False)
        return m, info['classes'], np.array(info['models'][info['winner']]['thresholds'])
    # Saved model has two outputs: [conv feature map, predictions].
    model = keras.models.load_model(os.path.join(HERE, "cxr14_model.keras"))
    classes = json.load(open(os.path.join(HERE, "classes.json")))
    thresholds = np.array(json.load(open(os.path.join(HERE, "thresholds.json"))))
    return model, classes, thresholds

model, CLASSES, THRESHOLDS = load_everything(str(run) if run else None)

# Ground-truth labels for the bundled sample images (for expected-vs-predicted display).
try:
    SAMPLE_LABELS = json.load(open(os.path.join(HERE, "sample_labels.json")))
except Exception:
    SAMPLE_LABELS = {}

if info:
    split = pd.read_csv(run/'split.csv')
    test = split[split.lot=='test'].set_index('Image Index')
    SAMPLE_LABELS = {n: '|'.join(c for c in CLASSES if r[c]) or 'Aucune des trois annotations'
                     for n,r in test.iterrows()}

def predict(arr):
    conv, preds = model(arr[None], training=False)
    return preds[0].numpy()

def gradcam(arr, class_idx):
    if not 0 <= int(class_idx) < len(CLASSES):
        raise ValueError(f"Indice Grad-CAM invalide: {class_idx}")
    with tf.GradientTape() as tape:
        conv_out, preds = model(arr[None], training=False)
        loss = preds[:, class_idx]
    grads = tape.gradient(loss, conv_out)
    if grads is None:
        raise RuntimeError("Gradient Grad-CAM indisponible pour la classe sélectionnée")
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    cam = tf.maximum(cam, 0.0)
    cam = tf.image.resize(cam[None, ..., None], IMG_SIZE, method="bilinear")[0, ..., 0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()

# ---- Lightweight logging ----------------------------------------------------
# Every classification appends one row to predictions_log.csv. This is what turns
# a single-image demo into something you can monitor at the population level, and
# it is the data source the Monitoring tab (and any external BI tool) reads from.
def log_prediction(source, probs, flagged):
    os.makedirs(LOG_DIR, exist_ok=True)
    new = not os.path.exists(PRED_LOG)
    with open(PRED_LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "source", "top_prediction", "top_probability",
                        "num_flagged"] + CLASSES)
        top = int(np.argmax(probs))
        w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), source,
                    CLASSES[top], round(float(probs[top]), 4), len(flagged)]
                   + [round(float(p), 4) for p in probs])

def log_feedback(source, verdict, top_prediction):
    os.makedirs(LOG_DIR, exist_ok=True)
    new = not os.path.exists(FEEDBACK_LOG)
    with open(FEEDBACK_LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "source", "top_prediction", "feedback"])
        w.writerow([datetime.datetime.now().isoformat(timespec="seconds"),
                    source, top_prediction, verdict])

# ---- Navigation -------------------------------------------------------------
def navigate(page):
    st.session_state.page = page

EXPLICATIONS = {
    "Infiltration": (
        "Une zone du poumon apparaît plus blanche sur la radiographie. "
        "Ce signe peut avoir plusieurs causes, comme une infection ou une inflammation."
    ),
    "Effusion": (
        "Du liquide s’accumule entre le poumon et la paroi du thorax. "
        "Il peut former une zone blanche à la base du poumon."
    ),
    "Atelectasis": (
        "Une partie du poumon s’affaisse et contient moins d’air. "
        "Sur la radiographie, cette région peut paraître plus blanche et perdre du volume."
    ),
}


def label(c):
    return {"Effusion":"Épanchement pleural","Atelectasis":"Atélectasie"}.get(c,c.replace("_"," "))

with st.container(key="navbar"):
    brand,nav = st.columns([1,4],vertical_alignment="center")
    brand.markdown('<div class="brand"><svg width="36" height="36" viewBox="0 0 36 36"><rect width="36" height="36" rx="11" fill="#007d77"/><path d="M18 7v9m0 0-6 5m6-5 6 5M14 12Q9 12 6 25Q6 30 14 26L15 19M22 12Q27 12 30 25Q30 30 22 26L21 19" stroke="white" fill="none" stroke-width="2" stroke-linecap="round"/></svg>PulmoAI</div>',unsafe_allow_html=True)
    mode = nav.radio("Navigation",["Dashboard","Nouvelle analyse","Historique","Performance","À propos"],
        format_func=lambda x: "Accueil" if x=="Dashboard" else x, key="page",horizontal=True,label_visibility="collapsed")

# =============================================================================
# MONITORING TAB
# =============================================================================
def monitoring_view():
    import pandas as pd
    st.title("Tableau de suivi")
    st.write("Population-level view of every X-ray this app has classified. "
             "Built from `logs/predictions_log.csv`, which the app appends to on "
             "each prediction - the same data could feed Power BI or any BI tool.")
    if not os.path.exists(PRED_LOG):
        st.info("Aucune prédiction enregistrée. Utilisez **Analyse** pour traiter une radiographie.")
        return
    df = pd.read_csv(PRED_LOG)
    if df.empty:
        st.info("Le journal est vide. Analysez d’abord quelques radiographies.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Radiographies analysées", len(df))
    c2.metric("Anomalies signalées / image", f"{df['num_flagged'].mean():.2f}")
    c3.metric("Confiance moyenne", f"{df['top_probability'].mean():.2f}")

    st.subheader("Fréquence des anomalies signalées")
    flag_counts = {c: int((df[c] >= THRESHOLDS[i]).sum()) for i, c in enumerate(CLASSES)}
    fc = pd.Series(flag_counts).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(fc.index, fc.values, color="#10495C")
    ax.set_xlabel("nombre de radiographies signalées")
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Distribution des scores maximum")
    fig2, ax2 = plt.subplots(figsize=(7, 3))
    ax2.hist(df["top_probability"], bins=20, color="#E07A33", edgecolor="white")
    ax2.set_xlabel("score de la prédiction principale"); ax2.set_ylabel("radiographies")
    fig2.tight_layout()
    st.pyplot(fig2)

    st.subheader("Résumé par maladie")
    per = pd.DataFrame({
        "Maladie": CLASSES,
        "Nombre signalé": [int((df[c] >= THRESHOLDS[i]).sum()) for i, c in enumerate(CLASSES)],
        "% signalé": [round(float((df[c] >= THRESHOLDS[i]).mean()) * 100, 1)
                      for i, c in enumerate(CLASSES)],
        "Score moyen": [round(float(df[c].mean()), 3) for c in CLASSES],
    }).sort_values("Nombre signalé", ascending=False)
    st.dataframe(per, width="stretch", hide_index=True)

    if os.path.exists(FEEDBACK_LOG):
        fb = pd.read_csv(FEEDBACK_LOG)
        if not fb.empty:
            st.subheader("Retour utilisateur")
            counts = fb["feedback"].value_counts().to_dict()
            st.write(f"Semble correct : **{counts.get('looks_right', 0)}**  |  "
                     f"Semble incorrect : **{counts.get('looks_off', 0)}**")

    st.subheader("Analyses récentes")
    st.dataframe(df.tail(15)[["timestamp", "source", "top_prediction",
                              "top_probability", "num_flagged"]],
                 width="stretch", hide_index=True)

def dashboard_view():
    total = len(pd.read_csv(PRED_LOG)) if os.path.exists(PRED_LOG) else 0
    with st.container(key="hero"):
        st.markdown('<div class="eyebrow">RECHERCHE &nbsp; / &nbsp; IMAGERIE THORACIQUE</div>',unsafe_allow_html=True)
        st.title("Analyse de radiographies thoraciques")
        st.write("Explorez les prédictions du modèle et visualisez les régions qui influencent ses scores avec Grad-CAM.")
        with st.container(horizontal=True):
            st.button("Nouvelle analyse", icon=":material/add:", type="primary", on_click=navigate,args=("Nouvelle analyse",))
            st.button("Voir les performances",on_click=navigate,args=("Performance",))
    st.subheader("Vue d’ensemble")
    architecture = "CNN" if info and info['winner']=='CNN' else 'EfficientNetB0'
    for col,(name,value) in zip(st.columns(4),[
        ("Analyses enregistrées",total),("Pendant cette session",st.session_state.get("session_analyses",0)),
        ("Classes étudiées",len(CLASSES)),("Architecture",architecture)]):
        col.metric(name,value,border=True)
    if info:
        scores = pd.read_csv(run/'metrics.csv')
        with st.container(border=True):
            st.subheader("Résultats sur le jeu de test")
            st.caption(f"{len(test)} radiographies · {test['Patient ID'].nunique()} patients · {info['winner']} · AUC-ROC par classe")
            for row in scores[scores.modele==info['winner']].itertuples():
                st.markdown(f'<div class="auc"><span>{label(row.classe)}</span><progress max="1" value="{row.AUC}"></progress><b>{row.AUC:.3f}</b></div>',unsafe_allow_html=True)
            st.caption("L’AUC mesure la capacité à classer les images positives devant les négatives. 0,5 correspond au hasard et 1 à un classement parfait.")

def history_view():
    import pandas as pd
    st.title("Historique des analyses")
    st.caption("Seuls les scores, seuils indirectement applicables et métadonnées de source sont conservés dans logs/predictions_log.csv. Les images importées ne sont pas stockées.")
    if not os.path.exists(PRED_LOG):
        st.info("Aucune analyse enregistrée.")
        return
    df = pd.read_csv(PRED_LOG)
    recent = df.tail(100).iloc[::-1].copy()
    recent["Anomalies signalées"] = recent.apply(lambda r: ", ".join(label(c) for c,h in zip(CLASSES,THRESHOLDS) if r[c]>=h) or "Aucune",axis=1)
    st.dataframe(recent[["timestamp","Anomalies signalées"]+CLASSES].rename(columns={"timestamp":"Date et heure",**{c:label(c) for c in CLASSES}}),hide_index=True,width="stretch")
    if not st.checkbox("Autoriser la suppression définitive du journal des prédictions"):
        return
    if st.button("Supprimer l’historique", type="secondary"):
        os.remove(PRED_LOG)
        st.success("Historique supprimé.")
        st.rerun()

def learning_curves():
    import altair as alt

    st.subheader("Courbes d’apprentissage")
    names = ["CNN simple", "EfficientNetB0 gelé", "EfficientNetB0 ajusté (fine-tuning)"]
    selected = st.selectbox("Modèle à explorer", names, index=info["index"])
    path = run / f"history{names.index(selected)}.csv"
    if not path.exists():
        st.info("Historique d’entraînement indisponible pour ce modèle.")
        return
    history = pd.read_csv(path)
    history["Époque"] = np.arange(1, len(history) + 1)
    best = history.loc[history.val_loss.idxmin()]
    st.caption(f"Expérience de {run.name} images · Minimum de perte en validation à l’époque "
               f"{int(best['Époque'])} sur {len(history)} ({best.val_loss:.4f}).")
    series = ["Entraînement", "Validation"]
    for col, (metric, title, fmt) in zip(st.columns(2), [
        ("loss", "Perte pondérée (loss)", ".4f"),
        ("accuracy", "Exactitude par étiquette (accuracy)", ".1%"),
    ]):
        data = history.rename(columns={metric: series[0], "val_"+metric: series[1]}).melt(
            id_vars="Époque", value_vars=series, var_name="Lot", value_name="Valeur")
        chart = alt.Chart(data).mark_line(point=True, strokeWidth=3).encode(
            x=alt.X("Époque:O", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Valeur:Q", title=None, scale=alt.Scale(zero=False),
                    axis=alt.Axis(format=".0%" if metric=="accuracy" else ".3f")),
            color=alt.Color("Lot:N", title=None, legend=alt.Legend(orient="bottom"),
                            scale=alt.Scale(domain=series, range=["#007d77", "#c75a12"])),
            tooltip=["Époque:O", "Lot:N", alt.Tooltip("Valeur:Q", format=fmt)]
        ).properties(height=245)
        with col:
            st.markdown(f"**{title}**")
            st.altair_chart(chart, width="stretch")
    st.caption("Une époque correspond à un passage sur les images d’entraînement. "
               "Survolez les points pour lire les valeurs. L’exactitude utilise un seuil de 0,5 "
               "avant le réglage des seuils par classe.")
    if len(history) == 1:
        st.info("Une seule époque a été enregistrée. Elle ne permet pas de dégager une tendance.")
    else:
        st.caption("Si la perte d’entraînement baisse tandis que celle de validation augmente "
                   "durablement, cela peut indiquer un surapprentissage.")


def performance_view():
    st.title("Performance du modèle")
    if not info:
        st.info("Comparaison en attente de la fin de l’entraînement.")
        return
    st.write(f"Test interne sur {len(test)} images de {test['Patient ID'].nunique()} patients distincts de l’entraînement et de la validation. Sélection par AUC moyenne de validation.")
    st.caption("Résultats exploratoires. Les seuils maximisent le F1 sur validation. Accuracy par étiquette.")
    scores = pd.read_csv(run/'metrics.csv')
    st.subheader("Comparaison des modèles")
    st.dataframe(scores.groupby('modele')[['accuracy','precision','rappel','F1','AUC']].mean().assign(
        AUC_validation=pd.Series({m:v['validation_auc'] for m,v in info['models'].items()})))
    learning_curves()
    st.subheader("Score F1 par anomalie")
    st.bar_chart(scores.pivot(index='classe',columns='modele',values='F1'),stack=False)
    st.subheader("Détail des résultats")
    st.dataframe(scores,hide_index=True)
    st.caption("VP et VN désignent les vrais positifs et négatifs. FP et FN désignent les faux positifs et négatifs.")
    st.subheader("Matrices de confusion du modèle retenu")
    st.caption(f"{info['winner']} · {len(test)} images de test par tableau. Les lignes indiquent l’annotation NIH et les colonnes la prédiction.")
    for r in scores[scores.modele==info['winner']].itertuples():
        st.markdown(f"""
<div class="matrix">
<table>
<caption>{label(r.classe)} · seuil {r.seuil:.0%}</caption>
<thead><tr><th scope="col">Annotation NIH</th><th scope="col">Prédit négatif</th><th scope="col">Prédit positif</th><th scope="col">Total</th></tr></thead>
<tbody>
<tr><th scope="row">Négative</th><td class="match"><b>{r.VN}</b>Vrais négatifs (VN)</td><td class="miss"><b>{r.FP}</b>Faux positifs (FP)</td><td>{r.VN+r.FP}</td></tr>
<tr><th scope="row">Positive</th><td class="miss"><b>{r.FN}</b>Faux négatifs (FN)</td><td class="match"><b>{r.VP}</b>Vrais positifs (VP)</td><td>{r.FN+r.VP}</td></tr>
</tbody>
<tfoot><tr><th scope="row">Total</th><td>{r.VN+r.FN}</td><td>{r.FP+r.VP}</td><td>{r.VN+r.FN+r.FP+r.VP}</td></tr></tfoot>
</table>
</div>""",unsafe_allow_html=True)

    if run.name == '5500':
        comparison_view()


def comparison_view():
    extended = run.parent/'5500_long'
    path = extended/'comparaison.csv'
    st.subheader("Entraînement initial ou prolongé ?")
    if not path.exists() or not (extended/'ready.json').exists():
        st.info("Comparaison indisponible en attendant les deux résultats.")
        return
    if (run/'split.csv').read_bytes() != (extended/'split.csv').read_bytes():
        st.warning("Les répartitions des images diffèrent. Comparaison suspendue.")
        return
    st.caption(f"Mêmes {len(test)} images de test · Moyennes sur trois classes · L’application utilise toujours l’entraînement initial.")
    names = ["CNN", "EfficientNetB0", "Fine-tuning"]
    model_name = st.selectbox("Modèle à comparer", names, index=2)
    rows = pd.read_csv(path)
    pair = rows[rows.modele == model_name].set_index("experience").loc[["5500","5500_long"]]
    diff = pair.iloc[1].drop("modele") - pair.iloc[0].drop("modele")
    cols = st.columns(4)
    for col, key, title in zip(cols, ["AUC","F1","precision","rappel"], ["AUC de test","F1","Précision","Rappel"]):
        col.metric(title, f"{pair.iloc[1][key]:.2%}", f"{100*diff[key]:+.2f} pts")
    st.caption("Valeurs de l’entraînement prolongé et écarts en points par rapport à l’initial.")
    labels = {"epochs":"Époques","best_epoch":"Meilleure époque","validation_auc":"AUC validation",
              "AUC":"AUC test","F1":"F1","precision":"Précision","rappel":"Rappel","accuracy":"Exactitude","FP":"FP","FN":"FN"}
    table = pair[list(labels)].rename(columns=labels)
    table.index = ["Initial","Prolongé"]
    st.dataframe(table.round(4))
    st.write(f"Sur les trois classes, la variation est de {diff['FN']:+.0f} faux négatifs et de {diff['FP']:+.0f} faux positifs.")
    st.caption("Les seuils ont été ajustés séparément sur la validation. Les écarts de rappel et de précision ne dépendent donc pas uniquement du nombre d’époques.")
    history = f"history{names.index(model_name)}.csv"
    curves = [pd.read_csv(folder/history) for folder in (run,extended)]
    for col, key, title in zip(st.columns(2), ["val_loss","val_accuracy"], ["Perte en validation","Exactitude en validation"]):
        col.markdown(f"**{title}**")
        values = pd.DataFrame({name:h[key] for name,h in zip(table.index,curves)})
        values.index += 1
        col.line_chart(values, x_label="Époque")


def about_view():
    st.title("À propos de PulmoAI")
    st.write("PulmoAI est une application éducative de classification multi-label de radiographies thoraciques.")
    st.markdown("""
    **Technologies**
    - EfficientNetB0 pré-entraîné sur ImageNet
    - Dataset NIH ChestX-ray14
    - Classification multi-étiquette
    - TensorFlow/Keras et Streamlit
    - Grad-CAM pour expliquer l’influence du modèle

    Une image peut présenter plusieurs anomalies simultanément. Les seuils sont spécifiques à chaque classe et proviennent de la validation du projet.
    """)
    st.write("Classes actives", ", ".join(map(label,CLASSES)))
    st.warning("PulmoAI est un projet expérimental et éducatif. Les prédictions ne constituent pas un diagnostic médical et ne remplacent pas l’avis d’un professionnel de santé.")

# =============================================================================
# CLASSIFY TAB
# =============================================================================
def gallery(samples_dir):
    # Même ordre que les prédictions enregistrées sur le test.
    y = test[CLASSES].to_numpy()
    predictions = np.load(run / f"test{info['index']}.npy") >= THRESHOLDS
    exact = (predictions == y).all(axis=1)
    st.subheader("Galerie de démonstration")
    st.caption("Classement par annotation NIH. La sélection inclut des erreurs du modèle et ne représente pas sa performance globale.")
    groups = [label(c) for c in CLASSES] + ["Aucune des trois annotations"]
    for i, tab in enumerate(st.tabs(groups)):
        mask = ((y.sum(axis=1) == 1) & (y[:, i] == 1)
                if i < len(CLASSES) else y.sum(axis=1) == 0)
        good = np.flatnonzero(mask & exact).tolist()
        errors = np.flatnonzero(mask & ~exact).tolist()
        indices = (good[:2] + errors[:1] + good[2:] + errors[1:])[:3]
        with tab:
            for col, idx in zip(st.columns(3), indices):
                name = test.index[idx]
                with col.container(border=True):
                    with Image.open(samples_dir / name) as preview:
                        preview.thumbnail((320, 320))
                        st.image(preview, caption=name, width="stretch")
                    st.button("Analyser", key="analyse_"+name, width="stretch",
                              on_click=choose_sample, args=(name,), type="primary")


def choose_sample(name):
    st.session_state["sample_select"] = name


def classify_view():
    st.title("Nouvelle analyse")
    st.write(
        "Importez une radiographie de face ou choisissez un exemple. Les scores ne sont pas des probabilités calibrées."
    )
    st.warning("Démonstration éducative uniquement — ce n’est pas un dispositif médical ni un diagnostic.")

    # Pick an input: an upload, or one of the bundled sample X-rays.
    sample_dir = os.path.join(HERE, "samples")
    samples = sorted([f for f in os.listdir(sample_dir)]) if os.path.isdir(sample_dir) else []
    if info:
        sample_dir = ROOT/'data/NIH/images'
        samples = sorted(SAMPLE_LABELS)
        st.caption("Exemples issus du test interne. Les annotations concernent uniquement les trois classes étudiées.")
    up = st.file_uploader("Importer une radiographie (PNG/JPG)", type=["png", "jpg", "jpeg"])
    choice = None
    if up is None and samples:
        if info and st.session_state.get("sample_select", "(aucune)") == "(aucune)":
            gallery(sample_dir)
        with st.expander(f"Explorer toutes les radiographies ({len(samples)})"):
            st.button("Choisir un exemple aléatoire", on_click=lambda: choose_sample(random.choice(samples)))
            choice = st.selectbox("Rechercher une image par son nom", ["(aucune)"] + samples,
                                  key="sample_select")
        if choice and choice != "(aucune)":
            st.button("← Retour aux exemples", on_click=choose_sample, args=("(aucune)",))
            st.caption(f"Radiographie analysée · {choice}")

    img, truth, source = None, None, None
    if up is not None:
        img = Image.open(up).convert("RGB").resize(IMG_SIZE)
        source = "import"
    elif choice and choice != "(aucune)":
        img = Image.open(os.path.join(sample_dir, choice)).convert("RGB").resize(IMG_SIZE)
        truth = SAMPLE_LABELS.get(choice)   # known ground truth for bundled samples
        source = f"sample:{choice}"

    if img is None:
        st.caption("En attente d’une radiographie…")
        return

    arr = np.asarray(img, np.float32)   # raw 0-255 pixels, matching how the model was trained
    probs = predict(arr)
    order = np.argsort(probs)[::-1]
    flagged = [CLASSES[i] for i in range(len(CLASSES)) if probs[i] >= THRESHOLDS[i]]
    positive_indices = [i for i in order if probs[i] >= THRESHOLDS[i]]

    # Log once per distinct image (Streamlit re-runs the script on every widget
    # interaction; this guard stops the same prediction being logged repeatedly).
    key = hashlib.md5((source or "").encode() + arr.tobytes()).hexdigest()
    if st.session_state.get("last_logged_key") != key:
        log_prediction(source or "unknown", probs, flagged)
        st.session_state["last_logged_key"] = key
        st.session_state["session_analyses"] = int(st.session_state.get("session_analyses", 0)) + 1
        st.session_state.pop("feedback_done", None)


    st.subheader("Analyse principale")
    if positive_indices:
        main_idx = max(positive_indices, key=lambda i: probs[i])
        st.markdown(
            f'<div class="pulmo-card"><div>Maladie principale</div>'
            f'<div class="pulmo-value">{label(CLASSES[main_idx])}</div>'
            f'<div>Score : <b>{probs[main_idx] * 100:.1f} %</b> · '
            f'Seuil : <b>{THRESHOLDS[main_idx] * 100:.1f} %</b> · '
            f'Résultat : <b>OUI</b></div></div>', unsafe_allow_html=True)
    else:
        st.info("Aucune maladie ne dépasse son seuil de décision actuel.")
    rows = [{"Maladie": label(CLASSES[i]),
             "Score": round(float(probs[i]), 3),
             "Seuil": round(float(THRESHOLDS[i]), 3),
             "Résultat": "OUI" if probs[i] >= THRESHOLDS[i] else "NON"} for i in order]
    st.caption("OUI indique que le score atteint le seuil défini sur validation. Les décisions utilisent les scores avant arrondi.")
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        "Score":st.column_config.ProgressColumn("Score",min_value=0,max_value=1,format="percent"),
        "Seuil":st.column_config.NumberColumn("Seuil",format="percent")})

    explained = [CLASSES[i] for i in positive_indices if CLASSES[i] in EXPLICATIONS]
    if explained:
        with st.container(border=True):
            st.subheader("Comprendre les anomalies signalées")
            st.caption("Ces définitions expliquent les résultats « OUI ». Le modèle ne confirme pas de diagnostic.")
            for disease in explained:
                st.markdown(f"**{label(disease)}**  \n{EXPLICATIONS[disease]}")

    # Let the user export this prediction (one row per condition).
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Maladie", "Score", "Seuil", "Résultat"])
    for i in order:
        w.writerow([CLASSES[i], round(float(probs[i]), 4), round(float(THRESHOLDS[i]), 2),
                    "OUI" if probs[i] >= THRESHOLDS[i] else "NON"])
    st.download_button("Télécharger les prédictions (CSV)", buf.getvalue(),
                       file_name="prediction.csv", mime="text/csv")

    # For bundled samples we know the real answer, so show expected vs predicted.
    if truth is not None:
        truth_set = {t for t in truth.split("|") if t in CLASSES}
        st.info("Annotation de référence · " + (", ".join(label(c) for c in CLASSES if c in truth_set) or "Aucune des classes étudiées"))
        if truth_set:
            hits = sorted(truth_set & set(flagged))
            st.write(f"{len(hits)} anomalie(s) détectée(s) sur {len(truth_set)} : "
                     + (", ".join(hits) if hits else "aucune"))

    top = int(main_idx if positive_indices else order[0])
    st.subheader("Exploration Grad-CAM")
    cam_class = st.selectbox("Classe à expliquer", CLASSES, index=top, key="cam_"+key)
    cam_idx = CLASSES.index(cam_class)
    if cam_class != CLASSES[cam_idx]:
        st.error("Incohérence interne entre la classe sélectionnée et son index.")
        st.stop()
    st.caption(f"Classe sélectionnée · {cam_class} · Score du modèle {probs[cam_idx]:.1%}")
    st.markdown(f"Regardez la **superposition à droite**. Les couleurs indiquent quelles régions "
                f"de la radiographie ont contribué à augmenter le score du modèle pour la classe **{label(cam_class)}**.")
    cam = gradcam(arr, cam_idx)
    palette = plt.get_cmap("jet")
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(img); ax[0].set_title("Entrée du modèle"); ax[0].axis("off")
    ax[2].imshow(img); ax[2].imshow(cam, cmap=palette, alpha=0.4, vmin=0, vmax=1)
    ax[2].set_title("Superposition"); ax[2].axis("off")
    ax[1].imshow(cam,cmap=palette,vmin=0,vmax=1)
    ax[1].set_title("Grad-CAM · " + label(cam_class)); ax[1].axis("off")
    st.pyplot(fig)
    plt.close(fig)
    with st.container(border=True):
        st.markdown("**Influence positive sur le score · " + label(cam_class) + "**")
        gradient = ", ".join(f"rgb({r},{g},{b})" for r,g,b,_ in
                             palette(np.linspace(0, 1, 64), bytes=True))
        st.markdown(f"""
<div style="height:16px;border-radius:6px;background:linear-gradient(to right,{gradient})"></div>
<div style="display:flex;justify-content:space-between;font-size:14px;margin-top:6px">
<span>Faible ou nulle</span><span>Modérée</span><span>Forte</span>
</div>""", unsafe_allow_html=True)
        if cam.max() == 0:
            st.write("Aucune contribution positive ne ressort sur cette carte.")
        else:
            st.write("Le bleu indique une influence faible ou nulle. Elle augmente du vert au jaune, "
                     "puis à l’orange. Le rouge indique les contributions positives les plus fortes sur cette carte.")
        st.caption("Chaque carte a sa propre échelle. Même avec un résultat NON, une zone peut apparaître "
                   "en rouge. La couleur ne confirme ni la présence, ni la localisation, ni la gravité d’une maladie.")

    # Simple human-in-the-loop feedback, logged for the Monitoring tab.
    st.divider()
    st.caption("Cette prédiction vous semble-t-elle cohérente ? (retour enregistré)")
    fcol1, fcol2, _ = st.columns([2, 2, 3])
    if not st.session_state.get("feedback_done"):
        if fcol1.button("Semble correct"):
            log_feedback(source or "unknown", "looks_right", CLASSES[top])
            st.session_state["feedback_done"] = True
            st.toast("Merci, retour enregistré.")
        if fcol2.button("Semble incorrect"):
            log_feedback(source or "unknown", "looks_off", CLASSES[top])
            st.session_state["feedback_done"] = True
            st.toast("Merci, retour enregistré.")
    else:
        st.caption("Retour enregistré pour cette image.")

# ---- Route ------------------------------------------------------------------
if mode == "Dashboard":
    dashboard_view()
elif mode == "Nouvelle analyse":
    classify_view()
elif mode == "Historique":
    history_view()
elif mode == "Performance":
    performance_view()
elif mode == "À propos":
    about_view()
elif mode == "Suivi":
    monitoring_view()
else:
    classify_view()

st.divider()
st.caption("PulmoAI   ·   Projet universitaire expérimental   ·   Les prédictions ne constituent pas un diagnostic médical.")
