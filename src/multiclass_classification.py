import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import kagglehub
import os
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, average_precision_score,
    ConfusionMatrixDisplay
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def detect_target(df):
    priority_names = ("class", "target", "label", "outcome", "diagnosis",
                      "segmentation", "segment", "type", "category")
    for c in df.columns:
        if c.lower() in priority_names and 2 <= df[c].nunique() <= 20:
            return c
    for c in df.columns:
        if df[c].dtype == object and 2 < df[c].nunique() < 15:
            return c
    for c in df.columns:
        if df[c].dtype != object and 2 < df[c].nunique() < 10:
            return c
    return None


def split_and_scale(X, y):
    X = X.astype(np.float32)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)
    return X_train, X_val, X_test, y_train, y_val, y_test


def compute_class_weights(y_train):
    classes, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)
    return {int(c): total / (len(classes) * cnt) for c, cnt in zip(classes, counts)}


def get_callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True
        )
    ]


def load_dataset(path):
    csv_files = [os.path.join(root, f)
                 for root, _, files in os.walk(path)
                 for f in files if f.endswith(".csv")]
    df = pd.read_csv(csv_files[0])
    print(df.head(3)); print(df.dtypes)

    target = detect_target(df)
    print(f"  Target detectado: {target}")
    df = df.dropna(subset=[target])

    for c in df.select_dtypes(include="object").columns:
        if c != target:
            le = LabelEncoder()
            df[c] = le.fit_transform(df[c].astype(str))

    le_y = LabelEncoder()
    y = le_y.fit_transform(df[target].astype(str).str.strip())
    class_names = [str(x) for x in le_y.classes_]

    id_cols = [c for c in df.columns
               if c.lower() in ("id", "customerid", "customer_id", "invoiceno")]
    X = df.drop(columns=[target] + id_cols).select_dtypes(include=[np.number]).fillna(0).values
    if X.shape[1] == 0:
        X = df.drop(columns=[target]).fillna(0).values

    return X, y, class_names


def print_dataset_info(name, X, y, class_names):
    print(f"\n{'='*55}")
    print(f"  DATASET: {name}")
    print(f"{'='*55}")
    print(f"  Muestras  : {X.shape[0]}")
    print(f"  Variables : {X.shape[1]}")
    print(f"  Clases    : {len(class_names)} → {list(class_names)}")
    vals, cnts = np.unique(y, return_counts=True)
    for v, c in zip(vals, cnts):
        print(f"    {class_names[v]}: {c} ({c/len(y)*100:.1f}%)")


def evaluate_model(model, X_test, y_test, class_names, dataset_name, model_name):
    n_classes = len(class_names)
    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    acc    = np.mean(y_pred == y_test)
    cm     = confusion_matrix(y_test, y_pred)
    y_bin  = label_binarize(y_test, classes=np.arange(n_classes))
    roc_auc = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")
    pr_auc  = average_precision_score(y_bin, y_prob, average="macro")

    print(f"\n{'='*55}")
    print(f"  {dataset_name} — {model_name}")
    print(f"{'='*55}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print(f"  PR-AUC   : {pr_auc:.4f}")
    print(f"\n  Matriz de confusión:\n{cm}")
    print(f"\n  Reporte de clasificación:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    return {
        "accuracy": acc, "roc_auc": roc_auc, "pr_auc": pr_auc,
        "cm": cm, "y_prob": y_prob, "y_pred": y_pred, "y_bin": y_bin
    }


def plot_training(history, dataset_name, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{dataset_name} — {model_name}", fontsize=13, fontweight="bold")
    axes[0].plot(history.history["loss"],         label="Train loss")
    axes[0].plot(history.history["val_loss"],     label="Val loss")
    axes[0].set_title("Pérdida"); axes[0].set_xlabel("Época"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(True)
    axes[1].plot(history.history["accuracy"],     label="Train acc")
    axes[1].plot(history.history["val_accuracy"], label="Val acc")
    axes[1].set_title("Exactitud"); axes[1].set_xlabel("Época"); axes[1].set_ylabel("Accuracy")
    axes[1].legend(); axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(f"training_{dataset_name}_{model_name}.png".replace(" ", "_"), dpi=100)
    plt.show()


def plot_confusion_matrix(cm, class_names, dataset_name, model_name):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(
        ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title(f"Matriz de Confusión\n{dataset_name} — {model_name}", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"cm_{dataset_name}_{model_name}.png".replace(" ", "_"), dpi=100)
    plt.show()


def plot_roc_curves(y_bin, y_prob, class_names, dataset_name, model_name):
    from sklearn.metrics import roc_curve, auc
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
    for i, (cls, col) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, color=col, label=f"{cls} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title(f"Curvas ROC (OvR)\n{dataset_name} — {model_name}")
    ax.legend(loc="lower right", fontsize=8); ax.grid(True)
    plt.tight_layout()
    plt.savefig(f"roc_{dataset_name}_{model_name}.png".replace(" ", "_"), dpi=100)
    plt.show()


def plot_pr_curves(y_bin, y_prob, class_names, dataset_name, model_name):
    from sklearn.metrics import precision_recall_curve, auc
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
    for i, (cls, col) in enumerate(zip(class_names, colors)):
        prec, rec, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
        ax.plot(rec, prec, color=col, label=f"{cls} (PR-AUC={auc(rec, prec):.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"Curvas Precision-Recall\n{dataset_name} — {model_name}")
    ax.legend(loc="upper right", fontsize=8); ax.grid(True)
    plt.tight_layout()
    plt.savefig(f"pr_{dataset_name}_{model_name}.png".replace(" ", "_"), dpi=100)
    plt.show()


def plot_confidence_threshold(y_bin, y_prob, class_names, dataset_name, model_name):
    from sklearn.metrics import f1_score
    thresholds = np.linspace(0.1, 0.99, 50)
    macro_f1s, coverages = [], []
    for thr in thresholds:
        mask = y_prob.max(axis=1) >= thr
        if mask.sum() == 0:
            macro_f1s.append(np.nan); coverages.append(0); continue
        f1 = f1_score(np.argmax(y_bin[mask], axis=1),
                      np.argmax(y_prob[mask], axis=1), average="macro", zero_division=0)
        macro_f1s.append(f1); coverages.append(mask.mean())
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax2 = ax1.twinx()
    ax1.plot(thresholds, macro_f1s, "b-o", markersize=3, label="Macro F1")
    ax2.plot(thresholds, coverages, "r--s", markersize=3, label="Cobertura")
    ax1.set_xlabel("Umbral de confianza")
    ax1.set_ylabel("Macro F1", color="b")
    ax2.set_ylabel("Fracción de muestras cubiertas", color="r")
    ax1.set_title(f"Umbral de Decisión\n{dataset_name} — {model_name}")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8)
    ax1.grid(True)
    plt.tight_layout()
    plt.savefig(f"threshold_{dataset_name}_{model_name}.png".replace(" ", "_"), dpi=100)
    plt.show()


#  Modelo A: Shallow MLP 
def build_model_A(input_dim, n_classes):
    inp = tf.keras.Input(shape=(input_dim,))
    x   = tf.keras.layers.Dense(32, activation="relu")(inp)
    x   = tf.keras.layers.Dense(16, activation="relu")(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    m   = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(0.001),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(),
              metrics=["accuracy"])
    return m

# Modelo B: Deep + Dropout + L2 
def build_model_B(input_dim, n_classes):
    inp = tf.keras.Input(shape=(input_dim,))
    x   = tf.keras.layers.Dense(64, activation="relu",
                                 kernel_regularizer=tf.keras.regularizers.l2(1e-4))(inp)
    x   = tf.keras.layers.Dropout(0.3)(x)
    x   = tf.keras.layers.Dense(32, activation="relu",
                                 kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x   = tf.keras.layers.Dropout(0.2)(x)
    x   = tf.keras.layers.Dense(16, activation="relu")(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    m   = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(0.0005),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(),
              metrics=["accuracy"])
    return m

#  BatchNorm + Tanh + RMSprop 
def build_model_C(input_dim, n_classes):
    inp = tf.keras.Input(shape=(input_dim,))
    x   = tf.keras.layers.Dense(128, activation="tanh")(inp)
    x   = tf.keras.layers.BatchNormalization()(x)
    x   = tf.keras.layers.Dense(64, activation="tanh")(x)
    x   = tf.keras.layers.BatchNormalization()(x)
    x   = tf.keras.layers.Dense(32, activation="relu")(x)
    x   = tf.keras.layers.Dropout(0.15)(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    m   = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.RMSprop(0.001),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(),
              metrics=["accuracy"])
    return m


# datasets 
print("\n>>> Descargando datasets de Kaggle...")
path_diabetes  = kagglehub.dataset_download("yasserhessein/multiclass-diabetes-dataset")
path_customers = kagglehub.dataset_download("abisheksudarshan/customer-segmentation")
path_retail    = kagglehub.dataset_download("rohit8527kmr7518/online-retail-customer-classification-dataset")


# Multiclass Diabetes 
print("\n>>> Dataset 1: Multiclass Diabetes")
X_d, y_d, cn_d = load_dataset(path_diabetes)
print_dataset_info("Diabetes", X_d, y_d, cn_d)

X_d_train, X_d_val, X_d_test, y_d_train, y_d_val, y_d_test = split_and_scale(X_d, y_d)
cw_d = compute_class_weights(y_d_train)
print(f"  Train: {X_d_train.shape} | Val: {X_d_val.shape} | Test: {X_d_test.shape}")

model_d = build_model_A(X_d_train.shape[1], len(cn_d))
model_d.summary()
hist_d = model_d.fit(X_d_train, y_d_train,
                     validation_data=(X_d_val, y_d_val),
                     epochs=300, batch_size=32,
                     class_weight=cw_d,
                     callbacks=get_callbacks(), verbose=0)

plot_training(hist_d, "Diabetes", "Modelo A")
res_d = evaluate_model(model_d, X_d_test, y_d_test, cn_d, "Diabetes", "Modelo A")
plot_confusion_matrix(res_d["cm"], cn_d, "Diabetes", "Modelo A")
plot_roc_curves(res_d["y_bin"], res_d["y_prob"], cn_d, "Diabetes", "Modelo A")
plot_pr_curves(res_d["y_bin"], res_d["y_prob"], cn_d, "Diabetes", "Modelo A")
plot_confidence_threshold(res_d["y_bin"], res_d["y_prob"], cn_d, "Diabetes", "Modelo A")


#  Customer Segmentation 
print("\n>>> Dataset 2: Customer Segmentation")
X_c, y_c, cn_c = load_dataset(path_customers)
print_dataset_info("CustomerSeg", X_c, y_c, cn_c)

X_c_train, X_c_val, X_c_test, y_c_train, y_c_val, y_c_test = split_and_scale(X_c, y_c)
cw_c = compute_class_weights(y_c_train)
print(f"  Train: {X_c_train.shape} | Val: {X_c_val.shape} | Test: {X_c_test.shape}")

model_c = build_model_B(X_c_train.shape[1], len(cn_c))
model_c.summary()
hist_c = model_c.fit(X_c_train, y_c_train,
                     validation_data=(X_c_val, y_c_val),
                     epochs=300, batch_size=64,
                     class_weight=cw_c,
                     callbacks=get_callbacks(), verbose=0)

plot_training(hist_c, "CustomerSeg", "Modelo B")
res_c = evaluate_model(model_c, X_c_test, y_c_test, cn_c, "CustomerSeg", "Modelo B")
plot_confusion_matrix(res_c["cm"], cn_c, "CustomerSeg", "Modelo B")
plot_roc_curves(res_c["y_bin"], res_c["y_prob"], cn_c, "CustomerSeg", "Modelo B")
plot_pr_curves(res_c["y_bin"], res_c["y_prob"], cn_c, "CustomerSeg", "Modelo B")
plot_confidence_threshold(res_c["y_bin"], res_c["y_prob"], cn_c, "CustomerSeg", "Modelo B")


# : Online Retail 
print("\n>>> Dataset 3: Online Retail")
X_r, y_r, cn_r = load_dataset(path_retail)
print_dataset_info("OnlineRetail", X_r, y_r, cn_r)

X_r_train, X_r_val, X_r_test, y_r_train, y_r_val, y_r_test = split_and_scale(X_r, y_r)
cw_r = compute_class_weights(y_r_train)
print(f"  Train: {X_r_train.shape} | Val: {X_r_val.shape} | Test: {X_r_test.shape}")

model_r = build_model_C(X_r_train.shape[1], len(cn_r))
model_r.summary()
hist_r = model_r.fit(X_r_train, y_r_train,
                     validation_data=(X_r_val, y_r_val),
                     epochs=300, batch_size=32,
                     class_weight=cw_r,
                     callbacks=get_callbacks(), verbose=0)

plot_training(hist_r, "OnlineRetail", "Modelo C")
res_r = evaluate_model(model_r, X_r_test, y_r_test, cn_r, "OnlineRetail", "Modelo C")
plot_confusion_matrix(res_r["cm"], cn_r, "OnlineRetail", "Modelo C")
plot_roc_curves(res_r["y_bin"], res_r["y_prob"], cn_r, "OnlineRetail", "Modelo C")
plot_pr_curves(res_r["y_bin"], res_r["y_prob"], cn_r, "OnlineRetail", "Modelo C")
plot_confidence_threshold(res_r["y_bin"], res_r["y_prob"], cn_r, "OnlineRetail", "Modelo C")


#  Tabla comparativa final 
print("\n\n" + "="*60)
print("  TABLA COMPARATIVA FINAL — RESULTADOS EN TEST")
print("="*60)
print(f"{'Dataset':<18} {'Modelo':<10} {'Acc':>6} {'ROC-AUC':>9} {'PR-AUC':>8}")
print("-"*60)
for ds_name, modelo, res in [
    ("Diabetes",     "Modelo A", res_d),
    ("CustomerSeg",  "Modelo B", res_c),
    ("OnlineRetail", "Modelo C", res_r),
]:
    print(f"{ds_name:<18} {modelo:<10} "
          f"{res['accuracy']:>6.4f} "
          f"{res['roc_auc']:>9.4f} "
          f"{res['pr_auc']:>8.4f}")
print("="*60)