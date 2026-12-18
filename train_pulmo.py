"""Entraînement reproductible de PulmoAI sur trois annotations NIH."""
from pathlib import Path
import random
import json
import hashlib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/NIH'
LABELS = ['Infiltration', 'Effusion', 'Atelectasis']
MODELS = ['CNN', 'EfficientNetB0', 'Fine-tuning']
SEED = 42


def cohort(n):
    df = pd.read_csv(DATA/'Data_Entry_2017.csv', index_col=False)
    names = list(df['Image Index'])
    random.Random(SEED).shuffle(names)
    if len(set(names)) != len(names):
        raise ValueError('Noms dupliqués')
    df = df.set_index('Image Index').loc[names[:5500]].copy()
    if not 0 < n <= len(df) or df[['Patient ID','Finding Labels']].isna().any().any():
        raise ValueError('Métadonnées incomplètes')
    for label in LABELS:
        df[label] = df['Finding Labels'].map(lambda x: int(label in x.split('|')))
    def split(frame, size):
        a,b = next(GroupShuffleSplit(n_splits=1, test_size=size, random_state=SEED)
                   .split(frame, groups=frame['Patient ID']))
        return frame.iloc[a], frame.iloc[b]
    train, rest = split(df, .3)
    val, test = split(rest, .5)
    df['lot'] = 'train'
    df.loc[val.index,'lot'] = 'validation'
    df.loc[test.index,'lot'] = 'test'
    if df.groupby('Patient ID').lot.nunique().max() != 1:
        raise ValueError('Fuite patient')
    return df.iloc[:n].copy()


def read_images(df):
    x = np.empty((len(df),224,224,3), np.uint8)
    seen = set()
    for i,name in enumerate(df.index):
        with Image.open(DATA/'images'/name) as im:
            x[i] = im.convert('RGB').resize((224,224))
        digest = hashlib.sha256(x[i]).digest()
        if digest in seen:
            raise ValueError('Doublon visuel exact : '+name)
        seen.add(digest)
    return x


def metrics(y, scores, thresholds):
    rows = []
    for label,t,p,h in zip(LABELS,y.T,scores.T,thresholds):
        tn,fp,fn,tp = confusion_matrix(t,p>=h,labels=[0,1]).ravel()
        rows.append(dict(classe=label,seuil=h,accuracy=(tp+tn)/len(t),
            precision=tp/(tp+fp) if tp+fp else np.nan,
            rappel=tp/(tp+fn) if tp+fn else np.nan,
            F1=f1_score(t,p>=h,zero_division=0),
            AUC=roc_auc_score(t,p) if len(set(t))==2 else np.nan,
            VP=tp,VN=tn,FP=fp,FN=fn))
    return pd.DataFrame(rows)


def train(n, epochs=6, extended=False):
    import tensorflow as tf
    from tensorflow import keras as k
    L = k.layers
    k.utils.set_random_seed(SEED)
    df = cohort(n)
    baseline = ROOT/'experiments'/str(n)
    out = baseline.with_name(f'{n}_long') if extended else baseline
    limits = [20,15,15] if extended else [epochs,epochs,max(1,epochs//2)]
    patience = 5 if extended else 2
    manifest = df[['Patient ID','lot']+LABELS]
    if extended:
        pd.testing.assert_frame_equal(manifest,pd.read_csv(baseline/'split.csv',index_col=0),
                                      check_dtype=False)
        print('Répartition identique à la référence',flush=True)
    if out.exists():
        raise FileExistsError(out)
    print(df.groupby('lot')[LABELS].sum(),flush=True)
    x = read_images(df)
    y = df[LABELS].to_numpy('float32')
    tr,va,te = [np.flatnonzero(df.lot==s) for s in ('train','validation','test')]
    for ix in (tr,va):
        if any(len(set(t))<2 for t in y[ix].T):
            raise ValueError('Classe absente ou constante')
    out.mkdir(parents=True,exist_ok=False)
    manifest.to_csv(out/'split.csv')
    (out/'config.json').write_text(json.dumps(dict(seed=SEED,patience=patience,
        epochs=dict(zip(MODELS,limits)),monitor='val_loss'),indent=2))
    weights = np.minimum((len(tr)-y[tr].sum(0))/y[tr].sum(0),25)
    def loss(a,b):
        b = tf.clip_by_value(b,1e-7,1-1e-7)
        return -tf.reduce_mean(weights*a*tf.math.log(b)+(1-a)*tf.math.log(1-b),axis=-1)

    def batches(ix,training):
        ds = tf.data.Dataset.from_tensor_slices(ix)
        if training:
            ds = ds.shuffle(len(ix),seed=SEED)
        def fetch(i):
            a,b = tf.numpy_function(lambda j:(x[j],y[j]),[i],[tf.uint8,tf.float32])
            a.set_shape((224,224,3))
            b.set_shape((3,))
            return tf.cast(a,tf.float32),b
        return ds.map(fetch).batch(16).prefetch(1)

    inp = k.Input((224,224,3))
    aug = L.RandomTranslation(.025,.025,seed=SEED)(inp)
    z = L.Rescaling(1/255)(L.Resizing(96,96)(aug))
    for filters in [16,32,64]:
        z = L.Conv2D(filters,3,activation='relu',padding='same')(z)
        z = L.MaxPooling2D()(z)
    cnn = k.Model(inp,z)
    # Seul le tronc ImageNet gelé du projet est réutilisé, sans tête NIH.
    base = k.models.load_model(ROOT/'cxr_app/cxr14_model.keras',compile=False).layers[1]
    if base.trainable or base.output_shape[1:] != (7,7,1280):
        raise ValueError('Tronc inattendu')
    records = {}
    for j,name in enumerate(MODELS):
        if j<2:
            features = cnn.output if j==0 else base(aug,training=False)
            head = L.GlobalAveragePooling2D()(features)
            head = L.Dense(128,activation='relu')(head)
            pred = L.Dense(3,activation='sigmoid')(L.Dropout(.3)(head))
            model = k.Model(inp,pred)
        else:
            base.trainable = True
            for layer in base.layers:
                layer.trainable = layer.name.startswith(('block7','top_conv')) and not isinstance(layer,L.BatchNormalization)
        print(name, model.count_params(),flush=True)
        model.compile(k.optimizers.Adam(1e-5 if j==2 else 1e-3),loss=loss,
                      metrics=[k.metrics.BinaryAccuracy(name='accuracy')])
        hist = model.fit(batches(tr,True),validation_data=batches(va,False),
            epochs=limits[j],verbose=2,shuffle=False,
            callbacks=[k.callbacks.CSVLogger(str(out/f'progress{j}.csv')),
                       k.callbacks.EarlyStopping(monitor='val_loss',patience=patience,
                                                 restore_best_weights=True)])
        pd.DataFrame(hist.history).to_csv(out/f'history{j}.csv',index=False)
        p = model.predict(batches(va,False),verbose=0)
        grid = np.arange(1,100)/100
        h = [max(grid,key=lambda v:f1_score(a,b>=v,zero_division=0)) for a,b in zip(y[va].T,p.T)]
        records[name] = dict(validation_auc=float(roc_auc_score(y[va],p)),thresholds=h)
        k.Model(inp,[features,pred]).save(out/f'model{j}.keras')
    winner = max(records,key=lambda m:records[m]['validation_auc'])
    tables = []
    for j,name in enumerate(MODELS):
        saved = k.models.load_model(out/f'model{j}.keras',compile=False)
        p = np.concatenate([saved(a,training=False)[1].numpy() for a,_ in batches(te,False)])
        np.save(out/f'test{j}.npy',p)
        tables.append(metrics(y[te],p,records[name]['thresholds']).assign(modele=name))
    table = pd.concat(tables)
    table.to_csv(out/'metrics.csv',index=False)
    if extended:
        old = json.loads((baseline/'ready.json').read_text())
        summary = []
        for path,results in [(baseline,old['models']),(out,records)]:
            scores = pd.read_csv(path/'metrics.csv')
            for j,name in enumerate(MODELS):
                rows = scores[scores.modele==name]
                history = pd.read_csv(path/f'history{j}.csv')
                summary.append(dict(experience=path.name,modele=name,epochs=len(history),
                    best_epoch=int(history.val_loss.idxmin()+1),val_loss=history.val_loss.min(),
                    validation_auc=results[name]['validation_auc'],
                    **rows[['AUC','F1','precision','rappel','accuracy']].mean().to_dict(),
                    FP=rows.FP.sum(),FN=rows.FN.sum()))
        pd.DataFrame(summary).to_csv(out/'comparaison.csv',index=False)
    print(winner,table.to_string(index=False))
    (out/'ready.json').write_text(json.dumps(dict(classes=LABELS,winner=winner,
        index=MODELS.index(winner),models=records),indent=2),encoding='utf8')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--n',type=int,default=5500)
    parser.add_argument('--epochs',type=int,default=6)
    parser.add_argument('--extended',action='store_true',help='20/15/15 époques, patience 5, dossier séparé')
    args = parser.parse_args()
    train(args.n,args.epochs,extended=args.extended)
