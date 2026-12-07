"""Controlled leakage demonstration; intentionally invalid as a short-screen model."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
raw = pd.DataFrame(arff.loadarff(root / 'data/Autism-Child-Data.arff')[0])
for col in raw.select_dtypes(include='object'):
    raw[col] = raw[col].map(lambda v: v.decode() if isinstance(v, bytes) else v)
raw = raw.replace('?', np.nan)
questions = [f'A{i}_Score' for i in range(1, 11)]
raw[questions] = raw[questions].astype(int)
assert (raw[questions].sum(axis=1) == raw['result']).all()
assert ((raw['result'] >= 7) == (raw['Class/ASD'] == 'YES')).all()
df = raw.drop_duplicates().reset_index(drop=True)
X, y = df[questions], df['Class/ASD'].map({'NO': 0, 'YES': 1})
rows = []
for seed in range(42, 52):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=seed, stratify=y)
    selector = SelectKBest(f_classif, k=7).fit(X_train, y_train)
    cols = X_train.columns[selector.get_support()].tolist()
    row = {'seed': seed, 'selected': ', '.join(cols)}
    for leaked in (False, True):
        a, b = X_train[cols].copy(), X_test[cols].copy()
        if leaked:
            a['result'], b['result'] = df.loc[a.index, 'result'], df.loc[b.index, 'result']
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
        model.fit(a, y_train)
        row['with_total_score' if leaked else 'without_total_score'] = accuracy_score(y_test, model.predict(b))
    rows.append(row)
result = pd.DataFrame(rows)
output = root / 'results' / 'leakage'
output.mkdir(parents=True, exist_ok=True)
result.to_csv(output / 'leakage_runs.csv', index=False)
means = result[['without_total_score', 'with_total_score']].mean() * 100
print(means.to_string())
print(f'Gain: {means.iloc[1] - means.iloc[0]:.2f} percentage points')
fig, ax = plt.subplots(figsize=(5, 3.2))
bars = ax.bar(['Seven items', 'Seven + total score'], means, color=['#287f8d', '#d27757'])
ax.bar_label(bars, fmt='%.2f%%', padding=3)
ax.set(ylabel='Mean test accuracy (%)', ylim=(0, 108), title='Controlled leakage experiment')
fig.tight_layout(); fig.savefig(output / 'leakage_comparison.png', dpi=250)
plt.close(fig)
