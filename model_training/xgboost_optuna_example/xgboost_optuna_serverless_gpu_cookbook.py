# Databricks notebook source
# MAGIC %pip install -U xgboost optuna cupy-cuda12x scikit-learn
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %md
# MAGIC # Cookbook: XGBoost + Optuna on Serverless GPU (AI Runtime)
# MAGIC
# MAGIC Tune and train a GPU XGBoost classifier end to end on serverless GPU compute:
# MAGIC
# MAGIC 1. **Setup** — save the [Covertype](https://archive.ics.uci.edu/dataset/31/covertype)
# MAGIC    dataset (581k rows, 54 features, 7 forest cover classes) as a Unity Catalog table
# MAGIC 2. **Load** — read the table through Spark Connect and split train / val / test
# MAGIC 3. **Tune** — run an Optuna search with one trial per GPU, logged to MLflow
# MAGIC 4. **Train** — retrain with the best hyperparameters and evaluate on the test set
# MAGIC 5. **Register** — log the model to Unity Catalog and load it back by alias
# MAGIC
# MAGIC ### Three things to know about AI Runtime
# MAGIC
# MAGIC * **Spark is for reading data, not for training.** `spark` is a Spark Connect session to
# MAGIC   serverless compute. Use it to query tables and pull results into the notebook — but
# MAGIC   Spark jobs don't run on the GPU node, so Spark-based trainers (`xgboost.spark`,
# MAGIC   `MlflowSparkStudy`) don't apply here.
# MAGIC * **Training runs in the notebook process, on the attached GPUs.** Optuna is the controller
# MAGIC   (suggests hyperparameters on CPU); XGBoost is the worker (trains on `cuda:<id>`).
# MAGIC * **Use every GPU by running one trial per GPU.** `study.optimize(n_jobs=N_GPUS)` runs trials
# MAGIC   in threads, and each trial borrows its own GPU from a queue. Plain `device='cuda'` would put
# MAGIC   every concurrent trial on GPU 0. On a single-GPU node, trials simply run one at a time.

# COMMAND ----------

# DBTITLE 1,Configuration
CATALOG = 'fins_genai'
SCHEMA = 'classic_ml'
TABLE = f'{CATALOG}.{SCHEMA}.covertype'
# Scratch location for the one-time parquet upload in the setup step
VOLUME_DIR = f'/Volumes/{CATALOG}/{SCHEMA}/data_examples/covertype'
UC_MODEL_NAME = f'{CATALOG}.{SCHEMA}.covertype_xgb_optuna'

N_TRIALS = 40
TARGET_COL = 'Cover_Type'

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup: save Covertype as a Unity Catalog table
# MAGIC
# MAGIC Runs once — skipped if the table already exists. `fetch_covtype` downloads ~11 MB, so the
# MAGIC notebook needs internet access for this step. The data is written to a UC Volume as parquet
# MAGIC and registered as a Delta table with SQL, which keeps the upload out of the Spark Connect
# MAGIC request.

# COMMAND ----------

# DBTITLE 1,Create the training table (one time)
import os

import numpy as np

if not spark.catalog.tableExists(TABLE):
    from sklearn.datasets import fetch_covtype

    pdf = fetch_covtype(as_frame=True, data_home='/tmp/sklearn_data').frame
    # Every Covertype column is integer-valued
    pdf = pdf.astype(np.int32)

    os.makedirs(VOLUME_DIR, exist_ok=True)
    pdf.to_parquet(f'{VOLUME_DIR}/covertype.parquet', index=False)
    spark.sql(f"CREATE TABLE {TABLE} AS SELECT * FROM parquet.`{VOLUME_DIR}/covertype.parquet`")
    print(f"Created {TABLE}: {len(pdf):,} rows")
else:
    print(f"{TABLE} already exists")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Load and split
# MAGIC
# MAGIC The table is ~75 MB, so a single `toPandas()` over Spark Connect is enough. The label is
# MAGIC encoded to `0..k-1` (XGBoost's multiclass format), and the data is split 70 / 15 / 15:
# MAGIC
# MAGIC * **train** — fit each trial
# MAGIC * **val** — score trials and drive early stopping
# MAGIC * **test** — touched once, to evaluate the final model

# COMMAND ----------

# DBTITLE 1,Read via Spark Connect and split train/val/test
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

pdf = spark.read.table(TABLE).toPandas()

feature_cols = [c for c in pdf.columns if c != TARGET_COL]
X = pdf[feature_cols].astype(np.float32)
label_enc = LabelEncoder()
y = label_enc.fit_transform(pdf[TARGET_COL]).astype(np.int32)
num_class = len(label_enc.classes_)

X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)

print(f"{len(feature_cols)} features, {num_class} classes: {list(label_enc.classes_)}")
print(f"train {len(X_train):,} | val {len(X_val):,} | test {len(X_test):,}")

# COMMAND ----------

# DBTITLE 1,Detect GPUs and set up MLflow
import cupy as cp
import mlflow

N_GPUS = cp.cuda.runtime.getDeviceCount()
NTHREAD_PER_TRIAL = max(1, os.cpu_count() // N_GPUS)
for i in range(N_GPUS):
    props = cp.cuda.runtime.getDeviceProperties(i)
    print(f"cuda:{i} {props['name'].decode()} {props['totalGlobalMem'] / 1e9:.1f} GB")

current_user = spark.sql('SELECT current_user()').first()[0]
mlflow.set_registry_uri('databricks-uc')
mlflow.set_experiment(f'/Users/{current_user}/covertype_xgb_optuna')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Tune: one Optuna trial per GPU
# MAGIC
# MAGIC * `gpu_pool` holds the GPU ids. A trial takes one, copies the data to that GPU as cupy
# MAGIC   arrays, trains on `cuda:<id>`, and returns the id in `finally` — even if the trial fails.
# MAGIC * `QuantileDMatrix` builds XGBoost's compressed histogram input directly on the GPU; the val
# MAGIC   matrix uses `ref=dtrain` so it shares the training bin edges (and must be given the same
# MAGIC   `max_bin`, or XGBoost raises "Inconsistent `max_bin`").
# MAGIC * Early stopping on val picks the number of boosting rounds, so `n_estimators` is not tuned —
# MAGIC   the best round count is saved on the trial and reused for the final model.
# MAGIC * The study is created with `direction='maximize'` because the objective returns accuracy
# MAGIC   (Optuna's default is minimize).
# MAGIC * Each trial is logged as a nested MLflow run. MLflow tracks the active run per thread, so
# MAGIC   trial threads pass the parent explicitly with `parent_run_id`.

# COMMAND ----------

# DBTITLE 1,Multi-GPU Optuna search
import gc
import queue

import optuna
import xgboost as xgb
from optuna.samplers import TPESampler

gpu_pool = queue.Queue()
for i in range(N_GPUS):
    gpu_pool.put(i)


def run_trial(trial, gpu_id, parent_run_id):
    params = {
        'device': f'cuda:{gpu_id}',
        'tree_method': 'hist',
        'objective': 'multi:softmax',
        'num_class': num_class,
        'eval_metric': 'mlogloss',
        'nthread': NTHREAD_PER_TRIAL,
        'max_depth': trial.suggest_int('max_depth', 4, 14),
        'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'max_bin': trial.suggest_categorical('max_bin', [128, 256]),
    }

    with cp.cuda.Device(gpu_id):
        dtrain = xgb.QuantileDMatrix(cp.asarray(X_train.values), cp.asarray(y_train), max_bin=params['max_bin'])
        dval = xgb.QuantileDMatrix(cp.asarray(X_val.values), cp.asarray(y_val), max_bin=params['max_bin'], ref=dtrain)

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=2000,
        evals=[(dval, 'val')],
        early_stopping_rounds=30,
        verbose_eval=False,
    )
    val_accuracy = float((model.predict(dval, iteration_range=(0, model.best_iteration + 1)) == y_val).mean())
    trial.set_user_attr('n_rounds', model.best_iteration + 1)

    with mlflow.start_run(run_name=f'trial_{trial.number}', parent_run_id=parent_run_id, nested=True):
        mlflow.log_params({**trial.params, 'gpu_id': gpu_id, 'n_rounds': model.best_iteration + 1})
        mlflow.log_metric('val_accuracy', val_accuracy)
    return val_accuracy


def make_objective(parent_run_id):
    def objective(trial):
        gpu_id = gpu_pool.get()
        try:
            return run_trial(trial, gpu_id, parent_run_id)
        finally:
            # Release this trial's GPU memory before the next trial lands on the same GPU
            gc.collect()
            with cp.cuda.Device(gpu_id):
                cp.get_default_memory_pool().free_all_blocks()
            gpu_pool.put(gpu_id)
    return objective


with mlflow.start_run(run_name='optuna_hpo') as parent_run:
    study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
    study.optimize(make_objective(parent_run.info.run_id), n_trials=N_TRIALS, n_jobs=N_GPUS)
    mlflow.log_params({f'best_{k}': v for k, v in study.best_params.items()})
    mlflow.log_metric('best_val_accuracy', study.best_value)

print(f"Best val accuracy: {study.best_value:.4f}")
print(f"Best params: {study.best_params}")
display(study.trials_dataframe().sort_values('value', ascending=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Train the final model with the best hyperparameters
# MAGIC
# MAGIC Retrain on **train + val** with the best params and the best trial's round count, then
# MAGIC evaluate once on the held-out **test** set.

# COMMAND ----------

# DBTITLE 1,Retrain on train+val and evaluate on test
import pandas as pd

best_params = {
    'device': 'cuda:0',
    'tree_method': 'hist',
    'objective': 'multi:softmax',
    'num_class': num_class,
    'eval_metric': 'mlogloss',
    'nthread': os.cpu_count(),
    **study.best_params,
}
n_rounds = study.best_trial.user_attrs['n_rounds']

X_full = pd.concat([X_train, X_val])
y_full = np.concatenate([y_train, y_val])

with cp.cuda.Device(0):
    dfull = xgb.QuantileDMatrix(cp.asarray(X_full.values), cp.asarray(y_full), max_bin=best_params['max_bin'])
    dtest = xgb.QuantileDMatrix(cp.asarray(X_test.values), cp.asarray(y_test), max_bin=best_params['max_bin'], ref=dfull)

final_model = xgb.train(best_params, dfull, num_boost_round=n_rounds, evals=[(dtest, 'test')], verbose_eval=100)
test_accuracy = float((final_model.predict(dtest) == y_test).mean())
print(f"Test accuracy: {test_accuracy:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Log, register, and load the model from Unity Catalog
# MAGIC
# MAGIC The booster is switched to CPU before logging so it loads cleanly for batch scoring or
# MAGIC Model Serving on CPU. It is registered to Unity Catalog and tagged with the `champion` alias.

# COMMAND ----------

# DBTITLE 1,Register to Unity Catalog with the champion alias
from mlflow import MlflowClient
from mlflow.models import infer_signature

final_model.set_param({'device': 'cpu'})
input_example = X_test.head(5)

with mlflow.start_run(run_name='final_model'):
    mlflow.log_params({**study.best_params, 'n_rounds': n_rounds})
    mlflow.log_metrics({'test_accuracy': test_accuracy, 'best_val_accuracy': study.best_value})
    # Predictions are encoded class indices — keep the mapping back to the original labels
    mlflow.log_dict({'classes': [int(c) for c in label_enc.classes_]}, 'label_classes.json')
    info = mlflow.xgboost.log_model(
        final_model,
        name='model',
        signature=infer_signature(input_example, final_model.inplace_predict(input_example)),
        input_example=input_example,
        registered_model_name=UC_MODEL_NAME,
    )

client = MlflowClient(registry_uri='databricks-uc')
client.set_registered_model_alias(UC_MODEL_NAME, 'champion', info.registered_model_version)
print(f"Registered {UC_MODEL_NAME} v{info.registered_model_version} as @champion")

# COMMAND ----------

# DBTITLE 1,Load by alias and predict
loaded = mlflow.pyfunc.load_model(f'models:/{UC_MODEL_NAME}@champion')
preds = loaded.predict(X_test.head(10))
display(pd.DataFrame({
    'actual': label_enc.inverse_transform(y_test[:10]),
    'predicted': label_enc.inverse_transform(np.asarray(preds).astype(int)),
}))
