# Databricks notebook source
# MAGIC %pip install -U xgboost optuna cupy-cuda12x
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %md
# MAGIC ## XGBoost + Optuna on Serverless GPU (AI Runtime)
# MAGIC
# MAGIC End-to-end: read data → stage locally → multi-GPU hyperparameter search → retrain
# MAGIC the best model → evaluate on a held-out test set → register to Unity Catalog.
# MAGIC
# MAGIC ### Steps
# MAGIC
# MAGIC * Read the source data through **Spark Connect** (reads only — no Spark jobs run on GPUs)
# MAGIC * Pull it to the notebook in hash-partitioned chunks and stage train/val/test parquet on local disk
# MAGIC * Run Optuna **in the notebook process** with one thread per GPU; each trial borrows a GPU
# MAGIC   from a pool and streams parquet → `QuantileDMatrix` on that GPU
# MAGIC * Retrain on train+val with the best params, evaluate on test, log + register the model
# MAGIC
# MAGIC ### What changed vs. the classic-compute notebooks
# MAGIC
# MAGIC AI Runtime can read Delta/parquet through Spark Connect, but it does **not** run Spark
# MAGIC jobs on the GPU node. That rules out `MlflowSparkStudy` (trials are Spark tasks) and
# MAGIC `xgboost.spark` (training runs inside Spark jobs). So:
# MAGIC
# MAGIC * **Optuna is the controller, XGBoost the worker.** The study runs on the notebook's CPU;
# MAGIC   `study.optimize(n_jobs=N_GPUS)` runs trials in threads. XGBoost releases the GIL while
# MAGIC   training, so threads keep every GPU busy.
# MAGIC * **GPU assignment is a thread-safe queue**, not `TaskContext.partitionId()`. A trial takes a
# MAGIC   free GPU id, trains on `cuda:<id>`, frees its VRAM, and returns the id. Plain
# MAGIC   `device='cuda'` with `n_jobs>1` would pile every trial onto GPU 0.
# MAGIC * **Nothing is pickled or broadcast.** Threads share one process, so the objective can close
# MAGIC   over paths and label arrays freely.
# MAGIC * **Data larger than VRAM** is handled the same way as approach 2: a `DataIter` streams one
# MAGIC   parquet batch at a time to the GPU as cupy, and `QuantileDMatrix` keeps only the quantized
# MAGIC   representation (~1 byte/value at `max_bin=128`) in VRAM.

# COMMAND ----------

# DBTITLE 1,Configuration
# Source: a parquet directory on a UC Volume, or set SOURCE_TABLE to read a Delta table instead.
SOURCE_PATH = '/Volumes/fins_genai/classic_ml/data_examples/smaller_parquet'
SOURCE_TABLE = None  # e.g. 'fins_genai.classic_ml.my_training_table'
TARGET_COL = 'cat_01'

# Local staging area. Local disk is fastest for repeated reads; if the node's local disk is
# too small, point this at a UC Volume path (slower, but persistent across sessions).
STAGE_DIR = '/local_disk0/xgb_optuna_serverless'
FORCE_RESTAGE = False

# Number of Spark Connect round-trips used to pull the data. Each chunk is one
# toPandas() result, so size it to fit comfortably in host RAM (~1/N_CHUNKS of the data).
N_CHUNKS = 32

# Hash-bucket split (out of 1000): test [0, 150), val [150, 300), train [300, 1000)
TEST_BUCKETS, VAL_BUCKETS = 150, 150

N_TRIALS = 20
UC_MODEL_NAME = 'fins_genai.classic_ml.xgb_optuna_serverless_gpu'

# COMMAND ----------

# DBTITLE 1,Detect GPUs and set up MLflow
import os

import cupy as cp
import mlflow

N_GPUS = cp.cuda.runtime.getDeviceCount()
NTHREAD_PER_TRIAL = max(1, os.cpu_count() // N_GPUS)
for i in range(N_GPUS):
    props = cp.cuda.runtime.getDeviceProperties(i)
    print(f"cuda:{i} {props['name'].decode()} {props['totalGlobalMem'] / 1e9:.1f} GB")
print(f"{N_GPUS} GPU(s), {os.cpu_count()} CPU cores → nthread={NTHREAD_PER_TRIAL} per trial")

current_user = spark.sql('SELECT current_user()').first()[0]
EXPERIMENT_PATH = f'/Users/{current_user}/xgb_optuna_serverless_gpu'
mlflow.set_registry_uri('databricks-uc')
mlflow.set_experiment(EXPERIMENT_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Stage train/val/test on local disk
# MAGIC
# MAGIC Pulling ~67 GB through one `toPandas()` would hold the whole dataset in host RAM at
# MAGIC once. Instead, each row gets a deterministic hash bucket (`xxhash64` of all columns,
# MAGIC mod 1000) that serves two purposes:
# MAGIC
# MAGIC * `bucket % N_CHUNKS` splits the pull into `N_CHUNKS` independent Spark Connect queries,
# MAGIC   so host RAM holds only one chunk at a time.
# MAGIC * The bucket range assigns train/val/test — a random, reproducible ~70/15/15 split with
# MAGIC   no global shuffle.
# MAGIC
# MAGIC Features are cast to `float32` on the Spark side (what XGBoost consumes on GPU anyway,
# MAGIC and half the transfer size of int64). The label is encoded to `0..k-1`.

# COMMAND ----------

# DBTITLE 1,Pull data via Spark Connect and stage parquet
import gc
import glob
import json

import numpy as np
import pyspark.sql.functions as F

src = spark.read.table(SOURCE_TABLE) if SOURCE_TABLE else spark.read.parquet(SOURCE_PATH)
feature_cols = [c for c in src.columns if c not in (TARGET_COL, '_rescued_data')]

# Small aggregate query: the label classes, used to encode the target to 0..k-1
classes = sorted(r[0] for r in src.select(TARGET_COL).distinct().collect())
classes_arr = np.array(classes)
num_class = len(classes)
print(f"{len(feature_cols)} features, {num_class} classes: {classes}")

marker = f'{STAGE_DIR}/_SUCCESS'
if FORCE_RESTAGE or not os.path.exists(marker):
    for split in ('train', 'val', 'test'):
        os.makedirs(f'{STAGE_DIR}/{split}', exist_ok=True)
        for f in glob.glob(f'{STAGE_DIR}/{split}/*.parquet'):
            os.remove(f)

    bucketed = src.select(
        *[F.col(c).cast('float').alias(c) for c in feature_cols],
        F.col(TARGET_COL),
        F.pmod(F.xxhash64(*feature_cols, TARGET_COL), F.lit(1000)).alias('_bucket'),
    )

    for i in range(N_CHUNKS):
        pdf = bucketed.where(F.col('_bucket') % N_CHUNKS == i).toPandas()
        pdf['label'] = np.searchsorted(classes_arr, pdf.pop(TARGET_COL).to_numpy()).astype(np.int32)
        bucket = pdf.pop('_bucket').to_numpy()
        splits = {
            'test': bucket < TEST_BUCKETS,
            'val': (bucket >= TEST_BUCKETS) & (bucket < TEST_BUCKETS + VAL_BUCKETS),
            'train': bucket >= TEST_BUCKETS + VAL_BUCKETS,
        }
        for split, mask in splits.items():
            pdf[mask].to_parquet(
                f'{STAGE_DIR}/{split}/part-{i:04d}.parquet',
                engine='pyarrow', index=False, row_group_size=1_000_000,
            )
        print(f"chunk {i + 1}/{N_CHUNKS}: {len(pdf):,} rows")
        del pdf
        gc.collect()

    with open(marker, 'w') as f:
        json.dump({'feature_cols': feature_cols, 'classes': classes}, f)
else:
    print(f"Reusing staged data in {STAGE_DIR} (set FORCE_RESTAGE=True to rebuild)")

TRAIN_FILES = sorted(glob.glob(f'{STAGE_DIR}/train/*.parquet'))
VAL_FILES = sorted(glob.glob(f'{STAGE_DIR}/val/*.parquet'))
TEST_FILES = sorted(glob.glob(f'{STAGE_DIR}/test/*.parquet'))

# COMMAND ----------

# DBTITLE 1,Streaming parquet → GPU DataIter
import pyarrow.dataset as ds
import xgboost as xgb


class ParquetIter(xgb.DataIter):
    """Stream staged parquet batches to one GPU, a batch at a time.

    Peak VRAM during QuantileDMatrix construction is one raw batch plus the
    growing quantized matrix — never the full dataset.
    """

    def __init__(self, files, gpu_id, batch_rows=1_000_000):
        self.files = files
        self.gpu_id = gpu_id
        self.batch_rows = batch_rows
        self._batches = None
        super().__init__()

    def reset(self):
        self._batches = ds.dataset(self.files, format='parquet').to_batches(
            batch_size=self.batch_rows, columns=feature_cols + ['label'],
        )

    def next(self, input_data):
        if self._batches is None:
            self.reset()
        batch = next(self._batches, None)
        if batch is None:
            return 0
        pdf = batch.to_pandas()
        # XGBoost's GPU quantile sketch needs on-device input, so each batch goes to
        # this iterator's GPU as cupy
        with cp.cuda.Device(self.gpu_id):
            X = cp.asarray(pdf[feature_cols].to_numpy(dtype=np.float32))
            y = cp.asarray(pdf['label'].to_numpy())
        input_data(data=X, label=y)
        return 1


def read_labels(files):
    return ds.dataset(files, format='parquet').to_table(columns=['label'])['label'].to_numpy()


# Labels are small (4 bytes/row) — load once and share across trial threads
y_val = read_labels(VAL_FILES)
y_test = read_labels(TEST_FILES)
print(f"val: {len(y_val):,} rows, test: {len(y_test):,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Hyperparameter search: one Optuna thread per GPU
# MAGIC
# MAGIC * `study.optimize(n_jobs=N_GPUS)` runs trials in a thread pool inside this process.
# MAGIC * Each trial takes a GPU id from `gpu_pool`; with `n_jobs == N_GPUS` a GPU is always free.
# MAGIC   The `finally` block frees that GPU's VRAM and returns the id, even if the trial fails.
# MAGIC * Trials are scored on the **val** split; the **test** split is only used once, for the
# MAGIC   final model.
# MAGIC * `catch=(XGBoostError,)` marks a trial that runs out of GPU memory as failed instead of
# MAGIC   stopping the whole study.
# MAGIC * Each trial is logged as a nested MLflow run. The fluent run stack is thread-local, so the
# MAGIC   parent is passed explicitly with `parent_run_id`.

# COMMAND ----------

# DBTITLE 1,Optuna + XGBoost multi-GPU search
import queue
import time

import optuna
from optuna.samplers import TPESampler

gpu_pool = queue.Queue()
for i in range(N_GPUS):
    gpu_pool.put(i)


def run_trial(trial, gpu_id, parent_run_id):
    max_bin = trial.suggest_categorical('max_bin', [64, 128])
    params = {
        'device': f'cuda:{gpu_id}',
        'tree_method': 'hist',
        'objective': 'multi:softmax',
        'num_class': num_class,
        'eval_metric': 'mlogloss',
        'nthread': NTHREAD_PER_TRIAL,
        'max_depth': trial.suggest_int('max_depth', 4, 12),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'max_bin': max_bin,
        'grow_policy': trial.suggest_categorical('grow_policy', ['depthwise', 'lossguide']),
    }
    n_rounds = trial.suggest_int('n_rounds', 100, 500)

    start = time.time()
    dtrain = xgb.QuantileDMatrix(ParquetIter(TRAIN_FILES, gpu_id), max_bin=max_bin)
    # ref=dtrain so the val set reuses the training bin edges
    dval = xgb.QuantileDMatrix(ParquetIter(VAL_FILES, gpu_id), max_bin=max_bin, ref=dtrain)

    model = xgb.train(params, dtrain, num_boost_round=n_rounds, verbose_eval=False)
    val_accuracy = float((model.predict(dval) == y_val).mean())

    with mlflow.start_run(run_name=f'trial_{trial.number}', parent_run_id=parent_run_id, nested=True):
        mlflow.log_params({**trial.params, 'gpu_id': gpu_id})
        mlflow.log_metrics({'val_accuracy': val_accuracy, 'trial_seconds': time.time() - start})
    return val_accuracy


def make_objective(parent_run_id):
    def objective(trial):
        gpu_id = gpu_pool.get()
        try:
            return run_trial(trial, gpu_id, parent_run_id)
        finally:
            # run_trial's matrices and booster are out of scope now — release their VRAM
            # before the next trial lands on this GPU
            gc.collect()
            with cp.cuda.Device(gpu_id):
                cp.get_default_memory_pool().free_all_blocks()
            gpu_pool.put(gpu_id)
    return objective


with mlflow.start_run(run_name='optuna_hpo') as parent_run:
    study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
    study.optimize(
        make_objective(parent_run.info.run_id),
        n_trials=N_TRIALS,
        n_jobs=N_GPUS,
        catch=(xgb.core.XGBoostError,),
    )
    mlflow.log_params({f'best_{k}': v for k, v in study.best_params.items()})
    mlflow.log_metric('best_val_accuracy', study.best_value)

print(f"\nBest val accuracy: {study.best_value:.4f}")
print(f"Best params: {study.best_params}")
display(study.trials_dataframe())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Train the final model with the best hyperparameters
# MAGIC
# MAGIC Retrain on **train + val** (val is no longer needed for model selection), evaluate once on
# MAGIC the untouched **test** split, then log the booster and register it to Unity Catalog with
# MAGIC the `champion` alias.

# COMMAND ----------

# DBTITLE 1,Retrain, evaluate on test, register to UC
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

best = dict(study.best_params)
n_rounds = best.pop('n_rounds')
final_params = {
    'device': 'cuda:0',
    'tree_method': 'hist',
    'objective': 'multi:softmax',
    'num_class': num_class,
    'eval_metric': 'mlogloss',
    'nthread': os.cpu_count(),
    **best,
}

with mlflow.start_run(run_name='final_model') as final_run:
    dtrain = xgb.QuantileDMatrix(ParquetIter(TRAIN_FILES + VAL_FILES, 0), max_bin=best['max_bin'])
    dtest = xgb.QuantileDMatrix(ParquetIter(TEST_FILES, 0), max_bin=best['max_bin'], ref=dtrain)

    final_model = xgb.train(
        final_params,
        dtrain,
        num_boost_round=n_rounds,
        evals=[(dtrain, 'train'), (dtest, 'test')],
        verbose_eval=50,
    )
    test_accuracy = float((final_model.predict(dtest) == y_test).mean())
    print(f"\nFinal test accuracy: {test_accuracy:.4f}")

    mlflow.log_params({**best, 'n_rounds': n_rounds})
    mlflow.log_metrics({'test_accuracy': test_accuracy, 'best_val_accuracy': study.best_value})
    # Predictions are encoded class indices — keep the mapping back to the original labels
    mlflow.log_dict({'classes': [int(c) for c in classes]}, 'label_classes.json')

    input_example = ds.dataset(TEST_FILES[:1], format='parquet').head(5, columns=feature_cols).to_pandas()
    signature = infer_signature(input_example, final_model.inplace_predict(input_example))
    info = mlflow.xgboost.log_model(
        final_model,
        name='model',
        signature=signature,
        input_example=input_example,
        registered_model_name=UC_MODEL_NAME,
    )

client = MlflowClient(registry_uri='databricks-uc')
client.set_registered_model_alias(UC_MODEL_NAME, 'champion', info.registered_model_version)
print(f"Registered {UC_MODEL_NAME} v{info.registered_model_version} as @champion")
