# EMBER federated malware detection (Flower + FedProx)

Federated training of an MLP on [EMBER 2018](https://github.com/elastic/ember) (2,381 static PE features)
using Flower's built-in `FedProx` strategy. Clients run as **Windows Docker containers**, each seeing only
its own data partition.

```
emberfl/
  task.py         model (MLP), local training with the FedProx proximal term, evaluation
  data.py         partition loading, standardisation, fast in-memory batch loader
  metrics.py      accuracy, ROC-AUC, TPR @ 0.1% / 1% FPR
  client_app.py   Flower ClientApp  (@app.train / @app.evaluate)
  server_app.py   Flower ServerApp  (FedProx + global eval on the EMBER test set)
scripts/
  partition_data.py        EMBER .dat  ->  per-client folders (iid or Dirichlet non-iid) + test folder
  centralized_baseline.py  upper-bound baseline on the union of the partitions
docker/Dockerfile.windows  deps-only image (app code is shipped by `flwr run`)
docker-compose.yml         SuperLink + 3 SuperNodes (Windows containers)
flwr-config.example.toml   SuperLink connections for the `flwr` CLI (simulation + docker deployment)
tests/test_task.py         FedProx proximal-term sanity tests
```

## 1. Setup
```powershell
python -m venv .venv ; .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## 2. Data
1. Download EMBER 2018 and vectorise it (needs the `ember` package; if it is painful on Windows, vectorise on
   Linux/WSL - the resulting `.dat` files are portable):
   ```python
   import ember; ember.create_vectorized_features("D:/ember2018")   # -> X_train.dat, y_train.dat, X_test.dat, y_test.dat
   ```
2. Partition:
   ```powershell
   python scripts/partition_data.py --ember-dir D:/ember2018 --out data --num-clients 3 --partition dirichlet --alpha 0.5
   # quick dev subset:  add  --max-per-client 20000 --max-test 20000
   ```

## 3. Run
Recent Flower versions keep SuperLink connections in the Flower config file, not in `pyproject.toml`.
Append the tables from `flwr-config.example.toml` to `%USERPROFILE%\.flwr\config.toml`
(created by the `flwr` CLI on first use), then check with `flwr config ls`.

**Simulation** (single process, fastest for iterating):
```powershell
flwr run . local-simulation --stream
flwr run . local-simulation --stream --run-config "proximal-mu=0.1 num-server-rounds=10"   # override
```
**Docker deployment** (Windows containers):
```powershell
docker compose build
docker compose up -d
flwr run . local-deployment --stream
```
The final global model is written to `outputs/final_model.pt`.

## Things to know / decide
- **FedProx needs a gradient-trained model**, hence an MLP (not LightGBM/XGBoost). `proximal-mu = 0` equals FedAvg;
  sweep it (e.g. 0, 0.001, 0.01, 0.1, 1) against a Dirichlet `--alpha` sweep to show where FedProx helps.
- **Windows vs Linux containers**: one Docker engine runs one kind at a time. This skeleton puts everything
  (SuperLink too) in Windows containers. The base image tag must match your host Windows build.
- **Standardisation uses global statistics** computed in `partition_data.py`: convenient, but a mild leak of
  global info. For a strict FL setup, replace with per-client scaling or federated statistics.
- **Per-round metrics** are logged by Flower but not yet saved (TODO in `server_app.py`).
- **Verification status**: checked against Flower 1.42 (imports, `FedProx`/`start` signatures, CLI flags,
  `pyproject.toml` validation) and the partition script on synthetic EMBER-format files. **Not run end to end**:
  the PyTorch parts (`tests/`, simulation) and the Windows containers were not executed where this was generated.
  Flower's API moves quickly; if something differs in your version, compare with
  `flwr new @flwrlabs/quickstart-pytorch`.
- Natural next steps: temporal/vendor-based partitions, secure aggregation or DP, TLS (`--insecure` is dev-only),
  per-client class-weighting for imbalanced partitions.
