"""Flower ServerApp: FedProx strategy + optional global evaluation on the EMBER test set."""
import os
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedProx

from emberfl.data import load_test_loader
from emberfl.task import MalwareMLP, evaluate as evaluate_fn, get_device

app = ServerApp()


def make_global_evaluate(context: Context):
    """Returns evaluate_fn(server_round, arrays) -> MetricRecord, or None if no test set mounted."""
    loader = load_test_loader(context)
    if loader is None:
        return None

    def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        model = MalwareMLP()
        model.load_state_dict(arrays.to_torch_state_dict())
        loss, m = evaluate_fn(model, loader, get_device())
        return MetricRecord({"loss": loss, **m})

    return global_evaluate


@app.main()
def main(grid: Grid, context: Context) -> None:
    cfg = context.run_config
    arrays = ArrayRecord(MalwareMLP().state_dict())

    strategy = FedProx(
        fraction_train=float(cfg["fraction-train"]),
        fraction_evaluate=float(cfg["fraction-evaluate"]),
        min_train_nodes=int(cfg["min-nodes"]),
        min_evaluate_nodes=int(cfg["min-nodes"]),
        min_available_nodes=int(cfg["min-nodes"]),
        proximal_mu=float(cfg["proximal-mu"]),
    )

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": float(cfg["lr"])}),
        num_rounds=int(cfg["num-server-rounds"]),
        evaluate_fn=make_global_evaluate(context),
    )

    out = Path(os.environ.get("EMBERFL_OUTPUT_DIR", cfg["output-dir"]))
    out.mkdir(parents=True, exist_ok=True)
    torch.save(result.arrays.to_torch_state_dict(), out / "final_model.pt")
    # TODO: persist per-round metrics from `result` (JSON/CSV) for plotting.
