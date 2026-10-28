"""Flower ClientApp: local FedProx training + local validation."""
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from emberfl.data import load_client_data
from emberfl.task import MalwareMLP, evaluate as evaluate_fn, get_device, train as train_fn

app = ClientApp()


def _load_global(msg: Message) -> MalwareMLP:
    model = MalwareMLP()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    return model


@app.train()
def train(msg: Message, context: Context) -> Message:
    cfg = context.run_config
    model = _load_global(msg)
    train_loader, _ = load_client_data(context, int(cfg["batch-size"]))

    server_cfg = msg.content["config"]
    lr = float(server_cfg.get("lr", cfg["lr"]))
    mu = float(server_cfg.get("proximal-mu", 0.0))  # injected by the FedProx strategy

    loss = train_fn(model, train_loader, int(cfg["local-epochs"]), lr, get_device(), proximal_mu=mu)

    content = RecordDict({
        "arrays": ArrayRecord(model.state_dict()),
        "metrics": MetricRecord({"train_loss": loss, "num-examples": train_loader.num_examples}),
    })
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    model = _load_global(msg)
    _, val_loader = load_client_data(context, int(context.run_config["batch-size"]))
    loss, m = evaluate_fn(model, val_loader, get_device())
    metrics = {"eval_loss": loss, **{f"eval_{k}": v for k, v in m.items()},
               "num-examples": val_loader.num_examples}
    content = RecordDict({"metrics": MetricRecord(metrics)})
    return Message(content=content, reply_to=msg)
