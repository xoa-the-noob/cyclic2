import warnings
import numpy as np
import xgboost as xgb
from flwr.common import Context, Message, RecordDict
from flwr.common.config import unflatten_dict
from flwr.common.record import ArrayRecord, MetricRecord
from flwr.client import ClientApp
from quickstart_xgboost.task import load_data, replace_keys

warnings.filterwarnings("ignore", category=UserWarning)
app = ClientApp()

@app.train()
def train(msg: Message, context: Context) -> Message:
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    
    # Load data including original scale labels
    train_dm, _, y_train_orig, _, num_train, _ = load_data(partition_id, num_partitions)

    num_local_round = context.run_config["local-epochs"]
    cfg = replace_keys(unflatten_dict(context.run_config))
    params = cfg["params"]

    global_round = msg.content.get("config", {}).get("server-round", 0)
    model_bytes = msg.content["arrays"]["0"].numpy().tobytes()

    if len(model_bytes) == 0:
        bst = xgb.train(params, train_dm, num_boost_round=num_local_round)
    else:
        bst = xgb.Booster(params=params)
        bst.load_model(bytearray(model_bytes))
        for _ in range(num_local_round):
            bst.update(train_dm, bst.num_boosted_rounds())

    # 🔹 INVERSE LOG MAE (Training)
    # Predict in log-space, then transform back to original wheat units
    train_pred_orig = np.expm1(bst.predict(train_dm))
    train_mae = float(np.mean(np.abs(train_pred_orig - y_train_orig)))
    
    print(f"[Client {partition_id}] Round {global_round} | Train MAE = {train_mae:.2f} | n = {num_train}")

    model_np = np.frombuffer(bst.save_raw("json"), dtype=np.uint8)
    return Message(
        content=RecordDict({
            "arrays": ArrayRecord([model_np]),
            "metrics": MetricRecord({"num-examples": num_train, "mae": train_mae})
        }),
        reply_to=msg
    )

@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    _, valid_dm, _, y_val_orig, _, num_val = load_data(partition_id, num_partitions)

    cfg = replace_keys(unflatten_dict(context.run_config))
    global_round = msg.content.get("config", {}).get("server-round", 0)

    bst = xgb.Booster(params=cfg["params"])
    bst.load_model(bytearray(msg.content["arrays"]["0"].numpy().tobytes()))

    # 🔹 INVERSE LOG MAE (Validation)
    val_pred_orig = np.expm1(bst.predict(valid_dm))
    val_mae = float(np.mean(np.abs(val_pred_orig - y_val_orig)))

    print(f"[Client {partition_id}] Round {global_round} | Val MAE = {val_mae:.2f} | n = {num_val}")

    return Message(
        content=RecordDict({
            "metrics": MetricRecord({"mae": val_mae, "num-examples": num_val})
        }),
        reply_to=msg
    )