import numpy as np
import xgboost as xgb
from flwr.common import Context
from flwr.common.config import unflatten_dict
from flwr.server import ServerApp
from flwr.common.record import ArrayRecord
from flwr.serverapp.strategy import FedXgbCyclic
from quickstart_xgboost.task import replace_keys

class RoundInjectedStrategy(FedXgbCyclic):
    def _inject_round(self, obj, server_round):
        if hasattr(obj, "content"):
            obj.content.setdefault("config", {})
            obj.content["config"]["server-round"] = server_round
            return obj
        if isinstance(obj, list):
            for item in obj:
                if isinstance(item, tuple):
                    item[1].content.setdefault("config", {})
                    item[1].content["config"]["server-round"] = server_round
                elif hasattr(item, "content"):
                    item.content.setdefault("config", {})
                    item.content["config"]["server-round"] = server_round
            return obj
        return obj

    def configure_train(self, server_round, parameters, client_manager, context):
        instr = super().configure_train(server_round, parameters, client_manager, context)
        return self._inject_round(instr, server_round)

    def configure_evaluate(self, server_round, parameters, client_manager, context):
        instr = super().configure_evaluate(server_round, parameters, client_manager, context)
        return self._inject_round(instr, server_round)

app = ServerApp()

@app.main()
def main(grid, context: Context) -> None:
    cfg = replace_keys(unflatten_dict(context.run_config))
    
    # We use Cyclic to pass the model baton-style between farms
    strategy = RoundInjectedStrategy(fraction_train=1.0, fraction_evaluate=1.0)

    result = strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord([np.frombuffer(b"", dtype=np.uint8)]),
        num_rounds=context.run_config["num-server-rounds"],
    )

    bst = xgb.Booster(params=cfg["params"])
    bst.load_model(bytearray(result.arrays["0"].numpy().tobytes()))
    print("\nTraining Complete. Saving final model...")
    bst.save_model("final_model_log_transformed.json")