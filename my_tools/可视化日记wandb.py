# 命令行使用 wandb sync wandb/offline-run-20231201_120000-abcdefghijklmnopqrstuv/

import wandb
import pandas as pd

api = wandb.Api()
run = api.run("<entity>/<project>/<run_id>")
history = run.history()
df = pd.DataFrame(history)
df.to_csv("metrics.csv")