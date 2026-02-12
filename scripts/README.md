# Scripts

## [Generate an Evaluation Dataset](./generate_eval_dataset.py)

You can generate an evaluation dataset by running the following script:

```sh
uv run scripts/generate_eval_dataset.py
```

The dataset will be saved to the MLflow experiment you have configured in your environment under the name `nps_agent_validation_dataset`.

## [Run Inner Loop Evaluation](./inner_loop_evals.py)

You can run inner loop evaluation by running the following script:

```sh
uv run scripts/inner_loop_evals.py
```

This will run the agent against all the test cases provided in the `nps_agent_validation_dataset` dataset. 

The results and traces of the evaluations will be saved to the MLflow experiment you have configured in your environment.
