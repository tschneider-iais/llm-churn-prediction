from pathlib import Path
import xgboost
from openai import OpenAI
from sklearn.metrics import classification_report, f1_score
import pandas as pd
from sklearn_extra.cluster import KMedoids
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import numpy as np
import string
import random

import dataset


FEATURE_EXPLANATIONS = {
    "n_sessions": "Number of sessions during the observation period",
    "total_active_mins": "Total active playtime across sessions (minutes)",
    "kill_counter": "Number of times the player used kill (reset to spawn)",
    "rescue_counter": "Number of times the player used rescue (reset to last platform)",
    "messages": "Number of in-game chat messages sent",
    "short_finishes": "How many times a player finished a short map (low time commitment)",
    "medium_finish": "Number of medium maps completed (moderate time commitment)",
    "long_finish": "Number of long maps completed (high time commitment)",
    "gap_before_first_session_days": "How long the gap between start of observation period and first session is (in days)",
    "longest_session_gap_days": "Maximum gap between sessions (days)",
    "avg_session_gap_days": "How long the gap in between sessions is on average (in days)",
    "gap_after_last_session_days": "Gap after the final session (days)",
    "total_duration_mins": "Total playtime across sessions, also including non-active playtime / AFK (in minutes)",
    "active_ratio": "Ratio of active and non-active playtime",
    "avg_session_duration_mins": "Average session duration per session (in minutes)",
    "avg_active_mins": "Average active playtime per session (minutes)",
    "avg_active_ratio": "Average active ratio per session",
    "var_active_mins": "Variance of active playtime across sessions (minutes)",
    "min_session_duration_mins": "Minimum session duration (in minutes)",
    "max_session_duration_mins": "Maximum session duration (minutes)",
    "avg_session_start_hour": "Average session start time in hours (e.g. 13.5 = 13:30PM)",
    "var_session_start_hour": "Variance of session start times (hours)",
    "active_playtime_change": "Trend of active playtime change; 1 if increasing, -1 if decreasing, 0 if constant or single session",
    "days_since_first_seen": "Days since first recorded session",
}


class ChatGPTWrapper:
    def __init__(self, client, model: str, temperature: float):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.history = []

    def prompt(self, instruction_text: str, input_text: str, correct_label=None):
        response = self.client.responses.create(
            model=self.model,
            input=input_text,
            instructions=instruction_text,
            temperature=self.temperature,
        )

        # parse predicted label
        full_text = response.output_text.strip()
        last_line = full_text.splitlines()[-1].lower()
        if "churn" in last_line:
            predicted_label = 1
        elif "return" in last_line:
            predicted_label = 0
        else:
            return ValueError("invalid GPT response")

        self.history.append(
            {
                "instruction": instruction_text,
                "input": input_text,
                "response_text": full_text,
                "predicted_label": predicted_label,
                "correct_label": correct_label,
                "input_tokens": response.usage.input_tokens,
                "cached_tokens": response.usage.input_tokens_details.cached_tokens,
                "output_tokens": response.usage.output_tokens,
                "cost": self._calculate_cost(response),
            }
        )
        return predicted_label

    def print_stats(self):
        total_input_tokens = sum(r["input_tokens"] for r in self.history)
        total_cached_tokens = sum(r["cached_tokens"] for r in self.history)
        total_output_tokens = sum(r["output_tokens"] for r in self.history)
        total_cost = sum(r["cost"] for r in self.history)

        print("== ChatGPT Session Stats ==")
        print(f"Total requests: {len(self.history)}")
        print(f"Total input tokens: {total_input_tokens}")
        print(f"Total cached tokens: {total_cached_tokens}")
        print(f"Total output tokens: {total_output_tokens}")
        print(f"Total cost (USD): {total_cost:.4f}")

    def _calculate_cost(self, response):
        input_cost_per_token = 2.00 / 1_000_000
        cached_input_cost_per_token = 0.50 / 1_000_000
        output_cost_per_token = 8.00 / 1_000_000

        uncached_tokens = (
            response.usage.input_tokens
            - response.usage.input_tokens_details.cached_tokens
        )
        return (
            uncached_tokens * input_cost_per_token
            + response.usage.input_tokens_details.cached_tokens
            * cached_input_cost_per_token
            + response.usage.output_tokens * output_cost_per_token
        )

    def dump_history(self, path: Path):
        """Dump self.history to txt file"""

        keys = [
            "instruction",
            "input",
            "response_text",
            "predicted_label",
            "correct_label",
            "input_tokens",
            "cached_tokens",
            "output_tokens",
            "cost",
        ]
        with open(path, "w", encoding="utf-8") as f:
            for i, item in enumerate(self.history, 1):
                f.write(f"### Turn {i}\n")
                for k in keys:
                    f.write(f"{k}: {item.get(k)}\n")
                f.write("---\n")


def format_churn_sample(churn_sample, selected_features):
    out = ""
    for feature, value in churn_sample.items():
        if feature not in selected_features:
            continue
        if isinstance(value, (int, np.integer)) or (
            isinstance(value, (float, np.floating)) and value.is_integer()
        ):
            out += f"{feature}={int(value)}\n"
        else:
            out += f"{feature}={float(value):.2f}\n"
    return out


def format_prototypes_for_prompt(prototypes: dict, selected_features):
    parts = []
    for label, samples in prototypes.items():
        for i, sample in enumerate(samples):
            sample = {k: v for k, v in sample.items() if k in selected_features}
            parts.append(
                f"# Example: {label} #{i+1}\n{format_churn_sample(sample, selected_features)}\nCorrect Response: '{label}'\n"
            )
    return "\n".join(parts)


def get_feature_analysis(X, selected_features):
    desc = X[selected_features].describe().T.round(2)
    return "## Features Statistical Analysis\n" + desc.to_string() + "\n"


def get_feature_explanation(selected_features):
    max_len = max(map(len, selected_features))
    explanation = "## Feature Explanation\n"
    for feat in selected_features:
        explanation += f"{feat:<{max_len}}: {FEATURE_EXPLANATIONS[feat]}\n"
    return explanation


def get_prompt_instruction(
    observation_days,
    churn_days,
    example_string,
    selected_features,
    X_train,
    y_train,
    claim_balanced_dataset: bool | None,
    claim_features_ordered: bool,
    provide_feature_analysis: bool,
    provide_feature_explanation: bool,
    reasoning: bool,
):
    churn_percent = round(y_train.mean() * 100)

    # claim that dataset is balanced or imbalanced, or None
    if claim_balanced_dataset is None:
        dataset_info_string = ""
    elif claim_balanced_dataset:
        dataset_info_string = "\n#Dataset\nThe dataset is balanced, so 50% of the samples are churning and 50% of the samples are returning."
    else:
        dataset_info_string = f"\nDataset\nThe dataset is imbalanced, approximately {churn_percent}% of the samples are true and {100 - churn_percent}% of the samples are false. Your main priority is to to correctly classify false samples, especially since there are fewer of them."

    response_type_string = (
        'First, write one short sentence describing the available data. Then compare the data to the examples. Then come up with a final prediction and explaining your decision.\nThen *on a new line* respond only with a single Word: "Churning" or "Returning", depending on your decision.'
        if reasoning
        else 'Respond only with a single Word: "Churning" or "Returning", depending on your decision.'
    )

    feature_order_string = (
        "The Features of the user behaviour data are ordered by significance with respect to player churning behaviour."
        if claim_features_ordered
        else ""
    )

    return f"""
# Identity
You are a video game player analytic specialist.
You are an expert at determining whether a player will churn or return to a game, based on user behaviour data.

# Instructions
You will be provided user behaviour data of the game DDRaceNetwork (DDNet) from an observation period of {observation_days} days.
Your task is to predict whether the same player will return in the following {churn_days} days.
{feature_order_string}
{response_type_string}
{dataset_info_string}

{get_feature_analysis(X_train, selected_features) if provide_feature_analysis else ''}
{get_feature_explanation(selected_features) if provide_feature_explanation else ''}
{example_string}
"""


def get_prompt_input(sample_formated: str, reasoning: bool):
    input_text = "# User Behaviour Data\n" + sample_formated

    if reasoning:
        input_text += "\nAnalyze all given information and first give a *brief reasoning*, then on a new line output 'Churning' or 'Returning' exactly."
    else:
        input_text += "\nAnalyze all given information and predict if the player will churn or return. Respond with a single word: 'Churning' or 'Returning'."

    return input_text


from sklearn.metrics import pairwise_distances


def farthest_point_sampling(X, k, metric="euclidean", seed=0):
    rng = np.random.default_rng(seed)
    n = len(X)
    selected = [rng.integers(n)]

    min_dists = pairwise_distances(X, X[[selected[0]]], metric=metric).ravel()

    for _ in range(1, k):
        next_idx = np.argmax(min_dists)
        selected.append(next_idx)
        dist_to_new = pairwise_distances(X, X[[next_idx]], metric=metric).ravel()
        min_dists = np.minimum(min_dists, dist_to_new)

    return np.unique(selected)


def extract_prototypes(
    X,
    y,
    selected_features,
    n=5,
    random_state=42,
    metric="euclidean",
    max_samples=20_000,
):
    X = X[selected_features]  # .astype(np.float32)
    X = X.sample(
        max_samples, random_state=random_state
    )  # subsample as k-medoids has O(n^2) memory consumption
    y = y.loc[X.index]  # apply same selection to y labels
    # X_scaled = RobustScaler(quantile_range=(25, 75)).fit_transform(X)
    X_scaled = StandardScaler().fit_transform(X)

    prototypes = {}
    for y_target, class_name in [(1, "Churning"), (0, "Returning")]:
        X_selected = X[y == y_target]
        X_selected_scaled = X_scaled[y == y_target]

        kmedoids = KMedoids(
            n_clusters=n, metric=metric, init="k-medoids++", random_state=random_state
        ).fit(X_selected_scaled)

        X_medoids = X_selected.iloc[kmedoids.medoid_indices_]
        prototypes[class_name] = X_medoids.to_dict("records")

    return prototypes


def get_example_string(X, y, selected_features, n_prototypes=3):
    prototypes = extract_prototypes(X, y, selected_features, n=n_prototypes)
    return f"""
# Examples
You are now being provided with various examples. They consist of feature values in the same format you will receive them and the correct output label.

{format_prototypes_for_prompt(prototypes, selected_features)}
# End of Examples

"""


def run_gpt_classification(
    chat_gpt: ChatGPTWrapper,
    prompt_instruction: str,
    X_test,
    y_test,
    selected_features,
    reasoning: bool,
):
    N = len(X_test)
    for prompt_idx, sample_idx in enumerate(X_test.index, start=1):
        print(f"[{prompt_idx}/{N}]")
        sample = X_test.loc[sample_idx].to_dict()
        sample_formatted = format_churn_sample(sample, selected_features)
        prompt_input = get_prompt_input(sample_formatted, reasoning=reasoning)
        chat_gpt.prompt(prompt_instruction, prompt_input)

        predicted_label = chat_gpt.history[-1]["predicted_label"]
        response_text = chat_gpt.history[-1]["response_text"]
        correct_label = y_test.loc[sample_idx]

        # print("-----" * 5)
        # print(f"# Sample {sample_idx}")
        # print(f"{sample_formatted}\n")
        # print(f"Correct Label={correct_label}")
        # print(f"Predicted Label={predicted_label}")
        # print(f"Response: {response_text}")
        # print(
        #     f"Classification is: {'CORRECT :)' if predicted_label == correct_label else 'not correct :('}"
        # )
    return chat_gpt


def anonymize_features(X_train, X_test, selected_features: list[str], random_state=42):
    """Anonymize features by renaming, normalizing, and shuffling the feature order."""

    # map selected features to anonymized names (A, B, C, ...)
    mapping = dict(zip(selected_features, string.ascii_uppercase))
    anonymized_cols = [mapping[f] for f in selected_features]

    # shuffle anonymized column order
    random.seed(random_state)
    random.shuffle(anonymized_cols)

    # rename and reorder
    X_train = X_train.rename(columns=mapping)[anonymized_cols]
    X_test = X_test.rename(columns=mapping)[anonymized_cols]

    # Min-Max scale data
    scaler = MinMaxScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=anonymized_cols,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=anonymized_cols,
        index=X_test.index,
    )

    return X_train_scaled, X_test_scaled, anonymized_cols


def main(
    selected_features: list[str],
    n_samples: int,
    n_examples: int,
    experiment_name: str,
    claim_balanced_dataset: bool,
    claim_features_ordered: bool,
    provide_feature_analysis: bool,
    provide_feature_explanation: bool,
    reasoning: bool,
):
    experiment_folder = Path("./data/experiments/") / experiment_name
    experiment_folder.mkdir(parents=True, exist_ok=False)

    print("loading dataset")
    churn_dataset = dataset.ChurnDataset.load(Path("./data/churn_dataset/"))
    X_train, X_test, y_train, y_test = churn_dataset.get_train_test_split_greedy(
        undersample=False, confident_only=False
    )
    print(churn_dataset.config)
    churn_dataset.save(experiment_folder / "churn_dataset")

    X_train = X_train[selected_features]
    X_test = X_test[selected_features]

    # subsample test data for evaluation
    X_test = X_test.sample(n=n_samples, random_state=42)
    y_test = y_test.loc[X_test.index]  # apply same selection to y labels

    print(y_test)

    exit(0)

    # X_train, X_test, selected_features = anonymize_features(
    #     X_train, X_test, selected_features
    # )

    if n_examples == 0:
        example_string = ""
    else:
        print("get examples")
        example_string = get_example_string(
            X_train, y_train, selected_features, n_prototypes=n_examples
        )
        print(example_string)

    print("ChatGPT Classification")
    chat_gpt = ChatGPTWrapper(OpenAI(), model="gpt-4.1", temperature=0)
    prompt_instruction = get_prompt_instruction(
        observation_days=churn_dataset.config["observation_days"],
        churn_days=churn_dataset.config["churn_days"],
        example_string=example_string,
        selected_features=selected_features,
        X_train=X_train,
        y_train=y_train,
        claim_balanced_dataset=claim_balanced_dataset,
        claim_features_ordered=claim_features_ordered,
        provide_feature_analysis=provide_feature_analysis,
        provide_feature_explanation=provide_feature_explanation,
        reasoning=reasoning,
    )
    chat_gpt = run_gpt_classification(
        chat_gpt,
        prompt_instruction,
        X_test,
        y_test,
        selected_features,
        reasoning=reasoning,
    )
    y_pred_gpt = [entry["predicted_label"] for entry in chat_gpt.history]
    chat_gpt.print_stats()

    # evaluate
    report = str(
        classification_report(y_test, y_pred_gpt, target_names=["return", "churn"])
    )
    f1_returning = f1_score(y_test, y_pred_gpt, pos_label=0)
    f1_churning = f1_score(y_test, y_pred_gpt, pos_label=1)
    f1_weighted = f1_score(y_test, y_pred_gpt, average="weighted")

    # save to file
    (experiment_folder / "gpt_eval.txt").write_text(
        report
        + "\n"
        + f"F1 (Returning): {f1_returning}\n"
        + f"F1 (Churning): {f1_churning}\n"
        + f"F1 (Weighted): {f1_weighted}"
    )

    print(report)
    print("F1 (Returning):", f1_returning)
    print("F1 (Churning):", f1_churning)
    print("F1 (Weighted):", f1_weighted)

    chat_gpt.dump_history(experiment_folder / "chatgpt_log.txt")
    np.save(experiment_folder / "y_pred_gpt.npy", y_pred_gpt)
    np.save(experiment_folder / "X_test.npy", X_test)
    np.save(experiment_folder / "y_test.npy", y_test)
    np.save(experiment_folder / "selected_feats.npy", selected_features)


if __name__ == "__main__":

    # 30 days
    # days30_feature_ranking = [
    #     "longest_session_gap_days",
    #     "days_since_first_seen",
    #     "n_sessions",
    #     "avg_active_mins",
    #     "max_session_duration_mins",
    #     "var_session_start_hour",
    #     "total_active_mins",
    #     "gap_after_last_session_days",
    #     "rescue_counter",
    #     "kill_counter",
    #     "var_active_mins",
    #     "messages",
    #     "medium_finish",
    #     "long_finish",
    # ]

    # 7 days
    days7_feature_ranking = [
        "n_sessions",
        "longest_session_gap_days",
        "max_session_duration_mins",
        "days_since_first_seen",
        "total_active_mins",
        "avg_active_mins",
        "gap_after_last_session_days",
        "rescue_counter",
        "var_session_start_hour",
        "var_active_mins",
        "messages",
        "long_finish",
        "kill_counter",
        "medium_finish",
    ]

    days7_feature_ranking_shuffled = random.sample(
        days7_feature_ranking, k=len(days7_feature_ranking)
    )

    N = 1000

    runs = [
        {
            "selected_features": days7_feature_ranking,
            "n_samples": N,
            "provide_feature_explanation": True,
            "claim_balanced_dataset": None,
            "claim_features_ordered": True,
            "experiment_name": "tmptmptmp",
            "n_examples": 7,
            "reasoning": False,
            "provide_feature_analysis": False,
        },
    ]

    for idx, run in enumerate(runs, start=1):
        print(f"STARTING RUN {idx}/{len(runs)} -> \n{run}")
        main(**run)
