"""Scoring of one prediction against OpenRCA's scoring points.

`evaluate` is taken from OpenRCA (https://github.com/microsoft/OpenRCA, main/evaluate.py), reformatted only.
Copyright (c) Microsoft Corporation, MIT License; see THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

import re


def evaluate(prediction: str, scoring_points: str):
    """
    Evaluate single JSON-like prediction with corresponding scoring points
        args:
            prediction: str, the prediction (JSON-like string)
            scoring_points: str, the scoring points string
    """

    import itertools

    predict_pattern = (
        r'{\s*'
        r'(?:"root cause occurrence datetime":\s*"(.*?)")?,?\s*'
        r'(?:"root cause component":\s*"(.*?)")?,?\s*'
        r'(?:"root cause reason":\s*"(.*?)")?\s*}'
    )

    predict_matches = re.findall(predict_pattern, prediction)

    predict_results = []

    for match in predict_matches:
        datetime_str, component, reason = match
        predict_results.append({
            "root cause occurrence datetime": datetime_str,
            "root cause component": component,
            "root cause reason": reason
        })

    prediction_length = len(predict_results)

    component_pattern = r"The (?:\d+-th|only) predicted root cause component is ([^\n]+)"
    reason_pattern = r"The (?:\d+-th|only) predicted root cause reason is ([^\n]+)"
    time_pattern = r"The (?:\d+-th|only) root cause occurrence time is within 1 minutes \(i.e., <=1min\) of ([^\n]+)"

    components = re.findall(component_pattern, scoring_points)
    reasons = re.findall(reason_pattern, scoring_points)
    times = re.findall(time_pattern, scoring_points)

    scoringpoints_length = max(len(components), len(reasons), len(times))
    socres_num = len(components) + len(reasons) + len(times)

    def time_difference(time1_str, time2_str):
        from datetime import datetime
        time_format = "%Y-%m-%d %H:%M:%S"

        try:
            time1 = datetime.strptime(time1_str, time_format)
            time2 = datetime.strptime(time2_str, time_format)
        except ValueError:
            return False

        time_difference = abs(time1 - time2)
        if time_difference.total_seconds() <= 60:
            return True
        else:
            return False

    scores_get = 0
    passing_criteria = []
    failing_criteria = []

    if scoringpoints_length == prediction_length:
        best_sore = -1
        for perm in itertools.permutations(predict_results):
            current_score = 0
            current_passing = []
            for i in range(scoringpoints_length):
                if len(components) == scoringpoints_length:
                    if perm[i]['root cause component'] == components[i]:
                        current_score += 1
                        current_passing.append(components[i])
                if len(reasons) == scoringpoints_length:
                    if perm[i]['root cause reason'] == reasons[i]:
                        current_score += 1
                        current_passing.append(reasons[i])
                if len(times) == scoringpoints_length:
                    if time_difference(times[i], perm[i]['root cause occurrence datetime']):
                        current_score += 1
                        current_passing.append(times[i])
            if current_score > best_sore:
                best_sore = current_score
                passing_criteria = current_passing
        scores_get = best_sore

    failing_criteria = list(set(components + reasons + times) - set(passing_criteria))

    final_score = scores_get / socres_num
    bin_score = round(final_score, 2)
    return passing_criteria, failing_criteria, bin_score
