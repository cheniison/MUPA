import os
from llm.llm_handler import llm, qwen2p5
from llm.prompts import *
from utils.utils import *
from evaluate.code_runner import problem_set
from tqdm import tqdm
import json
import logging
import argparse

api_key_qwen = os.environ.get("DASHSCOPE_API_KEY", "")

def run_judge(log: str, model_name: str, problem_id: int, judge: llm):
    logging.info(f"now run judge on problem_id={problem_id}, model_name={model_name}")

    problem = problem_set.iloc[problem_id]['description']
    problem_description = extract_description(problem)
    example_input = problem_set.iloc[problem_id]['example_input']
    example_output = problem_set.iloc[problem_id]['example_output']
    official_explanation = problem_set.iloc[problem_id]['official_explanation']
    official_solution = problem_set.iloc[problem_id]['official_solution']

    model_explnation = extract_answer_explanation(log, problem_id)
    if model_explnation:
        explanation_score = judge.run_stage1a_explain_judge(problem_description, example_input, example_output, model_explnation, official_explanation)
    else:
        explanation_score = None

    model_solution = extract_answer_solution(log, problem_id)
    if model_solution:
        solution_score = judge.run_stage3_solution_judge(problem_description, model_solution, official_solution)
    else:
        solution_score = None
    
    logging.info(f"finish judge on problem_id={problem_id}, model_name={model_name}, explanation_score = {explanation_score}, solution_score = {solution_score}")

    return {
        "problem_id": problem_id,
        "stage1a_explanation_score": explanation_score,
        "stage3_solution_score": solution_score
    }

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    args = parser.parse_args()
    model_name = args.model_name
    
    logging.basicConfig(filename=f"tmpfiles/rejudge_qwen2p5_{model_name}.log", level=logging.INFO, filemode="a", format = '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s - %(message)s')

    model_qwen = qwen2p5(api_key_qwen)
    with open(f"tmpfiles/{model_name}.log", "r") as f:
        log = f.read()

    try:
        os.makedirs(f"results/rejudge_qwen/{model_name}")
    except:
        pass

    for pid in tqdm(range(0, len(problem_set))):
        result = run_judge(log, model_name, pid, model_qwen)
        with open(f"results/rejudge_qwen/{model_name}/{pid}.json", "w") as f:
            json.dump(result, f, ensure_ascii=True, indent=4)