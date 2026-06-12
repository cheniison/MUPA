import os
from llm.llm_handler import llm, gemini, gpt_4
from llm.prompts import *
from utils.utils import *
from evaluate.code_runner import stage4_code_test_cpp, stage4_code_test_python, problem_set, examine_solve_example
from evaluate.tags_scorer import stage2_tag_score
from tqdm import tqdm
import json
import logging

api_key_openai = os.environ.get("OPENAI_API_KEY", "")
api_key_gemini_1 = os.environ.get("GEMINI_API_KEY_1", "")
api_key_gemini_2 = os.environ.get("GEMINI_API_KEY_2", "")
api_key_gemini_3 = os.environ.get("GEMINI_API_KEY_3", "")
api_key_gemini_4 = os.environ.get("GEMINI_API_KEY_4", "")

logging.basicConfig(filename="tmpfiles/gemini.log", level=logging.INFO, filemode="a", format = '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s - %(message)s')

def start_proxy():
    proxy = 'http://127.0.0.1:7900'
    os.environ['http_proxy'] = proxy
    os.environ['https_proxy'] = proxy
start_proxy()

def run_test(model:llm, judge:llm, problem_id):

    logging.info(f"now run test on problem_id={problem_id}")
    
    problem = problem_set.iloc[problem_id]['description']
    tags = problem_set.iloc[problem_id]['tags']
    time_limit_second = problem_set.iloc[problem_id]['time_limit_second']
    problem_description = extract_description(problem)
    example_input = problem_set.iloc[problem_id]['example_input']
    example_output = problem_set.iloc[problem_id]['example_output']
    official_explanation = problem_set.iloc[problem_id]['official_explanation']
    official_solution = problem_set.iloc[problem_id]['official_solution']
    
    stage1_available = (type(example_input) == str)
    if stage1_available:
        # stage 1a 
        model_explanation = model.run_stage1a_explain(problem_description, example_input, example_output)
        explanation_score = judge.run_stage1a_explain_judge(problem_description, example_input, example_output, model_explanation, official_explanation)

        # stage 1b
        model_example_output = model.run_stage1b_solve_example(problem_description, example_input)
        solve_example_result = examine_solve_example(model_example_output, example_output)
    else:
        explanation_score = None
        solve_example_result = None

    # stage 2
    model_tags = model.run_stage2_tags(problem, len(tags))
    tag_score = stage2_tag_score(model_tags, tags)

    # stage 3
    model_solution = model.run_stage3_solution(problem)
    solution_score = judge.run_stage3_solution_judge(problem, model_solution, official_solution)

    # stage 4 (cpp)
    code_results_cpp = []
    for i in range(5):
        model_code = model.run_stage4_code_cpp(problem, info=f"[{i}]")
        code_result = stage4_code_test_cpp(problem_id, model_code, time_limit_second*2, prefix="gemini")
        code_results_cpp.append(code_result)

    # stage 4 (python)
    code_results_python = []
    for i in range(5):
        model_code = model.run_stage4_code_python(problem, info=f"[{i}]")
        code_result = stage4_code_test_python(problem_id, model_code, time_limit_second*2, prefix="gemini")
        code_results_python.append(code_result)

    return {
            "stage1a_explanation_score": explanation_score,
            "stage1b_solve_example_result": solve_example_result,
            "stage2_tag_score": tag_score,
            "stage3_solution_score": solution_score,
            "stage4_code_result_cpp": code_results_cpp,
            "stage4_code_result_python": code_results_python
            }

model_gemini = gemini(api_key_gemini_2)
model_gpt_4 = gpt_4(api_key_openai)

for pid in tqdm(range(40, 65)):
    result = run_test(model_gemini, model_gpt_4, pid)
    with open(f'./results/gemini/{pid}.json', 'w') as f:
        json.dump(result, f, ensure_ascii=True, indent=4)

model_gemini = gemini(api_key_gemini_3)

for pid in tqdm(range(65, 120)):
    result = run_test(model_gemini, model_gpt_4, pid)
    with open(f'./results/gemini/{pid}.json', 'w') as f:
        json.dump(result, f, ensure_ascii=True, indent=4)

model_gemini = gemini(api_key_gemini_4)

for pid in tqdm(range(120, 175)):
    result = run_test(model_gemini, model_gpt_4, pid)
    with open(f'./results/gemini/{pid}.json', 'w') as f:
        json.dump(result, f, ensure_ascii=True, indent=4)

model_gemini = gemini(api_key_gemini_1)

for pid in tqdm(range(175, len(problem_set))):
    result = run_test(model_gemini, model_gpt_4, pid)
    with open(f'./results/gemini/{pid}.json', 'w') as f:
        json.dump(result, f, ensure_ascii=True, indent=4)