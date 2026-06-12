import os
from llm.llm_handler import llm, deepseekcoder
from llm.prompts import *
from utils.utils import *
from evaluate.code_runner import stage4_code_test_cpp, problem_set
from tqdm import tqdm
import json
import logging

logging.basicConfig(filename="tmpfiles/deepseekcoder_extra2.log", level=logging.INFO, filemode="a", format = '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s - %(message)s')

api_key_deepseek = os.environ.get("DEEPSEEK_API_KEY", "")

def start_proxy():
    proxy = 'http://127.0.0.1:7890'
    # proxy = 'http://172.29.32.1:7890'
    os.environ['http_proxy'] = proxy
    os.environ['https_proxy'] = proxy
start_proxy()

def run_extra_test_2(model:llm, problem_id):

    logging.info(f"now run extra test 2 on problem_id={problem_id}")
    
    problem = problem_set.iloc[problem_id]['description']
    tags = problem_set.iloc[problem_id]['tags']
    time_limit_second = problem_set.iloc[problem_id]['time_limit_second']
    problem_description = extract_description(problem)
    example_input = problem_set.iloc[problem_id]['example_input']
    example_output = problem_set.iloc[problem_id]['example_output']
    official_explanation = problem_set.iloc[problem_id]['official_explanation']
    official_solution = problem_set.iloc[problem_id]['official_solution']



    # stage 4 (cpp_with_explanation)
    stage1_available = (type(official_explanation) == str)
    
    if stage1_available:
        model_explanation = model.run_stage1a_explain(problem_description, example_input, example_output)
    else:
        model_explanation = ""

    code_results_cpp_with_explanation = []
    if stage1_available:
        for i in range(2):
            model_code = model.run_stage4_code_cpp_with_explanation(problem, example_input, example_output, model_explanation, info=f"[explanation_{i}]")
            code_result = stage4_code_test_cpp(problem_id, model_code, time_limit_second*2, prefix="deepseekcoder")
            code_results_cpp_with_explanation.append(code_result)

    # stage 4 (cpp with tags)
    code_results_cpp_with_tags = []

    model_tags = model.run_stage2_tags(problem, len(tags))

    for i in range(2):
        model_code = model.run_stage4_code_cpp_with_tags(problem, model_tags, info=f"[tags_{i}]")
        code_result = stage4_code_test_cpp(problem_id, model_code, time_limit_second*2, prefix="deepseekcoder")
        code_results_cpp_with_tags.append(code_result)

    # stage 4 (cpp with solution)
    code_results_cpp_with_solution = []

    model_solution = model.run_stage3_solution(problem)

    for i in range(2):
        model_code = model.run_stage4_code_cpp_with_solution(problem, model_solution, info=f"[solution_{i}]")
        code_result = stage4_code_test_cpp(problem_id, model_code, time_limit_second*2, prefix="deepseekcoder")
        code_results_cpp_with_solution.append(code_result)
    

    return {
            "stage1_explanation": model_explanation,
            "stage2_tags": model_tags,
            "stage3_solution": model_solution,
            "stage4_code_result_cpp_with_explanation": code_results_cpp_with_explanation,
            "stage4_code_result_cpp_with_tags": code_results_cpp_with_tags,
            "stage4_code_result_cpp_with_solution": code_results_cpp_with_solution
            }

model_deepseekcoder = deepseekcoder(api_key_deepseek)

for pid in tqdm(range(9, len(problem_set))):
    result = run_extra_test_2(model_deepseekcoder, pid)
    with open(f'./results/deepseekcoder_extra2/{pid}.json', 'w') as f:
        json.dump(result, f, ensure_ascii=True, indent=4)